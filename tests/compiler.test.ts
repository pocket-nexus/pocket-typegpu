import { describe, expect, test } from 'bun:test';
import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import {
  assembleNv40FpToFpo,
  auditShaderForTarget,
  compileResolvedWgsl,
  compileTgslModule,
  compileWgslToNv40,
  compileWgslToSpu,
  parseWgsl,
  transpileTgslToWgsl,
} from '../packages/pocket-typegpu/src/compiler/index.ts';
import { optimizeNv40Instructions } from '../packages/pocket-typegpu/src/compiler/nv40-peephole.ts';
import { d, packUniforms, PocketTgpuRoot } from '../packages/pocket-typegpu/src/runtime/index.ts';
import { EXAMPLE_CATALOG } from '../examples/catalog.ts';

const ROOT = resolve(import.meta.dir, '..');

describe('pocket-typegpu TGSL (use gpu) -> WGSL -> PS3 NV40 & Cell 6xSPU compiler', () => {
  test('transpiles and compiles all 36 official TypeGPU examples cleanly', () => {
    expect(EXAMPLE_CATALOG.length).toBe(36);

    for (const ex of EXAMPLE_CATALOG) {
      for (const rp of ex.renderPipelines) {
        const abs = join(ROOT, rp.shaderFile);
        const tsSrc = readFileSync(abs, 'utf8');
        const stages = transpileTgslToWgsl(tsSrc, {
          slots: rp.slots,
          baseDir: dirname(abs),
          vertexEntry: rp.vertexEntry,
          fragmentEntry: rp.fragmentEntry,
        });
        expect(stages.vertexWgsl).toBeDefined();
        expect(stages.fragmentWgsl).toBeDefined();

        const vp = compileWgslToNv40(parseWgsl(stages.vertexWgsl!), 'vertex', {
          maxLoopSteps: rp.maxLoopSteps,
        });
        const fp = compileWgslToNv40(parseWgsl(stages.fragmentWgsl!), 'fragment', {
          maxLoopSteps: rp.maxLoopSteps,
        });

        expect(vp.asm.startsWith('!!VP2.0')).toBe(true);
        expect(fp.asm.startsWith('!!FP2.0')).toBe(true);
        expect(vp.maxRegisterUsed).toBeLessThanOrEqual(32);
        expect(fp.maxRegisterUsed).toBeLessThanOrEqual(32);
        // Never emit invalid SUBC opcode (cgcomp silently drops SUBC!)
        expect(fp.asm).not.toContain('SUBC ');
        // Native NV40 FP2.0 assembler unlocks RSX's true 4,096-qword ceiling!
        const assembled = assembleNv40FpToFpo(fp.asm);
        expect(assembled.numInsn).toBeLessThanOrEqual(4096);
        expect(assembled.numRegs).toBeLessThanOrEqual(32);
      }

      for (const ck of ex.computeKernels) {
        const abs = join(ROOT, ck.shaderFile);
        const tsSrc = readFileSync(abs, 'utf8');
        const stages = transpileTgslToWgsl(tsSrc, {
          baseDir: dirname(abs),
          computeEntry: ck.computeEntry,
        });
        expect(stages.computeWgsl).toBeDefined();

        const spu = compileWgslToSpu(parseWgsl(stages.computeWgsl!), ck.id);
        const expectedCore = spu.usesWorkgroupMemory || spu.hasWorkgroupBarrier
          ? `tg_kernel_${ck.id}_wg`
          : `tg_kernel_${ck.id}_item`;
        expect(spu.cSource).toContain(expectedCore);
        expect(spu.cSource).toContain(`tg_dispatch_${ck.id}`);
        expect(spu.storages.length).toBeGreaterThanOrEqual(2);
      }
    }
  });

  test('specializes tgpu.slot variants for simple/vaporrave', () => {
    const src = readFileSync(join(ROOT, 'examples/shaders/vaporrave.tgpu.ts'), 'utf8');
    const cWgsl = transpileTgslToWgsl(src, { slots: { floorPatternSlot: 'floorCircles' } }).fragmentWgsl!;
    const gWgsl = transpileTgslToWgsl(src, { slots: { floorPatternSlot: 'floorGrid' } }).fragmentWgsl!;
    expect(cWgsl).toContain('floorCircles(');
    expect(gWgsl).toContain('floorGrid(');
  });

  test('emits hardware LOOP + ADDC + BRK for raymarching examples', () => {
    const cent = EXAMPLE_CATALOG.find((e) => e.id === 'centrifuge')!;
    const src = readFileSync(join(ROOT, cent.renderPipelines[0]!.shaderFile), 'utf8');
    const frag = transpileTgslToWgsl(src).fragmentWgsl!;
    const fp = compileWgslToNv40(parseWgsl(frag), 'fragment', { maxLoopSteps: 64 });
    expect(fp.hasLoops).toBe(true);
    expect(fp.asm).toContain('LOOP c[');
    expect(fp.asm).toContain('ADDC RC.x,');
    expect(fp.asm).toContain('BRK (TR);');
    expect(fp.asm).toContain('ENDLOOP;');
  });

  test('lowers structured early-return inside if/else/for without trailing overwrite', () => {
    const wgsl = `
      fn classify(x: f32) -> vec3f {
        if (x < 0.25) {
          return vec3f(1.0, 0.0, 0.0);
        }
        if (x < 0.5) {
          return vec3f(0.0, 1.0, 0.0);
        }
        return vec3f(0.0, 0.0, 1.0);
      }

      @fragment
      fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
        if (uv.x < 0.1) {
          return vec4f(1.0, 1.0, 1.0, 1.0);
        }
        for (var i: f32 = 0.0; i < 4.0; i++) {
          if (uv.y > 0.9) {
            return vec4f(0.2, 0.4, 0.8, 1.0);
          }
        }
        return vec4f(classify(uv.x), 1.0);
      }
    `;
    const fp = compileWgslToNv40(parseWgsl(wgsl), 'fragment');
    expect(fp.asm).not.toContain('SUBC ');
    // Structured early-return guards trailing statements with IF LT.x against retFlag < 0.5
    expect(fp.asm).toContain('IF LT.x;');
    // And emits exactly ONE o[COLR] write at the end of main so trailing returns NEVER overwrite early returns!
    const colrWrites = fp.asm.match(/o\[COLR\]/g) ?? [];
    expect(colrWrites.length).toBe(1);
    // Early return inside for-loop emits BRK (TR);
    expect(fp.asm).toContain('BRK (TR);');
  });

  test('compiles while loops to NV40 LOOP + inverted ADDC + BRK', () => {
    const wgsl = `
      @fragment
      fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
        var acc: f32 = 0.0;
        var t: f32 = uv.x;
        while (t < 1.0) {
          acc += 0.1;
          t += 0.25;
        }
        return vec4f(acc, t, 0.0, 1.0);
      }
    `;
    const fp = compileWgslToNv40(parseWgsl(wgsl), 'fragment', { maxLoopSteps: 32 });
    expect(fp.hasLoops).toBe(true);
    expect(fp.asm).toContain('LOOP c[');
    expect(fp.asm).toContain('ADDC RC.x,');
    expect(fp.asm).toContain('IF LE.x;');
    expect(fp.asm).toContain('BRK (TR);');
    expect(fp.asm).toContain('ENDLOOP;');
    expect(fp.asm).not.toContain('SUBC ');
  });

  test('lowers switch/case/default to structured IF/ELSE branches without stray BRK', () => {
    const wgsl = `
      @group(0) @binding(0) var<uniform> mode: f32;
      @fragment
      fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
        var col = vec3f(0.0);
        switch (mode) {
          case 0.0, 1.0: {
            col = vec3f(uv.x, 0.2, 0.5);
            break;
          }
          case 2.0: {
            col = vec3f(0.2, uv.y, 0.2);
            break;
          }
          default: {
            col = vec3f(0.2, 0.2, 1.0);
          }
        }
        return vec4f(col, 1.0);
      }
    `;
    const fp = compileWgslToNv40(parseWgsl(wgsl), 'fragment');
    expect(fp.asm).toContain('SEQ ');
    expect(fp.asm).toContain('IF GT.x;');
    expect(fp.asm).toContain('ELSE;');
    expect(fp.asm).toContain('ENDIF;');
    expect(fp.asm).not.toContain('BRK ');
    expect(fp.asm).not.toContain('SUBC ');
  });

  test('lowers continue inside for/while loops using guarded remaining-body lowering', () => {
    const wgsl = `
      @fragment
      fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
        var sum: f32 = 0.0;
        for (var i: f32 = 0.0; i < 6.0; i++) {
          if (i < 2.0) {
            continue;
          }
          sum += uv.x * 0.1;
        }
        return vec4f(sum, sum, sum, 1.0);
      }
    `;
    const fp = compileWgslToNv40(parseWgsl(wgsl), 'fragment');
    expect(fp.hasLoops).toBe(true);
    expect(fp.asm).toContain('LOOP c[');
    expect(fp.asm).toContain('IF LT.x;');
    expect(fp.asm).toContain('ENDLOOP;');
    expect(fp.asm).not.toContain('SUBC ');
  });

  test('emits NV40 hardware DDX/DDY derivatives and TXL explicit-LOD texture sampling', () => {
    const wgsl = `
      @group(0) @binding(0) var tex: texture_2d<f32>;
      @group(0) @binding(1) var samp: sampler;
      @fragment
      fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
        let dx = dpdx(uv);
        let dy = dpdy(uv);
        let fw = fwidth(uv.x);
        let s = textureSampleLevel(tex, samp, uv, fw * 4.0);
        return vec4f(s.rgb + vec3f(abs(dx.x), abs(dy.y), fw), 1.0);
      }
    `;
    const fp = compileWgslToNv40(parseWgsl(wgsl), 'fragment');
    expect(fp.asm).toContain('DDX ');
    expect(fp.asm).toContain('DDY ');
    expect(fp.asm).toContain('TXL ');
    expect(fp.asm).toContain('texture[0], 2D;');
    expect(fp.textures.length).toBe(1);
  });

  test('packs mat3x3f and mat4x4f uniforms into float4 RSX constant slots', () => {
    const wgsl = `
      struct Uniforms {
        time: f32,
        mvp: mat4x4f,
        normalMat: mat3x3f,
      };
      @group(0) @binding(0) var<uniform> u: Uniforms;
      @vertex
      fn main(@location(0) pos: vec3f) -> @builtin(position) vec4f {
        let n = u.normalMat * pos;
        return u.mvp * vec4f(n + vec3f(u.time), 1.0);
      }
    `;
    const vp = compileWgslToNv40(parseWgsl(wgsl), 'vertex');
    // time -> slot 0, mvp -> slots 1..4 (4 cols), normalMat -> slots 5..7 (3 cols) => 8 slots total
    expect(vp.uniformSlotsUsed).toBe(8);
    const mvpBind = vp.uniforms.find((b) => b.field === 'mvp')!;
    const normBind = vp.uniforms.find((b) => b.field === 'normalMat')!;
    expect(mvpBind.slot).toBe(1);
    expect(mvpBind.type).toBe('mat4x4f');
    expect(normBind.slot).toBe(5);
    expect(normBind.type).toBe('mat3x3f');

    const out = new Float32Array(32);
    const mvpData = new Float32Array([
      1, 2, 3, 4,
      5, 6, 7, 8,
      9, 10, 11, 12,
      13, 14, 15, 16,
    ]);
    const normData = d.mat3x3f(
      10, 20, 30,
      40, 50, 60,
      70, 80, 90,
    );
    packUniforms(out, vp.uniforms, { time: 2.5, mvp: mvpData, normalMat: normData });

    expect(out[0]).toBeCloseTo(2.5);
    // mvp col 0 at slot 1 (offset 4..7), col 3 at slot 4 (offset 16..19)
    expect(Array.from(out.slice(4, 8))).toEqual([1, 2, 3, 4]);
    expect(Array.from(out.slice(16, 20))).toEqual([13, 14, 15, 16]);
    // normalMat col 0 at slot 5 (offset 20..23), col 2 at slot 7 (offset 28..31) with .w = 0
    expect(Array.from(out.slice(20, 24))).toEqual([10, 20, 30, 0]);
    expect(Array.from(out.slice(24, 28))).toEqual([40, 50, 60, 0]);
    expect(Array.from(out.slice(28, 32))).toEqual([70, 80, 90, 0]);
  });

  test('peephole optimizer achieves >= 15% total FP instruction reduction across shaders', () => {
    let rawTotal = 0;
    let optTotal = 0;

    for (const ex of EXAMPLE_CATALOG) {
      for (const rp of ex.renderPipelines) {
        const abs = join(ROOT, rp.shaderFile);
        const tsSrc = readFileSync(abs, 'utf8');
        const stages = transpileTgslToWgsl(tsSrc, {
          slots: rp.slots,
          baseDir: dirname(abs),
          vertexEntry: rp.vertexEntry,
          fragmentEntry: rp.fragmentEntry,
        });
        const mod = parseWgsl(stages.fragmentWgsl!);
        const rawFp = compileWgslToNv40(mod, 'fragment', {
          maxLoopSteps: rp.maxLoopSteps,
          peephole: false,
        });
        const optFp = compileWgslToNv40(mod, 'fragment', {
          maxLoopSteps: rp.maxLoopSteps,
          peephole: true,
        });
        expect(optFp.instructionCount).toBeLessThanOrEqual(rawFp.instructionCount);
        rawTotal += rawFp.instructionCount;
        optTotal += optFp.instructionCount;
      }
    }

    const reductionPct = ((rawTotal - optTotal) / rawTotal) * 100;
    expect(reductionPct).toBeGreaterThanOrEqual(15);
  });

  test('supports tgpu.unroll, tgpu.accessor, closure constants, cross-file imports & @typegpu/color/@typegpu/sdf', () => {
    const helperFile = `
      import { d, std } from './shader-dsl.ts';
      export const waveBoost = (x: number): number => {
        'use gpu';
        return std.sin(x * 3.14159) * 0.5 + 0.5;
      };
    `;
    const mainTs = `
      import { oklabToRgb, rgbToOklab } from '@typegpu/color';
      import { sdCircle, sdRoundedBox2d } from '@typegpu/sdf';
      import { waveBoost } from './my-helper.ts';
      import { tgpu, d, std } from './shader-dsl.ts';

      const timeAccess = tgpu.accessor(d.f32);
      const gainAccess = tgpu.accessor(d.f32, 0.25);

      export const mainFragment = tgpu.fragmentFn({
        in: { uv: d.vec2f },
        out: d.vec4f,
      })(({ uv }) => {
        'use gpu';
        let acc = 0.0;
        tgpu.unroll(STEPS, (i) => {
          acc += waveBoost(uv.x + i * 0.2 + timeAccess.$) * gainAccess.$;
        });
        const d1 = sdCircle(uv - d.vec2f(0.5), 0.25);
        const d2 = sdRoundedBox2d(uv - d.vec2f(0.5), d.vec2f(0.2, 0.2), 0.05);
        const lab = rgbToOklab(d.vec3f(std.saturate(acc), std.saturate(-d1), std.saturate(-d2)));
        return d.vec4f(oklabToRgb(lab), 1.0);
      });
    `;

    const res = compileTgslModule(mainTs, {
      isSource: true,
      constants: { STEPS: 3 },
      resolveImport: (spec) => (spec === './my-helper.ts' ? helperFile : undefined),
    });

    expect(res.stages.fragmentWgsl).toContain('fn oklabToRgb(');
    expect(res.stages.fragmentWgsl).toContain('fn rgbToOklab(');
    expect(res.stages.fragmentWgsl).toContain('fn sdCircle(');
    expect(res.stages.fragmentWgsl).toContain('fn sdRoundedBox2d(');
    expect(res.stages.fragmentWgsl).toContain('fn waveBoost(');
    expect(res.stages.fragmentWgsl).not.toContain('tgpu.unroll');
    expect(res.fragment).toBeDefined();
    expect(res.fragment!.asm.startsWith('!!FP2.0')).toBe(true);
    expect(res.fragment!.uniformSlotsUsed).toBe(1); // timeAccess bound as uniform; gainAccess inlined default 0.25
  });

  test('typegpu-bridge compileResolvedWgsl compiles multi-stage pre-resolved WGSL from tgpu.resolve()', () => {
    const resolvedWgsl = `
      diagnostic(off, derivative_uniformity);
      alias Color4 = vec4f;

      struct VOut {
        @builtin(position) pos: vec4f,
        @location(0) uv: vec2f,
      };

      @vertex
      fn vs_main(@builtin(vertex_index) vid: u32) -> VOut {
        let pts = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
        let p = pts[vid];
        return VOut(vec4f(p, 0.0, 1.0), p * 0.5 + 0.5);
      }

      @fragment
      fn fs_main(@location(0) uv: vec2f) -> @location(0) Color4 {
        return vec4f(uv.x, uv.y, fwidth(uv.x) * 10.0, 1.0);
      }
    `;

    const out = compileResolvedWgsl(resolvedWgsl);
    expect(out.vertex).toBeDefined();
    expect(out.fragment).toBeDefined();
    expect(out.vertex!.asm.startsWith('!!VP2.0')).toBe(true);
    expect(out.fragment!.asm.startsWith('!!FP2.0')).toBe(true);
    expect(out.fragment!.asm).toContain('DDX ');
    expect(out.fragment!.asm).toContain('DDY ');
  });

  test('produces multi-target compatibility audits for PS3, Vita, 3DS, and PSP', () => {
    const slime = EXAMPLE_CATALOG.find((e) => e.id === 'slime')!;
    expect(auditShaderForTarget('ps3-rsx-spu', slime.features).compatible).toBe(true);
    expect(auditShaderForTarget('vita-gxm', slime.features).compatible).toBe(true);
    expect(auditShaderForTarget('psp-gu-vfpu', slime.features).compatible).toBe(true);

    const jelly = EXAMPLE_CATALOG.find((e) => e.id === 'jelly')!;
    expect(auditShaderForTarget('ps3-rsx-spu', jelly.features).compatible).toBe(true);
    expect(auditShaderForTarget('3ds-pica200', jelly.features).compatible).toBe(false);
    expect(auditShaderForTarget('psp-gu-vfpu', jelly.features).strategy).toContain('VFPU Soft-Tile');
  });

  test('compiles texture_cube<f32> sampling to NV40 samplerCUBE and TEX/TXL CUBE', () => {
    const wgsl = `
      @group(0) @binding(0) var envCube: texture_cube<f32>;
      @group(0) @binding(1) var samp: sampler;
      @fragment
      fn main(@location(0) dir: vec3f) -> @location(0) vec4f {
        let a = textureSample(envCube, samp, normalize(dir));
        let b = textureSampleLevel(envCube, samp, normalize(dir), 0.0);
        return vec4f(mix(a.rgb, b.rgb, 0.5), 1.0);
      }
    `;
    const fp = compileWgslToNv40(parseWgsl(wgsl), 'fragment');
    expect(fp.asm).toContain('#var samplerCUBE uTex0 : : texunit 0 : -1 : 1');
    expect(fp.asm).toContain('texture[0], CUBE;');
    expect(fp.asm).toContain('TEX ');
    expect(fp.asm).toContain('TXL ');
    expect(fp.textures).toEqual([{ name: 'envCube', unit: 0, dim: 'CUBE' }]);
  });

  test('compiles mat4x4f * vec4f and mat3x3f * vec3f directly in both VP2.0 and FP2.0 without leaking regs', () => {
    const wgsl = `
      struct Xform {
        mvp: mat4x4f,
        normalMat: mat3x3f,
        extra: vec4f,
      };
      @group(0) @binding(0) var<uniform> u: Xform;
      @vertex
      fn vs(@location(0) pos: vec3f, @location(1) nrm: vec3f) -> @builtin(position) vec4f {
        let wn = u.normalMat * nrm;
        return u.mvp * vec4f(pos + wn * u.extra.x, 1.0);
      }
      @fragment
      fn fs(@location(0) wp: vec3f, @location(1) nrm: vec3f) -> @location(0) vec4f {
        let lp = u.mvp * vec4f(wp, 1.0);
        let wn = u.normalMat * nrm;
        return vec4f(wn * lp.w + u.extra.xyz, 1.0);
      }
    `;
    const mod = parseWgsl(wgsl);
    const vp = compileWgslToNv40(mod, 'vertex');
    const fp = compileWgslToNv40(mod, 'fragment');

    // VP: direct c[0..3] MUL+MAD for mat4x4f * vec4f and c[4..6] for mat3x3f * vec3f
    expect(vp.asm).toContain('MUL ');
    expect(vp.asm).toContain(', c[0], ');
    expect(vp.asm).toContain(', c[1], ');
    expect(vp.asm).toContain(', c[2], ');
    expect(vp.asm).toContain(', c[3], ');
    expect(vp.asm).toContain(', c[4], ');
    expect(vp.asm).toContain(', c[6], ');
    expect(vp.maxRegisterUsed).toBeLessThanOrEqual(8);

    // FP: direct c[0..3] MUL+MAD for mat4x4f * vec4f (used by shadow_main!)
    expect(fp.asm).toContain(', c[0], ');
    expect(fp.asm).toContain(', c[3], ');
    expect(fp.asm).toContain(', c[4], ');
    expect(fp.maxRegisterUsed).toBeLessThanOrEqual(10);

    // Verify exact column-major multiplication convention against packUniforms
    const packed = new Float32Array(32);
    // Column-major translation matrix: translate by (10, 20, 30) -> col 3 = [10, 20, 30, 1]
    const transMat = new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      10, 20, 30, 1,
    ]);
    packUniforms(packed, vp.uniforms, { mvp: transMat });
    // Evaluate c[0]*x + c[1]*y + c[2]*z + c[3]*w for v = (1, 2, 3, 1)
    const v = [1, 2, 3, 1];
    const res = [0, 0, 0, 0];
    for (let col = 0; col < 4; col++) {
      for (let row = 0; row < 4; row++) {
        res[row]! += packed[col * 4 + row]! * v[col]!;
      }
    }
    expect(res).toEqual([11, 22, 33, 1]);
  });

  test('reflects multiple vertex attributes (v[0..3]), varyings (TEX0..TEX4), and void fragment fallback', () => {
    const wgsl = `
      struct VOut {
        @builtin(position) pos: vec4f,
        @location(0) a: vec3f,
        @location(1) b: vec3f,
        @location(2) c: vec2f,
        @location(3) d: vec3f,
        @location(4) e: vec2f,
      };
      @vertex
      fn vs(
        @location(0) p: vec3f,
        @location(1) n: vec3f,
        @location(2) uv: vec2f,
        @location(3) col: vec3f,
      ) -> VOut {
        return VOut(vec4f(p, 1.0), p, n, uv, col, uv * 2.0);
      }
      @fragment
      fn fs_void(@location(0) a: vec3f) {}
    `;
    const mod = parseWgsl(wgsl);
    const vp = compileWgslToNv40(mod, 'vertex');
    expect(vp.attributes.map((a) => a.vreg)).toEqual([0, 1, 2, 3]);
    expect(vp.varyings.map((v) => v.texUnit)).toEqual([0, 1, 2, 3, 4]);
    expect(vp.asm).toContain('o[TEX4]');

    const fp = compileWgslToNv40(mod, 'fragment');
    expect(fp.asm).toContain('MOV o[COLR],');
  });

  test('compiles texture_3d<f32> sampling to NV40 sampler3D and TEX/TXL 3D', () => {
    const wgsl = `
      @group(0) @binding(0) var voxelTex: texture_3d<f32>;
      @group(0) @binding(1) var samp: sampler;
      @fragment
      fn main(@location(0) uvw: vec3f) -> @location(0) vec4f {
        let a = textureSample(voxelTex, samp, uvw);
        let b = textureSampleLevel(voxelTex, samp, uvw, 0.0);
        return vec4f(mix(a.rgb, b.rgb, 0.5), a.a);
      }
    `;
    const fp = compileWgslToNv40(parseWgsl(wgsl), 'fragment');
    expect(fp.asm).toContain('#var sampler3D uTex0 : : texunit 0 : -1 : 1');
    expect(fp.asm).toContain('texture[0], 3D;');
    expect(fp.asm).toContain('TEX ');
    expect(fp.asm).toContain('TXL ');
    expect(fp.textures).toEqual([{ name: 'voxelTex', unit: 0, dim: '3D' }]);
  });

  test('M2.3 code-density optimizer applies 4-channel DSE, non-adjacent MAD, CSE, copy-rename & LICM', () => {
    // 1. 4-channel liveness kills dead MOV before partial .x write (`SIN R5.x`)
    const dseOut = optimizeNv40Instructions([
      'ADD R6, f[TEX0], c[1].xyzw;',
      'MOV R5, c[2].xyzw;',
      'DP3 R8, R6, c[2].xyzw;',
      'SIN R5.x, R8.x;',
      'MOV o[COLR], R5.xxxx;',
    ], 'fragment');
    expect(dseOut.some((l) => l.includes('MOV R5, c[2]'))).toBe(false);

    // 2. Non-adjacent MUL + ADD -> MAD fusion
    const madOut = optimizeNv40Instructions([
      'MUL R2, R0.xxxx, R1.xxxx;',
      'MUL R3, R4.xxxx, R5.xxxx;',
      'ADD o[COLR], R2.xxxx, R3.xxxx;',
    ], 'fragment');
    expect(madOut.some((l) => l.startsWith('MAD '))).toBe(true);
    expect(madOut.length).toBeLessThan(3);

    // 3. Copy-rename coalescing: `ADD R3, R0, R7; MOV R0, R3; SLT R4, c[1], R3;` -> eliminates MOV
    const renameOut = optimizeNv40Instructions([
      'ADD R3, R0.xxxx, R7.xxxx;',
      'MOV R0, R3;',
      'SLT R4, c[1].xxxx, R3.xxxx;',
      'ADD o[COLR], R0, R4;',
    ], 'fragment');
    expect(renameOut.some((l) => l.startsWith('MOV R0, R3'))).toBe(false);
    expect(renameOut.length).toBe(3);

    // 4. Basic-block CSE eliminates duplicate pure ALU computation
    const cseOut = optimizeNv40Instructions([
      'ADD R2, f[TEX0], c[0].xxxx;',
      'ADD R3, c[0].xxxx, f[TEX0];',
      'MUL o[COLR], R2, R3;',
    ], 'fragment');
    expect(cseOut.filter((l) => l.startsWith('ADD ')).length).toBe(1);

    // 5. Loop-Invariant Code Motion hoists pure loop-invariant expression before LOOP
    const licmOut = optimizeNv40Instructions([
      'MOV R0, c[0].xxxx;',
      'LOOP c[1];',
      'ADD R5, c[2].xxxx, R9.xxxx;',
      'ADD R0, R0, R5;',
      'ENDLOOP;',
      'MOV o[COLR], R0;',
    ], 'fragment');
    const loopIdx = licmOut.findIndex((l) => l.startsWith('LOOP '));
    const hoistIdx = licmOut.findIndex((l) => l.startsWith('ADD R5,'));
    expect(hoistIdx).toBeGreaterThanOrEqual(0);
    expect(hoistIdx).toBeLessThan(loopIdx);

    // 6. Compile-time constant folding eliminates runtime normalize(vec3f(...))
    const constFoldWgsl = `
      @fragment
      fn main(@location(0) n: vec3f) -> @location(0) vec4f {
        let l = normalize(vec3f(-0.45, 0.85, 0.55));
        let d = max(dot(n, l), 0.0);
        return vec4f(d, d, d, 1.0);
      }
    `;
    const cfFp = compileWgslToNv40(parseWgsl(constFoldWgsl), 'fragment');
    expect(cfFp.asm).not.toContain('RSQ ');
    expect(cfFp.instructionCount).toBeLessThanOrEqual(8);
  });

  test('Fragment Data Texture Packer packs 7x7x7 structured arrays into power-of-two 8x8x8 3D RGBA8 textures', () => {
    let capturedDims: [number, number, number] = [0, 0, 0];
    let capturedBytes: Uint8Array | null = null;
    const prevBridge = globalThis.__tgpu;
    globalThis.__tgpu = {
      createTexture3D(w: number, h: number, depth: number, rgba: Uint8Array) {
        capturedDims = [w, h, depth];
        capturedBytes = new Uint8Array(rgba);
        return 77;
      },
      updateTexture3D() {
        return true;
      },
    } as unknown as typeof globalThis.__tgpu;

    try {
      const root = new PocketTgpuRoot(() => new Uint8Array(0));
      const items = Array.from({ length: 7 * 7 * 7 }, (_, idx) => ({
        active: idx % 2 === 0 ? 1 : 0,
        v: idx % 256,
      }));
      const dt = root.createStorageDataTexture({
        size: [7, 7, 7],
        items,
        packRgba: (item, out, off) => {
          out[off] = item.v;
          out[off + 1] = 128;
          out[off + 2] = 64;
          out[off + 3] = item.active ? 255 : 0;
        },
      });
      expect(dt.dims).toBe(3);
      expect(dt.logicalSize).toEqual([7, 7, 7]);
      expect(dt.texSize).toEqual([8, 8, 8]);
      expect(capturedDims).toEqual([8, 8, 8]);
      expect(capturedBytes!.length).toBe(8 * 8 * 8 * 4);
      // Verify voxel (0,0,0) packed at offset 0 and padding slice x=7 left zeroed
      expect(capturedBytes![3]).toBe(255);
      expect(capturedBytes![7 * 4 + 3]).toBe(0);
    } finally {
      globalThis.__tgpu = prevBridge;
    }
  });

  test('M2.4 lowers workgroupVar + workgroupBarrier() into multi-phase SPU Local Store execution', () => {
    const src = readFileSync(join(ROOT, 'examples/shaders/matrix-multiplication.tgpu.ts'), 'utf8');
    const stages = transpileTgslToWgsl(src);
    expect(stages.computeWgsl).toBeDefined();
    expect(stages.computeWgsl).toContain('var<workgroup> tileA: array<f32, 64>;');
    expect(stages.computeWgsl).toContain('var<workgroup> tileB: array<f32, 64>;');
    expect(stages.computeWgsl).toContain('workgroupBarrier();');

    const spu = compileWgslToSpu(parseWgsl(stages.computeWgsl!), 'matmul_tiled');
    expect(spu.usesWorkgroupMemory).toBe(true);
    expect(spu.hasWorkgroupBarrier).toBe(true);
    expect(spu.workgroupSize).toEqual([8, 8, 1]);
    expect(spu.storages.length).toBe(3);
    // Workgroup shared arrays live in Local Store
    expect(spu.cSource).toContain('float wg_tileA[64] __attribute__((aligned(16)));');
    expect(spu.cSource).toContain('float wg_tileB[64] __attribute__((aligned(16)));');
    // Per-thread variables crossing barrier phases are hoisted to [64] Local Store arrays
    expect(spu.cSource).toContain('float acc[64];');
    expect(spu.cSource).toContain('for (uint32_t _lid = 0u; _lid < 64u; ++_lid)');
    expect(spu.cSource).toContain('/* workgroupBarrier() */');
    // Auto-generated multi-buffer chunked DMA dispatcher
    expect(spu.cSource).toContain('static void tg_dispatch_matmul_tiled(const TgpuSpuJob *job)');
    expect(spu.cSource).toContain('tgpu_dma_get_chunked(');
    expect(spu.cSource).toContain('tgpu_dma_put_chunked(');
  });

  test('M2.4 lowers WGSL atomics (atomicAdd/Max/Min/Load/Store/CAS) to Cell SPU MFC LL/SC helpers', () => {
    const tsAtomicSrc = `
      import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';
      const counters = tgpu.storage(d.arrayOf(d.atomic(d.u32)), 'read_write');
      const signedBuf = tgpu.storage(d.arrayOf(d.atomic(d.i32)), 'read_write');
      const wgAcc = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), 16));

      export const atomicKernel = tgpu.computeFn({
        workgroupSize: [16, 1, 1],
        in: { gid: d.builtin.globalInvocationId, lid: d.builtin.localInvocationId },
      })((input) => {
        'use gpu';
        const idx = input.gid.x;
        const prev = std.atomicAdd(counters[0], d.u32(1));
        std.atomicMax(counters[1], idx);
        std.atomicMin(counters[2], idx);
        const cur = std.atomicLoad(counters[0]);
        std.atomicStore(counters[3], cur + prev);
        const cas = std.atomicCompareExchangeWeak(counters[4], d.u32(0), idx);
        if (cas.exchanged) {
          std.atomicAdd(signedBuf[0], d.i32(7));
        }
        std.atomicAdd(wgAcc[input.lid.x], d.u32(1));
        std.workgroupBarrier();
      });
    `;
    const stages = transpileTgslToWgsl(tsAtomicSrc);
    expect(stages.computeWgsl).toContain('array<atomic<u32>>');
    expect(stages.computeWgsl).toContain('array<atomic<i32>>');
    expect(stages.computeWgsl).toContain('atomicAdd(&counters[0]');
    expect(stages.computeWgsl).toContain('atomicCompareExchangeWeak(&counters[4]');

    const spu = compileWgslToSpu(parseWgsl(stages.computeWgsl!), 'atomic_test');
    expect(spu.usesAtomics).toBe(true);
    expect(spu.storages[0]?.isAtomic).toBe(true);
    expect(spu.storages[0]?.atomicScalar).toBe('u32');
    expect(spu.storages[1]?.isAtomic).toBe(true);
    expect(spu.storages[1]?.atomicScalar).toBe('i32');
    expect(spu.cSource).toContain('tgpu_spu_atomic_add_u32(');
    expect(spu.cSource).toContain('tgpu_spu_atomic_max_u32(');
    expect(spu.cSource).toContain('tgpu_spu_atomic_min_u32(');
    expect(spu.cSource).toContain('tgpu_spu_atomic_load_u32(');
    expect(spu.cSource).toContain('tgpu_spu_atomic_store_u32(');
    expect(spu.cSource).toContain('tgpu_spu_atomic_cas_u32(');
    expect(spu.cSource).toContain('tgpu_spu_atomic_add_i32(');
    expect(spu.cSource).toContain('tgpu_ls_atomic_add_u32(');

    // Verify native SPU worker implements real Cell MFC lock-line reservations
    const workerC = readFileSync(join(ROOT, 'native/ps3/tgpu_spu_worker.c'), 'utf8');
    expect(workerC).toContain('mfc_getllar(');
    expect(workerC).toContain('mfc_putllc(');
    expect(workerC).toContain('mfc_read_atomic_status()');
    expect(workerC).toContain('tgpu_spu_dispatch_generated(&g_job);');
  });

  test('M2.4 auto-generates multi-buffer SPU dispatcher table & runtime buffer.read() / dispatchWorkgroups()', () => {
    const genHeader = readFileSync(join(ROOT, 'generated/spu/tgpu_generated_kernels.h'), 'utf8');
    expect(genHeader).toContain('TGPU_SPU_KERNEL_MATMUL_TILED');
    expect(genHeader).toContain('TGPU_SPU_KERNEL_GRAVITY_STEP');
    expect(genHeader).toContain('TGPU_SPU_KERNEL_CONFETTI_STEP');
    expect(genHeader).toContain('TGPU_SPU_KERNEL_FLUID_ADVECT_DYE');
    expect(genHeader).toContain('static void tgpu_spu_dispatch_generated(const TgpuSpuJob *job)');

    // Test runtime buffer.read() and computePipeline.dispatchWorkgroups() against mock native bridge
    const backing = new Map<number, Uint8Array>();
    let nextBufId = 1;
    let lastDispatch: Record<string, unknown> | null = null;
    const prevBridge = globalThis.__tgpu;
    globalThis.__tgpu = {
      createBuffer(sz: number) {
        const id = nextBufId++;
        backing.set(id, new Uint8Array(sz));
        return id;
      },
      writeBuffer(id: number, off: number, data: ArrayBufferView) {
        const dst = backing.get(id)!;
        dst.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), off);
        return true;
      },
      readComputeBuffer(id: number, off = 0, len = 0) {
        const src = backing.get(id)!;
        const end = len > 0 ? off + len : src.byteLength;
        return src.slice(off, end).buffer;
      },
      dispatchComputeGeneric(
        kernelId: number,
        bufIds: number[],
        bufFlags: number[],
        params: ArrayBufferView,
        wgX: number,
        wgY: number,
        wgZ: number,
        totalX: number,
        totalY: number,
        totalZ: number,
        wgSizeX: number,
        wgSizeY: number,
        wgSizeZ: number,
      ) {
        lastDispatch = { kernelId, bufIds, bufFlags, wgX, wgY, wgZ, totalX, totalY, totalZ, wgSizeX, wgSizeY, wgSizeZ, paramsLen: params.byteLength };
        // Simulate writing result floats to buffer C (bufIds[2])
        const cBytes = backing.get(bufIds[2]!)!;
        const cF32 = new Float32Array(cBytes.buffer);
        cF32[0] = 42.5;
        cF32[1] = -3.25;
        return true;
      },
    } as unknown as typeof globalThis.__tgpu;

    try {
      const root = new PocketTgpuRoot(() => new Uint8Array(0));
      const a = root.createBuffer(16, new Float32Array([1, 2, 3, 4]));
      const b = root.createBuffer(16, new Float32Array([5, 6, 7, 8]));
      const c = root.createBuffer(16, undefined, 'f32');
      const pipe = root.createGuardedComputePipeline('matmul_tiled');

      const ok = pipe.dispatchWorkgroups(4, 4, 1, {
        buffers: [a, b, c],
        params: new Uint32Array([32, 0, 0, 0]),
        totalX: 32,
        totalY: 32,
      });
      expect(ok).toBe(true);
      expect(lastDispatch).not.toBeNull();
      expect(lastDispatch!.wgX).toBe(4);
      expect(lastDispatch!.wgY).toBe(4);
      expect(lastDispatch!.wgSizeX).toBe(8);
      expect(lastDispatch!.wgSizeY).toBe(8);
      expect(lastDispatch!.bufFlags).toEqual([1, 1, 6]); // READ, READ, WRITE|SLICE

      const outF32 = c.read('f32') as Float32Array;
      expect(outF32[0]).toBeCloseTo(42.5, 5);
      expect(outF32[1]).toBeCloseTo(-3.25, 5);
      const outBytes = c.readBytes();
      expect(outBytes.byteLength).toBe(16);
    } finally {
      globalThis.__tgpu = prevBridge;
    }
  });

  test('M2.5 packs array<mat4x4f, 4> skinning bone uniforms and bridges buffer.uploadToTexture3D()', () => {
    const meshSrc = readFileSync(join(ROOT, 'examples/shaders/mesh-skinning.tgpu.ts'), 'utf8');
    const stages = transpileTgslToWgsl(meshSrc);
    const vp = compileWgslToNv40(parseWgsl(stages.vertexWgsl!), 'vertex');
    expect(vp.uniformSlotsUsed).toBe(20);
    expect(vp.uniforms.some((u) => u.field === 'bones[0]' && u.slot === 4)).toBe(true);
    expect(vp.uniforms.some((u) => u.field === 'bones[3]' && u.slot === 16)).toBe(true);

    const out = new Float32Array(20 * 4);
    const id = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const bone3 = new Float32Array([2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 3, 4, 5, 1]);
    packUniforms(out, vp.uniforms, { viewProj: id, bones: [id, id, id, bone3] });
    expect(out[0]).toBe(1);
    expect(out[16 * 4 + 0]).toBe(2);
    expect(out[19 * 4 + 0]).toBe(3);
    expect(out[19 * 4 + 1]).toBe(4);
    expect(out[19 * 4 + 2]).toBe(5);

    const prevBridge = globalThis.__tgpu;
    let uploadCall: { bufId: number; texId: number; w: number; h: number; d: number; mode: number } | null = null;
    globalThis.__tgpu = {
      createBuffer: () => 7,
      writeBuffer: () => true,
      createTexture3D: () => 9,
      uploadComputeBufferToTexture3D(bufId: number, texId: number, w: number, h: number, d: number, mode: number) {
        uploadCall = { bufId, texId, w, h, d, mode };
        return true;
      },
    } as unknown as typeof globalThis.__tgpu;

    try {
      const root = new PocketTgpuRoot(() => new Uint8Array(0));
      const volBuf = root.createBuffer(32 * 32 * 32 * 4, undefined, 'f32');
      const tex3d = root.createTexture3D(32, 32, 32, new Uint8Array(32 * 32 * 32 * 4), { linear: true });
      expect(volBuf.uploadToTexture3D(tex3d, 32, 32, 32, 'f32-plasma')).toBe(true);
      expect(uploadCall).toEqual({ bufId: 7, texId: 9, w: 32, h: 32, d: 32, mode: 1 });
    } finally {
      globalThis.__tgpu = prevBridge;
    }
  });

  test('M2.6 Cube RenderTarget API, higher RSX multi-pass caps & 4 multi-pass shaders', () => {
    // Verify native RSX multi-pass caps in rsx_tgpu.h
    const rsxH = readFileSync(join(ROOT, 'native/ps3/rsx_tgpu.h'), 'utf8');
    expect(rsxH).toContain('#define TGPU_MAX_USER_RTTS      16u');
    expect(rsxH).toContain('#define TGPU_MAX_CMDS           256u');
    expect(rsxH).toContain('#define TGPU_MAX_TEXTURES       64u');
    expect(rsxH).toContain('tgpu_rsx_create_cube_render_target');

    // Verify M2.6 examples compile with expected hardware features & concise HUD descriptions
    const m26Ids = ['point-light-shadow', 'radiance-cascades', 'jump-flood-voronoi', 'liquid-glass'];
    for (const id of m26Ids) {
      const entry = EXAMPLE_CATALOG.find((e) => e.id === id)!;
      expect(entry).toBeDefined();
      expect(entry.description.length).toBeLessThanOrEqual(64);
    }

    // Point-light shadow main shader must sample hardware CUBE texture
    const plsSrc = readFileSync(join(ROOT, 'examples/shaders/point-light-shadow.tgpu.ts'), 'utf8');
    const plsStages = transpileTgslToWgsl(plsSrc, {
      vertexEntry: 'pointShadowMainVert',
      fragmentEntry: 'pointShadowMainFrag',
    });
    const plsFp = compileWgslToNv40(parseWgsl(plsStages.fragmentWgsl!), 'fragment');
    expect(plsFp.asm).toContain('texture[0], CUBE;');
    expect(plsFp.asm).not.toContain('SUBC ');
    expect(plsFp.instructionCount).toBeLessThan(1000);

    // Radiance Cascades C0 merge shader must emit NV40 hardware LOOP + dual texture2D fetches
    const rcSrc = readFileSync(join(ROOT, 'examples/shaders/radiance-cascades.tgpu.ts'), 'utf8');
    const rcStages = transpileTgslToWgsl(rcSrc, {
      vertexEntry: 'fullscreenVert',
      fragmentEntry: 'rcCascadeLoFrag',
    });
    const rcFp = compileWgslToNv40(parseWgsl(rcStages.fragmentWgsl!), 'fragment', { maxLoopSteps: 16 });
    expect(rcFp.hasLoops).toBe(true);
    expect(rcFp.asm).toContain('texture[0], 2D;');
    expect(rcFp.asm).toContain('texture[1], 2D;');
    expect(rcFp.instructionCount).toBeLessThan(1000);

    // Test PocketTgpuRoot Cube RenderTarget runtime API against mock native bridge
    const prevBridge = globalThis.__tgpu;
    const calls: string[] = [];
    globalThis.__tgpu = {
      createCubeRenderTarget(size: number, withDepth: boolean, linear: boolean) {
        calls.push(`create:${size}:${withDepth}:${linear}`);
        return { cubeRtId: 3, texId: 19 };
      },
      beginCubeRenderTargetFace(cubeRtId: number, face: number, clearArgb: number, cc: boolean, cd: boolean) {
        calls.push(`begin:${cubeRtId}:${face}:${clearArgb.toString(16)}:${cc}:${cd}`);
      },
      endCubeRenderTargetFace(cubeRtId: number, face: number) {
        calls.push(`end:${cubeRtId}:${face}`);
      },
    } as unknown as typeof globalThis.__tgpu;

    try {
      const root = new PocketTgpuRoot(() => new Uint8Array(0));
      const cubeRt = root.createCubeRenderTarget(128, { withDepth: true, linear: false });
      expect(cubeRt.cubeRtId).toBe(3);
      expect(cubeRt.size).toBe(128);
      expect(cubeRt.texture.id).toBe(19);
      expect(cubeRt.texture.isCube).toBe(true);
      root.beginCubeRenderTargetFace(cubeRt, 4, { clearColor: [1, 1, 1, 1], clearDepth: true });
      root.endCubeRenderTargetFace(cubeRt, 4);
      expect(calls).toEqual([
        'create:128:true:false',
        'begin:3:4:ffffffff:true:true',
        'end:3:4',
      ]);
    } finally {
      globalThis.__tgpu = prevBridge;
    }
  });

  test('peephole Pass 5c never renames across partial register writes (normal gradient regression)', () => {
    const raw = [
      'MIN R11, R15.xxxx, R12.xxxx;',
      'MOV R10, R11;',
      'ADD R13, R16.xxxx, -R10.xxxx;',
      'MOV R11.x, R13.x;',
      'ADD R13, R17.xxxx, -R10.xxxx;',
      'MOV R11.y, R13.x;',
      'ADD R13, R18.xxxx, -R10.xxxx;',
      'MOV R11.z, R13.x;',
      'DP3 R13.x, R11, R11;',
      'RSQ R14.x, R13.x;',
      'MUL R9, R11, R14.xxxx;',
      'MOV o[COLR], R9;',
    ];
    const opt = optimizeNv40Instructions(raw, 'fragment');
    const joined = opt.join('\n');
    // Must preserve all 3 partial writes into R11 and normalize R11 (NOT R10!)
    expect(joined).toContain('DP3 R13.x, R11, R11;');
    expect(joined).toContain('MUL o[COLR], R11, R14.xxxx;');
    expect(joined).toContain('R11.x');
    expect(joined).toContain('R11.y');
    expect(joined).toContain('R11.z');
  });

  test('M2.7 >1024i flagships (jelly-switch & global-illumination) compile with HW LOOPs & native NV40 FP2.0', () => {
    for (const id of ['jelly-switch', 'global-illumination']) {
      const entry = EXAMPLE_CATALOG.find((e) => e.id === id)!;
      expect(entry).toBeDefined();
      expect(entry.description.length).toBeLessThanOrEqual(64);
      const rp = entry.renderPipelines[0]!;
      const src = readFileSync(join(ROOT, rp.shaderFile), 'utf8');
      const stages = transpileTgslToWgsl(src, {});
      const fp = compileWgslToNv40(parseWgsl(stages.fragmentWgsl!), 'fragment', {
        maxLoopSteps: rp.maxLoopSteps,
      });
      expect(fp.hasLoops).toBe(true);
      expect(fp.instructionCount).toBeGreaterThan(1050);
      expect(fp.asm).toContain('LOOP c[');
      expect(fp.asm).not.toContain('SUBC ');
      const fpo = assembleNv40FpToFpo(fp.asm);
      expect(fpo.numInsn).toBeGreaterThan(1050);
      expect(fpo.numInsn).toBeLessThanOrEqual(4096);
    }
  });
});
