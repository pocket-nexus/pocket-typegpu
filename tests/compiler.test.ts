import { describe, expect, test } from 'bun:test';
import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import {
  auditShaderForTarget,
  compileResolvedWgsl,
  compileTgslModule,
  compileWgslToNv40,
  compileWgslToSpu,
  parseWgsl,
  transpileTgslToWgsl,
} from '../packages/pocket-typegpu/src/compiler/index.ts';
import { d, packUniforms } from '../packages/pocket-typegpu/src/runtime/index.ts';
import { EXAMPLE_CATALOG } from '../examples/catalog.ts';

const ROOT = resolve(import.meta.dir, '..');

describe('pocket-typegpu TGSL (use gpu) -> WGSL -> PS3 NV40 & Cell 6xSPU compiler', () => {
  test('transpiles and compiles all 19 official TypeGPU examples cleanly', () => {
    expect(EXAMPLE_CATALOG.length).toBe(19);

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
        // Keep FP instruction count safely below cgcomp's 1024-instruction table cap
        expect(fp.instructionCount).toBeLessThan(1024);
      }

      for (const ck of ex.computeKernels) {
        const abs = join(ROOT, ck.shaderFile);
        const tsSrc = readFileSync(abs, 'utf8');
        const stages = transpileTgslToWgsl(tsSrc, { baseDir: dirname(abs) });
        expect(stages.computeWgsl).toBeDefined();

        const spu = compileWgslToSpu(parseWgsl(stages.computeWgsl!), ck.id);
        expect(spu.cSource).toContain(`tg_kernel_${ck.id}_item`);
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
});
