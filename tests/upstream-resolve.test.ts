import { describe, expect, test, mock } from 'bun:test';
import { existsSync, readdirSync } from 'node:fs';
import { homedir } from 'node:os';
import { resolve } from 'node:path';
import { compileResolvedWgsl } from '../packages/pocket-typegpu/src/compiler/typegpu-bridge.ts';

function resolveFromBunCache(pkgName: string): string | null {
  const cacheDir = resolve(homedir(), '.bun/install/cache');
  if (!existsSync(cacheDir)) return null;
  const hit = readdirSync(cacheDir).find((entry) => entry.startsWith(`${pkgName}@`));
  if (!hit) return null;
  for (const rel of ['dist/index.mjs', 'dist/index.js', 'index.js']) {
    const p = resolve(cacheDir, hit, rel);
    if (existsSync(p)) return p;
  }
  return null;
}

// Wire upstream TypeGPU's workspace sibling `tinyest` & cached runtime deps without touching read-only repos
const upstreamRoot = resolve(import.meta.dir, '../../TypeGPU/packages');
const tinyestMod = await import(resolve(upstreamRoot, 'tinyest/src/index.ts'));
mock.module('tinyest', () => tinyestMod);

const typedBinaryPath = resolveFromBunCache('typed-binary');
if (typedBinaryPath) {
  const tbMod = await import(typedBinaryPath);
  mock.module('typed-binary', () => tbMod);
}
const tsoverPath = resolveFromBunCache('tsover-runtime');
if (tsoverPath) {
  const tsMod = await import(tsoverPath);
  mock.module('tsover-runtime', () => tsMod);
}

const { default: tgpu } = await import(resolve(upstreamRoot, 'typegpu/src/index.js'));
const d = await import(resolve(upstreamRoot, 'typegpu/src/data/index.ts'));

describe('Real upstream TypeGPU tgpu.resolve() E2E compilation', () => {
  test('compiles unmodified tgpu.resolve([vertexFn, fragmentFn]) with struct uniforms and tgpu.slot to NV40 VP2.0/FP2.0', () => {
    const Uniforms = d.struct({
      time: d.f32,
      res: d.vec2f,
      mvp: d.mat4x4f,
    });
    const layout = tgpu.bindGroupLayout({
      uniforms: { uniform: Uniforms },
    });
    const tintSlot = tgpu.slot(d.vec3f(0.25, 0.75, 1.0));

    const vs = tgpu.vertexFn({
      in: { idx: d.builtin.vertexIndex },
      out: { pos: d.builtin.position, uv: d.vec2f },
    })(`{
      var pos = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
      return Out(vec4f(pos[in.idx], 0.0, 1.0), pos[in.idx] * 0.5 + 0.5);
    }`).$name('upstream_vs');

    const fs = tgpu.fragmentFn({
      in: { uv: d.vec2f },
      out: d.vec4f,
    })(`{
      let t = layout.$.uniforms.time;
      let wave = sin(t + in.uv.x * 6.28318) * 0.5 + 0.5;
      let col = tint * vec3f(in.uv.x, in.uv.y, wave);
      return vec4f(col, 1.0);
    }`).$uses({ layout, tint: tintSlot }).$name('upstream_fs');

    const wgsl = tgpu.resolve([vs, fs]);
    expect(wgsl).toContain('@vertex');
    expect(wgsl).toContain('@fragment');
    expect(wgsl).toContain('var<uniform>');

    const compiled = compileResolvedWgsl(wgsl);
    expect(compiled.vertex).toBeDefined();
    expect(compiled.fragment).toBeDefined();
    expect(compiled.vertex!.asm).toContain('!!VP2.0');
    expect(compiled.vertex!.asm).toContain('MOV o[HPOS]');
    expect(compiled.vertex!.asm).toContain('MOV o[TEX0]');
    expect(compiled.vertex!.asm).not.toContain('SUBC');

    expect(compiled.fragment!.asm).toContain('!!FP2.0');
    expect(compiled.fragment!.asm).toContain('MOV o[COLR]');
    expect(compiled.fragment!.asm).not.toContain('SUBC');
    expect(compiled.fragment!.uniforms.some((u) => u.field === 'time')).toBe(true);
    expect(compiled.fragment!.uniforms.some((u) => u.field === 'mvp' && u.type === 'mat4x4f')).toBe(true);
  });

  test('compiles unmodified tgpu.resolve() 3D pipeline with d.align, 2D/3D/Cube textures, and tgpu.fn helper', () => {
    const SceneParams = d.struct({
      mvp: d.mat4x4f,
      lightDir: d.align(16, d.vec3f),
      exposure: d.f32,
    });
    const layout = tgpu.bindGroupLayout({
      params: { uniform: SceneParams },
      albedo: { texture: d.texture2d(d.f32) },
      volume: { texture: d.texture3d(d.f32) },
      envMap: { texture: d.textureCube(d.f32) },
      samp: { sampler: 'filtering' },
    });
    const shadeHelper = tgpu.fn([d.vec3f, d.vec3f], d.f32)(`(n: vec3f, l: vec3f) -> f32 {
      return max(dot(normalize(n), normalize(l)), 0.08);
    }`).$name('lambert_helper');

    const vs = tgpu.vertexFn({
      in: { pos: d.vec3f, normal: d.vec3f, uv: d.vec2f },
      out: { pos: d.builtin.position, normal: d.vec3f, uv: d.vec2f },
    })(`{
      let clip = layout.$.params.mvp * vec4f(in.pos, 1.0);
      return Out(clip, in.normal, in.uv);
    }`).$uses({ layout }).$name('mesh_vs');

    const fs = tgpu.fragmentFn({
      in: { normal: d.vec3f, uv: d.vec2f },
      out: d.vec4f,
    })(`{
      let t2 = textureSample(layout.$.albedo, layout.$.samp, in.uv);
      let t3 = textureSample(layout.$.volume, layout.$.samp, vec3f(in.uv, 0.5));
      let tc = textureSample(layout.$.envMap, layout.$.samp, normalize(in.normal));
      let lit = shadeHelper(in.normal, layout.$.params.lightDir) * layout.$.params.exposure;
      return vec4f((t2.rgb * 0.5 + t3.rgb * 0.3 + tc.rgb * 0.2) * lit, 1.0);
    }`).$uses({ layout, shadeHelper }).$name('mesh_fs');

    const wgsl = tgpu.resolve([vs, fs]);
    expect(wgsl).toContain('@align(16)');
    expect(wgsl).toContain('texture_2d<f32>');
    expect(wgsl).toContain('texture_3d<f32>');
    expect(wgsl).toContain('texture_cube<f32>');

    const compiled = compileResolvedWgsl(wgsl);
    expect(compiled.vertex!.attributes.length).toBe(3);
    expect(compiled.vertex!.varyings.length).toBe(2);
    expect(compiled.fragment!.asm).toContain('sampler2D uTex0');
    expect(compiled.fragment!.asm).toContain('sampler3D uTex1');
    expect(compiled.fragment!.asm).toContain('samplerCUBE uTex2');
    expect(compiled.fragment!.asm).toContain(', 2D;');
    expect(compiled.fragment!.asm).toContain(', 3D;');
    expect(compiled.fragment!.asm).toContain(', CUBE;');
    expect(compiled.fragment!.asm).not.toContain('SUBC');
  });

  test('compiles unmodified tgpu.resolve() skeletal skinning with array<mat4x4f, 4> uniform and dynamic bone indexing', () => {
    const SkinUniforms = d.struct({
      mvp: d.mat4x4f,
      bones: d.arrayOf(d.mat4x4f, 4),
    });
    const layout = tgpu.bindGroupLayout({
      time: { uniform: d.f32 },
      skin: { uniform: SkinUniforms },
    });

    const vs = tgpu.vertexFn({
      in: { pos: d.vec3f, joints: d.vec4f, weights: d.vec4f },
      out: { pos: d.builtin.position, uv: d.vec2f },
    })(`{
      let p = vec4f(in.pos, 1.0);
      let b0 = layout.$.skin.bones[u32(in.joints.x)];
      let b1 = layout.$.skin.bones[u32(in.joints.y)];
      let skinned = (b0 * p) * in.weights.x + (b1 * p) * in.weights.y;
      return Out(layout.$.skin.mvp * skinned, in.pos.xy * 0.5 + 0.5);
    }`).$uses({ layout }).$name('skin_vs');

    const fs = tgpu.fragmentFn({
      in: { uv: d.vec2f },
      out: { color: d.vec4f },
    })(`{
      return Out(vec4f(in.uv, sin(layout.$.time) * 0.5 + 0.5, 1.0));
    }`).$uses({ layout }).$name('skin_fs');

    const wgsl = tgpu.resolve([vs, fs]);
    expect(wgsl).toContain('array<mat4x4f, 4>');

    const compiled = compileResolvedWgsl(wgsl);
    expect(compiled.vertex!.uniformSlotsUsed).toBeGreaterThanOrEqual(21);
    expect(compiled.vertex!.uniforms.some((u) => u.field === 'bones[0]' && u.type === 'mat4x4f')).toBe(true);
    expect(compiled.vertex!.uniforms.some((u) => u.field === 'bones[3]' && u.type === 'mat4x4f')).toBe(true);
    expect(compiled.vertex!.asm).toContain('MOV o[HPOS]');
    expect(compiled.vertex!.asm).not.toContain('SUBC');
    expect(compiled.fragment!.asm).toContain('MOV o[COLR]');
    expect(compiled.fragment!.asm).not.toContain('SUBC');
  });

  test('compiles unmodified tgpu.resolve([computeFn]) with workgroupVar, barrier, and LL/SC atomics to Cell 6xSPU C99', () => {
    const Particle = d.struct({
      pos: d.vec2f,
      vel: d.vec2f,
    });
    const wgHist = tgpu.workgroupVar(d.arrayOf(d.u32, 64));
    const cLayout = tgpu.bindGroupLayout({
      particles: { storage: d.arrayOf(Particle), access: 'mutable' },
      globalHist: { storage: d.arrayOf(d.atomic(d.u32)), access: 'mutable' },
      peakVal: { storage: d.arrayOf(d.atomic(d.i32)), access: 'mutable' },
    });

    const cs = tgpu.computeFn({
      in: { gid: d.builtin.globalInvocationId, lid: d.builtin.localInvocationId },
      workgroupSize: [64, 1, 1],
    })(`{
      let i = in.gid.x;
      let l = in.lid.x;
      wgHist[l] = (i & 0x3Fu);
      workgroupBarrier();
      let bucket = wgHist[l];
      cLayout.$.particles[i].pos += cLayout.$.particles[i].vel * 0.016;
      atomicAdd(&cLayout.$.globalHist[bucket], 1u);
      atomicMax(&cLayout.$.peakVal[0], i32(bucket));
    }`).$uses({ wgHist, cLayout }).$name('upstream_atomic_cs');

    const wgsl = tgpu.resolve([cs]);
    expect(wgsl).toContain('var<workgroup>');
    expect(wgsl).toContain('array<atomic<u32>>');
    expect(wgsl).toContain('array<atomic<i32>>');

    const compiled = compileResolvedWgsl(wgsl, { computeKernelName: 'upstream_atomic' });
    expect(compiled.compute).toBeDefined();
    expect(compiled.compute!.usesWorkgroupMemory).toBe(true);
    expect(compiled.compute!.hasWorkgroupBarrier).toBe(true);
    expect(compiled.compute!.usesAtomics).toBe(true);
    expect(compiled.compute!.cSource).toContain('tgpu_spu_atomic_add_u32');
    expect(compiled.compute!.cSource).toContain('tgpu_spu_atomic_max_i32');
    expect(compiled.compute!.cSource).toContain('tg_dispatch_upstream_atomic');
  });

  test('compiles tgpu.resolve({ template, externals }) with alias constructors, var<private>, reversed @binding/@group, switch, and bitcast', () => {
    const Gain = d.f32;
    const wgsl = tgpu.resolve({
      template: `
        alias Float4 = vec4<f32>;
        const HALF: f32 = 0.5;
        var<private> gOffset: f32 = 0.25;
        @binding(0) @group(0) var<uniform> uTime: Gain;
        struct VsOut {
          @builtin(position) pos: Float4,
          @location(0) @interpolate(flat) mode: u32,
          @location(1) uv: vec2<f32>,
        };
        @vertex fn vs(@builtin(vertex_index) vid: u32) -> VsOut {
          var pts = array<vec2<f32>, 3>(
            vec2<f32>(-1.0, -1.0),
            vec2<f32>(3.0, -1.0),
            vec2<f32>(-1.0, 3.0),
          );
          return VsOut(Float4(pts[vid], 0.0, 1.0), 1u, pts[vid] * HALF + HALF,);
        }
        @fragment fn fs(in: VsOut) -> @location(0) Float4 {
          var c = vec3f(0.0);
          switch (in.mode) {
            case 0u: { c = vec3f(1.0, 0.0, 0.0); }
            case 1u, 2u: { c = vec3f(in.uv.x, in.uv.y, sin(uTime) * HALF + gOffset); }
            default: { c = vec3f(0.2); }
          }
          let bits = bitcast<f32>(c.z);
          return Float4(c.x, c.y, bits, 1.0);
        }
      `,
      externals: { Gain },
      names: 'strict',
    });

    const compiled = compileResolvedWgsl(wgsl);
    expect(compiled.vertex!.asm).toContain('!!VP2.0');
    expect(compiled.vertex!.asm).not.toContain('SUBC');
    expect(compiled.fragment!.asm).toContain('!!FP2.0');
    expect(compiled.fragment!.asm).toContain('MOV o[COLR]');
    expect(compiled.fragment!.asm).not.toContain('SUBC');
  });
});
