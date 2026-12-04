// Official TypeGPU Example: simple/mesh-skinning
// Real 3D Linear Blend Skeletal Mesh Skinning directly on RSX NV40 VP2.0!
// Uploads animated 4-bone mat4x4f palette + viewProj into RSX vertex constants (20 float4 slots),
// blends per-vertex bone transforms & normals in VP2.0 with Z24S8 depth, studio Blinn-Phong lighting,
// and interactive [SQR] bone-weight heatmap visualization.
import { d, std, tgpu } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

export const SkinVpUniforms = d.struct({
  viewProj: d.mat4x4f,
  bones: d.arrayOf(d.mat4x4f, 4),
});

export const SkinFpUniforms = d.struct({
  camPos: d.vec3f,
  heatmapMode: d.f32,
  lightDir: d.vec3f,
  isFloor: d.f32,
});

const vpU = tgpu.uniform(SkinVpUniforms, 'vertex');
const fpU = tgpu.uniform(SkinFpUniforms, 'fragment');

export const mainVertex = tgpu.vertexFn({
  in: {
    pos: d.vec3f,
    normal: d.vec3f,
    joints: d.vec4f,
    weights: d.vec4f,
  },
  out: {
    position: d.builtin.position,
    worldPos: d.vec3f,
    worldNormal: d.vec3f,
    weightsOut: d.vec4f,
    localY: d.vec2f,
  },
})((input) => {
  'use gpu';
  const p = d.vec4f(input.pos.x, input.pos.y, input.pos.z, 1.0);
  const n = d.vec4f(input.normal.x, input.normal.y, input.normal.z, 0.0);
  const w = input.weights;

  // Linear Blend Skinning (LBS) across 4 animated skeletal bone mat4x4f matrices on VP2.0!
  const wp =
    std.mul(vpU.$.bones[0], p) * w.x +
    std.mul(vpU.$.bones[1], p) * w.y +
    std.mul(vpU.$.bones[2], p) * w.z +
    std.mul(vpU.$.bones[3], p) * w.w;

  const wn4 =
    std.mul(vpU.$.bones[0], n) * w.x +
    std.mul(vpU.$.bones[1], n) * w.y +
    std.mul(vpU.$.bones[2], n) * w.z +
    std.mul(vpU.$.bones[3], n) * w.w;

  const clip = std.mul(vpU.$.viewProj, d.vec4f(wp.x, wp.y, wp.z, 1.0));
  return {
    position: clip,
    worldPos: wp.xyz,
    worldNormal: std.normalize(wn4.xyz),
    weightsOut: w,
    localY: d.vec2f(input.pos.y, input.joints.x),
  };
});

export const mainFragment = tgpu.fragmentFn({
  in: {
    worldPos: d.vec3f,
    worldNormal: d.vec3f,
    weightsOut: d.vec4f,
    localY: d.vec2f,
  },
  out: d.vec4f,
})((input) => {
  'use gpu';
  const N = std.normalize(input.worldNormal);
  const L = std.normalize(fpU.$.lightDir);
  const V = std.normalize(fpU.$.camPos - input.worldPos);
  const H = std.normalize(L + V);

  const key = std.max(std.dot(N, L), 0.0);
  const fill = std.max(std.dot(N, std.normalize(d.vec3f(-0.75, 0.25, 0.55))), 0.0);
  const spec = std.pow(std.max(std.dot(N, H), 0.0), 36.0);
  const rim = std.pow(1.0 - std.max(std.dot(N, V), 0.0), 2.8);

  if (fpU.$.isFloor > 0.5) {
    const g = input.worldPos.xz * 0.65;
    const cell = std.floor(g);
    const chk = std.fract((cell.x + cell.y) * 0.5) * 2.0;
    const frac = std.abs(std.fract(g + d.vec2f(0.5)) - d.vec2f(0.5));
    const fw = std.fwidth(g);
    const grid = std.max(
      1.0 - std.smoothstep(0.0, fw.x * 1.8 + 0.012, frac.x),
      1.0 - std.smoothstep(0.0, fw.y * 1.8 + 0.012, frac.y),
    );
    const tileCol = std.mix(d.vec3f(0.11, 0.14, 0.22), d.vec3f(0.17, 0.22, 0.32), chk);
    const base = std.mix(tileCol, d.vec3f(0.32, 0.66, 0.96), grid * 0.42);
    const fade = std.exp(-std.length(input.worldPos.xz) * 0.12);
    // Soft contact shadow under skinned pillar
    const shadow = 1.0 - 0.55 * std.exp(-std.dot(input.worldPos.xz, input.worldPos.xz) * 1.6);
    const lit = base * (0.42 + key * 0.65) * shadow + d.vec3f(spec * 0.14);
    const outFloor = std.mix(d.vec3f(0.04, 0.06, 0.11), lit, fade);
    return d.vec4f(std.clamp(outFloor, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
  }

  // Sculpted metallic/ceramic rib bands along height, or vibrant 4-bone weight heatmap!
  const w = input.weightsOut;
  const boneHeat =
    d.vec3f(0.14, 0.68, 1.0) * w.x +
    d.vec3f(0.18, 0.94, 0.58) * w.y +
    d.vec3f(1.0, 0.78, 0.16) * w.z +
    d.vec3f(1.0, 0.24, 0.56) * w.w;

  const rib = 0.5 + 0.5 * std.sin(input.localY.x * 18.0);
  const studioMat = std.mix(d.vec3f(0.72, 0.78, 0.88), d.vec3f(0.28, 0.56, 0.92), std.smoothstep(0.75, 0.98, rib));
  const albedo = std.mix(studioMat, boneHeat, fpU.$.heatmapMode);

  const hemi = std.mix(d.vec3f(0.16, 0.20, 0.30), d.vec3f(0.45, 0.52, 0.68), N.y * 0.5 + 0.5);
  const lit =
    albedo * (hemi * 0.55 + d.vec3f(1.0, 0.97, 0.92) * (key * 0.92) + d.vec3f(0.55, 0.72, 1.0) * (fill * 0.35)) +
    d.vec3f(1.0, 0.96, 0.90) * (spec * 0.52) +
    std.mix(d.vec3f(0.35, 0.75, 1.0), boneHeat, fpU.$.heatmapMode) * (rim * 0.34);

  return d.vec4f(std.clamp(lit, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
});
