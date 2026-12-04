/**
 * Official TypeGPU Example Port: rendering/two-boxes
 * Source: TypeGPU/apps/typegpu-docs/src/examples/rendering/two-boxes/index.ts
 *
 * Full 3D indexed RSX pipeline:
 *   - mat4x4f MVP + mat4x4f Model + mat3x3f NormalMatrix uniforms
 *   - Persistent RSX VRAM Vertex Buffer (pos3, normal3, uv2, color3) + 16-bit Index Buffer
 *   - Hardware Z24S8 depth testing + backface culling + fwidth anti-aliased cube edges & floor grid
 */
import { d, std, tgpu } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

export const TwoBoxesVpUniforms = d.struct({
  mvp: d.mat4x4f,
  model: d.mat4x4f,
  normalMat: d.mat3x3f,
});

export const TwoBoxesFpUniforms = d.struct({
  camPos: d.vec3f,
  isFloor: d.f32,
  lightDir: d.vec3f,
  time: d.f32,
});

const vpU = tgpu.uniform(TwoBoxesVpUniforms, 'vertex');
const fpU = tgpu.uniform(TwoBoxesFpUniforms, 'fragment');

export const mainVertex = tgpu.vertexFn({
  in: {
    pos: d.vec3f,
    normal: d.vec3f,
    uv: d.vec2f,
    color: d.vec3f,
  },
  out: {
    position: d.builtin.position,
    worldPos: d.vec3f,
    worldNormal: d.vec3f,
    uv: d.vec2f,
    color: d.vec3f,
  },
})(({ pos, normal, uv, color }) => {
  'use gpu';
  const wp = std.mul(vpU.$.model, d.vec4f(pos.x, pos.y, pos.z, 1.0));
  const clip = std.mul(vpU.$.mvp, d.vec4f(pos.x, pos.y, pos.z, 1.0));
  const wn = std.normalize(std.mul(vpU.$.normalMat, normal));
  return {
    position: clip,
    worldPos: wp.xyz,
    worldNormal: wn,
    uv,
    color,
  };
});

export const mainFragment = tgpu.fragmentFn({
  in: {
    worldPos: d.vec3f,
    worldNormal: d.vec3f,
    uv: d.vec2f,
    color: d.vec3f,
  },
  out: d.vec4f,
})(({ worldPos, worldNormal, uv, color }) => {
  'use gpu';
  const N = std.normalize(worldNormal);
  const L = std.normalize(fpU.$.lightDir);
  const V = std.normalize(fpU.$.camPos - worldPos);
  const H = std.normalize(L + V);

  const ndotl = std.max(std.dot(N, L), 0.0);
  const spec = std.pow(std.max(std.dot(N, H), 0.0), 32.0);
  const hemi = std.mix(d.vec3f(0.16, 0.19, 0.28), d.vec3f(0.40, 0.48, 0.64), N.y * 0.5 + 0.5);

  let outCol = d.vec3f(0.0);
  if (fpU.$.isFloor > 0.5) {
    const g = worldPos.xz * 0.5;
    const cell = std.floor(g);
    const chk = std.fract((cell.x + cell.y) * 0.5) * 2.0;
    const frac = std.abs(std.fract(g + d.vec2f(0.5)) - d.vec2f(0.5));
    const fw = std.fwidth(g);
    const grid = std.max(
      1.0 - std.smoothstep(0.0, fw.x * 1.8 + 0.012, frac.x),
      1.0 - std.smoothstep(0.0, fw.y * 1.8 + 0.012, frac.y),
    );
    const tileCol = std.mix(d.vec3f(0.14, 0.18, 0.27), d.vec3f(0.23, 0.30, 0.42), chk);
    const base = std.mix(tileCol, d.vec3f(0.36, 0.68, 0.98), grid * 0.45);
    const distFade = std.exp(-std.length(worldPos.xz) * 0.065);
    const lit = base * (hemi * 0.75 + d.vec3f(0.85, 0.88, 0.95) * (ndotl * 0.65)) + d.vec3f(spec * 0.18);
    outCol = std.mix(d.vec3f(0.05, 0.08, 0.14), lit, distFade);
  } else {
    const dEdge = std.min(std.min(uv.x, 1.0 - uv.x), std.min(uv.y, 1.0 - uv.y));
    const fwEdge = std.max(std.fwidth(uv.x), std.fwidth(uv.y));
    const edgeMask = 1.0 - std.smoothstep(0.018, 0.032 + fwEdge * 1.5, dEdge);
    const rim = std.pow(1.0 - std.max(std.dot(N, V), 0.0), 3.0);
    const albedo = std.mix(color, d.vec3f(0.95, 0.98, 1.0), edgeMask * 0.55);
    outCol = albedo * (hemi * 0.8 + d.vec3f(1.0, 0.97, 0.92) * (ndotl * 0.88)) +
      d.vec3f(0.78, 0.90, 1.0) * (spec * 0.55 + rim * 0.22);
  }
  return d.vec4f(std.clamp(outCol, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
});
