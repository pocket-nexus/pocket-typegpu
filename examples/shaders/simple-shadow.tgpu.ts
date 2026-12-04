/**
 * Official TypeGPU Example Port: rendering/simple-shadow
 * Source: TypeGPU/apps/typegpu-docs/src/examples/rendering/simple-shadow/index.ts
 *
 * Real 2-Pass Offscreen Shadow Map RTT on PlayStation 3 RSX:
 *   Pass 1 (`shadow_depth`): Renders 3D scene from directional light POV into a 512x512
 *     offscreen RTT encoding 24-bit linear depth into RGB8 (`packDepth`).
 *   Pass 2 (`shadow_main`): Renders 3D scene from camera POV, transforms worldPos by
 *     `lightViewProj` (`mat4x4f * vec4f` in FP2.0!), performs 2x2 PCF soft shadow filtering
 *     on the 512x512 Shadow Map RTT with slope-scaled bias, and shades with Blinn-Phong!
 */
import { d, std, tgpu } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

export const ShadowVpUniforms = d.struct({
  mvp: d.mat4x4f,
  model: d.mat4x4f,
  normalMat: d.mat3x3f,
});

export const ShadowFpUniforms = d.struct({
  lightViewProj: d.mat4x4f,
  camPos: d.vec3f,
  isFloor: d.f32,
  lightDir: d.vec3f,
  visMode: d.f32, // 0 = lit + shadow, 1 = shadow mask only
  albedo: d.vec3f,
  texelSize: d.f32,
});

const vpU = tgpu.uniform(ShadowVpUniforms, 'vertex');
const fpU = tgpu.uniform(ShadowFpUniforms, 'fragment');
const shadowMap = tgpu.texture2d();
const shadowSamp = tgpu.sampler();

function packDepth(depth: number): d.v4f {
  'use gpu';
  const c = std.clamp(depth, 0.0, 0.99999);
  const enc = std.fract(d.vec3f(1.0, 255.0, 65025.0) * c);
  const adj = enc - d.vec3f(enc.y, enc.z, 0.0) * (1.0 / 255.0);
  return d.vec4f(adj.x, adj.y, adj.z, 1.0);
}

function unpackDepth(rgba: d.v4f): number {
  'use gpu';
  return std.dot(rgba.xyz, d.vec3f(1.0, 1.0 / 255.0, 1.0 / 65025.0));
}

// ---------------- Pass 1: Light POV Depth -> 512x512 Offscreen RTT ----------------

export const shadowVert = tgpu.vertexFn({
  in: {
    pos: d.vec3f,
    normal: d.vec3f,
    uv: d.vec2f,
  },
  out: {
    position: d.builtin.position,
    depthCoord: d.vec2f,
  },
})(({ pos }) => {
  'use gpu';
  const clip = std.mul(vpU.$.mvp, d.vec4f(pos.x, pos.y, pos.z, 1.0));
  return {
    position: clip,
    depthCoord: d.vec2f(clip.z, clip.w),
  };
});

export const shadowFrag = tgpu.fragmentFn({
  in: {
    depthCoord: d.vec2f,
  },
  out: d.vec4f,
})(({ depthCoord }) => {
  'use gpu';
  const z = depthCoord.x / depthCoord.y;
  return packDepth(z);
});

// ---------------- Pass 2: Camera POV Lit + 2x2 PCF Soft Shadow Scene ----------------

export const mainVert = tgpu.vertexFn({
  in: {
    pos: d.vec3f,
    normal: d.vec3f,
    uv: d.vec2f,
  },
  out: {
    position: d.builtin.position,
    worldPos: d.vec3f,
    worldNormal: d.vec3f,
    uv: d.vec2f,
  },
})(({ pos, normal, uv }) => {
  'use gpu';
  const wp = std.mul(vpU.$.model, d.vec4f(pos.x, pos.y, pos.z, 1.0));
  const clip = std.mul(vpU.$.mvp, d.vec4f(pos.x, pos.y, pos.z, 1.0));
  const wn = std.normalize(std.mul(vpU.$.normalMat, normal));
  return {
    position: clip,
    worldPos: wp.xyz,
    worldNormal: wn,
    uv,
  };
});

export const mainFrag = tgpu.fragmentFn({
  in: {
    worldPos: d.vec3f,
    worldNormal: d.vec3f,
    uv: d.vec2f,
  },
  out: d.vec4f,
})(({ worldPos, worldNormal, uv }) => {
  'use gpu';
  const N = std.normalize(worldNormal);
  const L = std.normalize(fpU.$.lightDir);
  const V = std.normalize(fpU.$.camPos - worldPos);
  const H = std.normalize(L + V);
  const ndotl = std.max(std.dot(N, L), 0.0);

  // Transform world position into light clip space (mat4x4f * vec4f in FP2.0)
  const lp4 = std.mul(fpU.$.lightViewProj, d.vec4f(worldPos.x, worldPos.y, worldPos.z, 1.0));
  const invW = 1.0 / lp4.w;
  const curDepth = lp4.z * invW;
  const suv = d.vec2f(lp4.x * invW * 0.5 + 0.5, 0.5 - lp4.y * invW * 0.5);

  const bias = std.max(0.004, 0.012 * (1.0 - ndotl));
  const halfTs = fpU.$.texelSize * 0.65;

  // 2x2 PCF soft shadow taps from 512x512 Offscreen RTT
  let shadow = 1.0;
  if (suv.x > 0.01 && suv.x < 0.99 && suv.y > 0.01 && suv.y < 0.99 && curDepth > 0.0 && curDepth < 1.0) {
    const refZ = curDepth - bias;
    const s00 = std.step(refZ, unpackDepth(std.textureSample(shadowMap, shadowSamp, suv + d.vec2f(-halfTs, -halfTs))));
    const s10 = std.step(refZ, unpackDepth(std.textureSample(shadowMap, shadowSamp, suv + d.vec2f(halfTs, -halfTs))));
    const s01 = std.step(refZ, unpackDepth(std.textureSample(shadowMap, shadowSamp, suv + d.vec2f(-halfTs, halfTs))));
    const s11 = std.step(refZ, unpackDepth(std.textureSample(shadowMap, shadowSamp, suv + d.vec2f(halfTs, halfTs))));
    shadow = (s00 + s10 + s01 + s11) * 0.25;
  }

  let surfColor = fpU.$.albedo;
  if (fpU.$.isFloor > 0.5) {
    const g = worldPos.xz * 0.65;
    const cell = std.floor(g);
    const chk = std.fract((cell.x + cell.y) * 0.5) * 2.0;
    const frac = std.abs(std.fract(g + d.vec2f(0.5)) - d.vec2f(0.5));
    const fw = std.fwidth(g);
    const grid = std.max(
      1.0 - std.smoothstep(0.0, fw.x * 1.6 + 0.012, frac.x),
      1.0 - std.smoothstep(0.0, fw.y * 1.6 + 0.012, frac.y),
    );
    const tile = std.mix(fpU.$.albedo * 0.86, fpU.$.albedo * 1.08, chk);
    surfColor = std.mix(tile, d.vec3f(0.82, 0.88, 1.0), grid * 0.25);
  } else {
    const dEdge = std.min(std.min(uv.x, 1.0 - uv.x), std.min(uv.y, 1.0 - uv.y));
    const edge = 1.0 - std.smoothstep(0.015, 0.04, dEdge);
    surfColor = std.mix(fpU.$.albedo, d.vec3f(1.0, 0.98, 0.95), edge * 0.25);
  }

  const ambient = surfColor * d.vec3f(0.22, 0.26, 0.38);
  const diffuse = surfColor * d.vec3f(1.0, 0.96, 0.88) * (ndotl * 1.05);
  const spec = d.vec3f(1.0, 0.97, 0.92) * (std.pow(std.max(std.dot(N, H), 0.0), 32.0) * 0.45);
  const lit = ambient + (diffuse + spec) * shadow;

  const distFade = std.exp(-std.length(worldPos.xz) * 0.045);
  const shaded = fpU.$.isFloor > 0.5 ? std.mix(d.vec3f(0.05, 0.08, 0.14), lit, distFade) : lit;
  const outCol = std.mix(shaded, d.vec3f(shadow, shadow, shadow), fpU.$.visMode);
  return d.vec4f(std.clamp(outCol, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
});
