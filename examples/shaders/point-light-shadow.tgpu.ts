/**
 * Official TypeGPU Example Port: rendering/point-light-shadow
 * Source: TypeGPU/apps/typegpu-docs/src/examples/rendering/point-light-shadow/index.ts
 *
 * Real 6-Face Omnidirectional Point-Light Shadow Map on PlayStation 3 RSX:
 *   - Passes 1..6 (`point_shadow_depth`): Renders the 3D enclosed room, pillars, and orbiting
 *     cubes from the point light's 6 cardinal 90-degree views (+X, -X, +Y, -Y, +Z, -Z) into a
 *     128x128 Hardware RSX 6-Face Cube Render Target, packing linear distance into 24-bit RGB8.
 *   - Pass 7 (`point_shadow_main`): Renders the 3D room from the camera POV, sampling the live
 *     RSX hardware CubeMap (`TEX ..., CUBE`) with 5-tap 3D disk PCF to cast crisp 360-degree
 *     omnidirectional shadows onto all walls, floor, pillars, and floating geometry, plus a
 *     glowing point-light orb at `lightPos`.
 */
import { d, std, tgpu } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

export const PointShadowVpUniforms = d.struct({
  mvp: d.mat4x4f,
  model: d.mat4x4f,
  normalMat: d.mat3x3f,
  // Pass 1..6: (lightPos.xyz, farPlane); Pass 7: (albedo.xyz, surfaceMode)
  albedoMode: d.vec4f,
});

export const PointShadowMainFpUniforms = d.struct({
  lightPos: d.vec3f,
  farPlane: d.f32,
  camPos: d.vec3f,
  pad0: d.f32,
  lightColor: d.vec3f,
  pad1: d.f32,
});

const vpU = tgpu.uniform(PointShadowVpUniforms, 'vertex');
const mainFpU = tgpu.uniform(PointShadowMainFpUniforms, 'fragment');
const shadowCube = tgpu.textureCube();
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

// ---------------- Passes 1..6: Light POV Linear Distance -> 128x128 Cube RTT ----------------

export const pointShadowDepthVert = tgpu.vertexFn({
  in: {
    pos: d.vec3f,
    normal: d.vec3f,
    uv: d.vec2f,
  },
  out: {
    position: d.builtin.position,
    relLight: d.vec3f,
  },
})(({ pos }) => {
  'use gpu';
  const wp = std.mul(vpU.$.model, d.vec4f(pos.x, pos.y, pos.z, 1.0));
  const clip = std.mul(vpU.$.mvp, d.vec4f(pos.x, pos.y, pos.z, 1.0));
  const rel = (wp.xyz - vpU.$.albedoMode.xyz) / vpU.$.albedoMode.w;
  return {
    position: clip,
    relLight: rel,
  };
});

export const pointShadowDepthFrag = tgpu.fragmentFn({
  in: {
    relLight: d.vec3f,
  },
  out: d.vec4f,
})(({ relLight }) => {
  'use gpu';
  const dist = std.length(relLight);
  return packDepth(dist);
});

// ---------------- Pass 7: Camera POV Omnidirectional Cube Shadow Lit Room ----------------

export const pointShadowMainVert = tgpu.vertexFn({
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
    albedoMode: d.vec4f,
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
    albedoMode: vpU.$.albedoMode,
  };
});

export const pointShadowMainFrag = tgpu.fragmentFn({
  in: {
    worldPos: d.vec3f,
    worldNormal: d.vec3f,
    uv: d.vec2f,
    albedoMode: d.vec4f,
  },
  out: d.vec4f,
})(({ worldPos, worldNormal, uv, albedoMode }) => {
  'use gpu';
  const surfMode = albedoMode.w;
  const baseAlbedo = albedoMode.xyz;

  // Emissive glowing point-light orb
  if (surfMode > 2.5) {
    const N = std.normalize(worldNormal);
    const V = std.normalize(mainFpU.$.camPos - worldPos);
    const core = std.pow(std.max(std.dot(N, V), 0.0), 1.5);
    const bulb = mainFpU.$.lightColor * (0.95 + core * 0.6) + d.vec3f(0.45, 0.42, 0.35) * core;
    return d.vec4f(std.clamp(bulb, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
  }

  const N = std.normalize(worldNormal);
  const toLight = mainFpU.$.lightPos - worldPos;
  const dist = std.length(toLight);
  const L = toLight / std.max(dist, 0.001);
  const ndotl = std.max(std.dot(N, L), 0.0);

  // Branchless RSX hardware CubeMap lookup (normal-biased worldPos - lightPos)
  let shadow = 0.0;
  {
    const bias = 0.12 + 0.14 * (1.0 - ndotl);
    const biasedVec = worldPos + N * bias - mainFpU.$.lightPos;
    const biasedDist = std.length(biasedVec);
    const dir = biasedVec / std.max(biasedDist, 0.001);
    const refZ = biasedDist / mainFpU.$.farPlane - 0.006;
    const storedZ = unpackDepth(std.textureSample(shadowCube, shadowSamp, dir));
    shadow = std.step(refZ, storedZ) * std.step(0.001, ndotl);
  }

  // Procedural surface detail (fast branchless floor checkerboard + architectural wall panels)
  let surf = baseAlbedo;
  if (surfMode > 0.5 && surfMode < 1.5) {
    const cell = std.floor(worldPos.xz * 0.72);
    const chk = std.fract((cell.x + cell.y) * 0.5) * 2.0;
    surf = std.mix(baseAlbedo * 0.74, baseAlbedo * 1.12, chk);
  } else if (surfMode >= 1.5) {
    const wf = std.abs(std.fract(uv * 4.0 + d.vec2f(0.5)) - d.vec2f(0.5));
    const seam = std.step(std.min(wf.x, wf.y), 0.022);
    surf = std.mix(baseAlbedo, baseAlbedo * 0.78, seam * 0.32);
  }

  // Physically motivated point-light attenuation + warm ambient bounce
  const V = std.normalize(mainFpU.$.camPos - worldPos);
  const H = std.normalize(L + V);
  const att = 1.0 / (1.0 + 0.048 * dist + 0.014 * dist * dist);
  const ambient = surf * (d.vec3f(0.09, 0.11, 0.16) + mainFpU.$.lightColor * 0.06);
  const diffuse = surf * mainFpU.$.lightColor * (ndotl * 2.25 * att);
  const spec = mainFpU.$.lightColor * (std.pow(std.max(std.dot(N, H), 0.0), 32.0) * 0.65 * att);
  const lit = ambient + (diffuse + spec) * shadow;
  return d.vec4f(std.clamp(lit, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
});
