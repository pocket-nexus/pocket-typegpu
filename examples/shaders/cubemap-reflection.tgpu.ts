/**
 * Official TypeGPU Example Port: rendering/cubemap-reflection
 * Source: TypeGPU/apps/typegpu-docs/src/examples/rendering/cubemap-reflection/scene.ts
 *
 * Dual-pipeline RSX hardware CubeMap showcase in one TypeGPU module:
 *   1. `cubemap_skybox` (skyboxVertex / skyboxFragment): skybox sampling real RSX `CUBE` texture
 *   2. `cubemap_mesh`   (meshVertex   / meshFragment)  : smooth 3D indexed Torus/Sphere/Cube
 *      with Schlick Fresnel mirror reflection sampling real RSX `CUBE` texture (`TEX ..., CUBE;`)
 */
import { d, std, tgpu } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

export const CubeVpUniforms = d.struct({
  mvp: d.mat4x4f,
  model: d.mat4x4f,
  normalMat: d.mat3x3f,
});

export const CubeFpUniforms = d.struct({
  camPos: d.vec3f,
  reflectivity: d.f32,
  lightDir: d.vec3f,
  tintMix: d.f32,
  baseTint: d.vec3f,
  shininess: d.f32,
});

const vpU = tgpu.uniform(CubeVpUniforms, 'vertex');
const fpU = tgpu.uniform(CubeFpUniforms, 'fragment');
const envCube = tgpu.textureCube();
const envSamp = tgpu.sampler();

// ---------------- Pipeline 1: Skybox Cube ----------------

export const skyboxVertex = tgpu.vertexFn({
  in: {
    pos: d.vec3f,
  },
  out: {
    position: d.builtin.position,
    texDir: d.vec3f,
  },
})(({ pos }) => {
  'use gpu';
  const clip = std.mul(vpU.$.mvp, d.vec4f(pos.x, pos.y, pos.z, 1.0));
  return {
    position: d.vec4f(clip.x, clip.y, clip.w * 0.999, clip.w),
    texDir: pos,
  };
});

export const skyboxFragment = tgpu.fragmentFn({
  in: {
    texDir: d.vec3f,
  },
  out: d.vec4f,
})(({ texDir }) => {
  'use gpu';
  const dir = std.normalize(texDir);
  const env = std.textureSample(envCube, envSamp, dir);
  return d.vec4f(env.rgb, 1.0);
});

// ---------------- Pipeline 2: Reflective 3D Mesh ----------------

export const meshVertex = tgpu.vertexFn({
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

export const meshFragment = tgpu.fragmentFn({
  in: {
    worldPos: d.vec3f,
    worldNormal: d.vec3f,
    uv: d.vec2f,
  },
  out: d.vec4f,
})(({ worldPos, worldNormal }) => {
  'use gpu';
  const N = std.normalize(worldNormal);
  const V = std.normalize(fpU.$.camPos - worldPos);
  const L = std.normalize(fpU.$.lightDir);
  const H = std.normalize(L + V);

  // Hardware RSX CubeMap mirror reflection along reflect(-V, N)
  const reflDir = std.reflect(std.neg(V), N);
  const envSample = std.textureSample(envCube, envSamp, reflDir);

  // Schlick Fresnel approximation for physically convincing chrome/glass sheen
  const ndotv = std.max(std.dot(N, V), 0.0);
  const fresnel = 0.22 + 0.78 * std.pow(1.0 - ndotv, 4.0);
  const reflWeight = std.clamp(std.mix(fpU.$.reflectivity * 0.65, 0.98, fresnel), 0.0, 1.0);

  const ndotl = std.max(std.dot(N, L), 0.0);
  const spec = std.pow(std.max(std.dot(N, H), 0.0), fpU.$.shininess);

  const direct = fpU.$.baseTint * (0.16 + 0.65 * ndotl) + d.vec3f(1.0, 0.98, 0.95) * (spec * 0.75);
  const envTinted = envSample.rgb * std.mix(d.vec3f(1.0), fpU.$.baseTint * 1.15, fpU.$.tintMix);
  const finalCol = std.mix(direct, envTinted, reflWeight) + d.vec3f(1.0, 0.97, 0.92) * (spec * 0.45);
  return d.vec4f(std.clamp(finalCol, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
});
