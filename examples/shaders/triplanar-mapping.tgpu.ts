/**
 * Official TypeGPU Example Port: rendering/triplanar-mapping
 * Source: TypeGPU/apps/typegpu-docs/src/examples/rendering/triplanar-mapping/index.ts
 *
 * Real 3D indexed mesh Triplanar Texture Mapping on PlayStation 3 RSX:
 *   - Uses `mat4x4f` MVP + `mat3x3f` normal matrix, Z24S8 depth test & backface culling.
 *   - Projects X / Y / Z world-space planes onto seamless procedural 2D albedo (`uTex0`) and
 *     tangent-space bump/normal (`uTex1`) textures in RSX VRAM, weighted by
 *     `pow(abs(worldNormal), sharpness)` to eliminate UV poles & seams on any 3D surface!
 */
import { d, std, tgpu } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

export const TriplanarVpUniforms = d.struct({
  mvp: d.mat4x4f,
  model: d.mat4x4f,
  normalMat: d.mat3x3f,
});

export const TriplanarFpUniforms = d.struct({
  camPos: d.vec3f,
  sharpness: d.f32,
  lightDir: d.vec3f,
  texScale: d.f32,
  bumpStrength: d.f32,
  showWeights: d.f32,
  rimTint: d.vec2f,
});

const vpU = tgpu.uniform(TriplanarVpUniforms, 'vertex');
const fpU = tgpu.uniform(TriplanarFpUniforms, 'fragment');
const albedoTex = tgpu.texture2d();
const normalTex = tgpu.texture2d();
const texSamp = tgpu.sampler();

export const mainVertex = tgpu.vertexFn({
  in: {
    pos: d.vec3f,
    normal: d.vec3f,
    uv: d.vec2f,
  },
  out: {
    position: d.builtin.position,
    worldPos: d.vec3f,
    worldNormal: d.vec3f,
    localPos: d.vec3f,
  },
})(({ pos, normal }) => {
  'use gpu';
  const wp = std.mul(vpU.$.model, d.vec4f(pos.x, pos.y, pos.z, 1.0));
  const clip = std.mul(vpU.$.mvp, d.vec4f(pos.x, pos.y, pos.z, 1.0));
  const wn = std.normalize(std.mul(vpU.$.normalMat, normal));
  return {
    position: clip,
    worldPos: wp.xyz,
    worldNormal: wn,
    localPos: pos,
  };
});

export const mainFragment = tgpu.fragmentFn({
  in: {
    worldPos: d.vec3f,
    worldNormal: d.vec3f,
    localPos: d.vec3f,
  },
  out: d.vec4f,
})(({ worldPos, worldNormal, localPos }) => {
  'use gpu';
  const N = std.normalize(worldNormal);
  const absN = std.abs(N);

  // Sharpness-controlled triplanar blend weights: pow(|N|, sharpness) normalized
  const rawW = std.pow(std.max(absN, d.vec3f(0.0001)), d.vec3f(fpU.$.sharpness));
  const wSum = std.max(rawW.x + rawW.y + rawW.z, 0.0001);
  const w = rawW / wSum;

  // Object-space triplanar coordinates so texture sticks cleanly to rotating 3D geometry
  const p = localPos * fpU.$.texScale;
  const sgn = std.step(d.vec3f(0.0), N) * 2.0 - d.vec3f(1.0);
  const uvX = d.vec2f(p.z * sgn.x, p.y);
  const uvY = d.vec2f(p.x * sgn.y, p.z);
  const uvZ = d.vec2f(p.x * sgn.z, p.y);

  // Triplanar albedo blend from RSX repeat texture (uTex0)
  const ax = std.textureSample(albedoTex, texSamp, uvX);
  const ay = std.textureSample(albedoTex, texSamp, uvY);
  const az = std.textureSample(albedoTex, texSamp, uvZ);
  const albedo = ax.rgb * w.x + ay.rgb * w.y + az.rgb * w.z;

  // Triplanar normal/roughness detail blend from RSX repeat texture (uTex1)
  const nxS = std.textureSample(normalTex, texSamp, uvX);
  const nyS = std.textureSample(normalTex, texSamp, uvY);
  const nzS = std.textureSample(normalTex, texSamp, uvZ);

  const tx = nxS.xyz * 2.0 - d.vec3f(1.0);
  const ty = nyS.xyz * 2.0 - d.vec3f(1.0);
  const tz = nzS.xyz * 2.0 - d.vec3f(1.0);

  // Whiteout-style world-space normal perturbation blended by triplanar weights
  const detail =
    d.vec3f(0.0, tx.y, tx.x * sgn.x) * w.x +
    d.vec3f(ty.x * sgn.y, 0.0, ty.y) * w.y +
    d.vec3f(tz.x * sgn.z, tz.y, 0.0) * w.z;
  const shadedN = std.normalize(N + detail * fpU.$.bumpStrength);
  const roughness = std.clamp(nxS.a * w.x + nyS.a * w.y + nzS.a * w.z, 0.12, 0.95);

  const L = std.normalize(fpU.$.lightDir);
  const V = std.normalize(fpU.$.camPos - worldPos);
  const H = std.normalize(L + V);

  const ndotl = std.max(std.dot(shadedN, L), 0.0);
  const ndoth = std.max(std.dot(shadedN, H), 0.0);
  const ndotv = std.max(std.dot(shadedN, V), 0.0);

  // Hemispheric ambient + directional key light + cool fill + roughness-modulated specular
  const hemi = std.mix(d.vec3f(0.10, 0.12, 0.18), d.vec3f(0.28, 0.31, 0.38), shadedN.y * 0.5 + 0.5);
  const fillL = std.normalize(d.vec3f(-0.65, -0.25, -0.55));
  const fill = std.max(std.dot(shadedN, fillL), 0.0) * 0.24;

  const specPow = std.mix(72.0, 10.0, roughness);
  const specAmt = std.pow(ndoth, specPow) * (1.0 - roughness * 0.72) * 0.78;
  const rim = std.pow(1.0 - ndotv, 3.0) * 0.32;

  const lit =
    albedo * (hemi + d.vec3f(1.02, 0.97, 0.90) * (ndotl * 0.92) + d.vec3f(0.45, 0.65, 0.95) * fill) +
    d.vec3f(1.0, 0.97, 0.92) * specAmt +
    d.vec3f(0.42, 0.72, 1.0) * rim;

  const outCol = std.mix(lit, w, fpU.$.showWeights);
  return d.vec4f(std.clamp(outCol, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
});
