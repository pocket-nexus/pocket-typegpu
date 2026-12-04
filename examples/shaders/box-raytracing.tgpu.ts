/**
 * Official TypeGPU Example Port: rendering/box-raytracing
 * Source: TypeGPU/apps/typegpu-docs/src/examples/rendering/box-raytracing/index.ts
 *
 * Real 7x7x7 translucent colored voxel grid raytracing on PlayStation 3 RSX:
 *   - Packs the 7x7x7 BoxStruct voxel grid into a hardware RSX 3D Volume Texture
 *     (`GCM_TEXTURE_DIMS_3D`, 8x8x8 RGBA8 Morton-swizzled via `createStorageDataTexture`).
 *   - Executes 3D ray-AABB intersection + exact 3D DDA traversal in an NV40 hardware `LOOP`,
 *     sampling `texture_3d<f32>` (`TEX ..., 3D`) at each voxel step.
 *   - Supports Beer-Lambert Glass mode (translucent colored crystal accumulation) and
 *     crisp Solid mode (per-face analytic lighting + specular).
 */
import { d, std, tgpu } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

export const BoxRayUniforms = d.struct({
  camPos: d.vec3f,
  aspect: d.f32,
  camRight: d.vec3f,
  density: d.f32,
  camUp: d.vec3f,
  solidMode: d.f32,
  camFwd: d.vec3f,
  time: d.f32,
});

const u = tgpu.uniform(BoxRayUniforms, 'fragment');
const voxelTex = tgpu.texture3d();
const voxelSamp = tgpu.sampler();

function backdrop(uv: d.v2f): d.v3f {
  'use gpu';
  const ndc = uv * 2.0 - d.vec2f(1.0, 1.0);
  const vig = std.clamp(1.0 - std.dot(ndc, ndc) * 0.28, 0.0, 1.0);
  const grad = std.mix(d.vec3f(0.03, 0.04, 0.09), d.vec3f(0.10, 0.14, 0.24), std.clamp(uv.y * 0.85 + 0.15, 0.0, 1.0));
  return grad * (0.72 + 0.35 * vig);
}

export const mainVertex = tgpu.vertexFn({
  in: { vid: d.builtin.vertexIndex },
  out: { position: d.builtin.position, uv: d.vec2f },
})(({ vid }) => {
  'use gpu';
  const positions = [d.vec2f(-1.0, -1.0), d.vec2f(3.0, -1.0), d.vec2f(-1.0, 3.0)];
  const uvs = [d.vec2f(0.0, 0.0), d.vec2f(2.0, 0.0), d.vec2f(0.0, 2.0)];
  return {
    position: d.vec4f(positions[vid], 0.0, 1.0),
    uv: uvs[vid],
  };
});

export const mainFragment = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})(({ uv }) => {
  'use gpu';
  const rd = std.normalize(
    u.$.camFwd * 1.55 +
      u.$.camRight * ((uv.x * 2.0 - 1.0) * u.$.aspect) +
      u.$.camUp * (uv.y * 2.0 - 1.0),
  );

  // Safe reciprocal ray direction to avoid division by zero on axis-aligned rays
  const sgn = std.step(d.vec3f(0.0), rd) * 2.0 - d.vec3f(1.0);
  const invRd = d.vec3f(
    1.0 / (rd.x + sgn.x * 0.0001),
    1.0 / (rd.y + sgn.y * 0.0001),
    1.0 / (rd.z + sgn.z * 0.0001),
  );

  // Ray-AABB intersection against [0, 7]^3 voxel grid
  let tEnter = 0.0;
  let tExit = 0.0;
  let faceN = d.vec3f(0.0, 0.0, -sgn.z);
  {
    const t0 = (d.vec3f(0.0) - u.$.camPos) * invRd;
    const t1 = (d.vec3f(7.0) - u.$.camPos) * invRd;
    const tMinV = std.min(t0, t1);
    const tMaxV = std.max(t0, t1);
    tEnter = std.max(std.max(tMinV.x, tMinV.y), std.max(tMinV.z, 0.001));
    tExit = std.min(std.min(tMaxV.x, tMaxV.y), tMaxV.z);
    if (tMinV.x >= tMinV.y && tMinV.x >= tMinV.z) {
      faceN = d.vec3f(-sgn.x, 0.0, 0.0);
    } else if (tMinV.y >= tMinV.z) {
      faceN = d.vec3f(0.0, -sgn.y, 0.0);
    }
  }

  let accum = d.vec3f(0.0, 0.0, 0.0);
  let trans = 1.0;

  if (tExit > tEnter) {
    let tCur = tEnter + 0.002;
    let cell = std.clamp(std.floor(u.$.camPos + rd * tCur), d.vec3f(0.0), d.vec3f(6.0));
    let tMax = (cell + std.step(d.vec3f(0.0), rd) - u.$.camPos) * invRd;
    const tDelta = std.abs(invRd);
    const lightDir = std.normalize(d.vec3f(0.55, 0.82, 0.45));
    const halfVec = std.normalize(lightDir - rd);

    // 3D DDA traversal across 7x7x7 voxel volume (max 21 voxel crossings)
    for (let stepIdx = 0; stepIdx < 22; stepIdx = stepIdx + 1) {
      if (
        cell.x < -0.1 || cell.x > 6.5 ||
        cell.y < -0.1 || cell.y > 6.5 ||
        cell.z < -0.1 || cell.z > 6.5
      ) {
        break;
      }

      let tNext = tMax.z;
      let axis = 2.0;
      if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
        tNext = tMax.x;
        axis = 0.0;
      } else if (tMax.y <= tMax.z) {
        tNext = tMax.y;
        axis = 1.0;
      }
      const segLen = std.max(0.0, std.min(tNext, tExit) - tCur);

      // Hardware RSX 3D texture fetch (`TEX R, uvw, texture[0], 3D;`)
      const vox = std.textureSample(voxelTex, voxelSamp, (cell + d.vec3f(0.5)) * 0.125);

      if (vox.a > 0.5) {
        const fracP = std.abs(std.fract(u.$.camPos + rd * tCur) - d.vec3f(0.5));
        const bevel = std.smoothstep(0.41, 0.495, std.max(std.max(fracP.x, fracP.y), fracP.z));
        const ndotl = std.max(std.dot(faceN, lightDir), 0.0);
        const rim = std.pow(1.0 - std.max(std.dot(faceN, -rd), 0.0), 2.5);
        const spec = std.pow(std.max(std.dot(faceN, halfVec), 0.0), 36.0);

        if (u.$.solidMode > 0.5) {
          accum =
            vox.rgb * (0.28 + 0.72 * ndotl + rim * 0.22) +
            d.vec3f(1.0, 0.98, 0.94) * (spec * 0.55 + bevel * 0.14);
          trans = 0.0;
          break;
        } else {
          const atten = std.exp(-segLen * u.$.density);
          const alpha = 1.0 - atten;
          const glow =
            vox.rgb * (0.42 + 0.55 * ndotl + rim * 0.28) +
            d.vec3f(1.0, 0.98, 0.95) * (spec * 0.35 + bevel * 0.16);
          accum = accum + glow * (trans * alpha);
          trans = trans * atten;
          if (trans < 0.04) {
            break;
          }
        }
      }

      tCur = tNext;
      if (axis < 0.5) {
        cell = cell + d.vec3f(sgn.x, 0.0, 0.0);
        tMax = tMax + d.vec3f(tDelta.x, 0.0, 0.0);
        faceN = d.vec3f(-sgn.x, 0.0, 0.0);
      } else if (axis < 1.5) {
        cell = cell + d.vec3f(0.0, sgn.y, 0.0);
        tMax = tMax + d.vec3f(0.0, tDelta.y, 0.0);
        faceN = d.vec3f(0.0, -sgn.y, 0.0);
      } else {
        cell = cell + d.vec3f(0.0, 0.0, sgn.z);
        tMax = tMax + d.vec3f(0.0, 0.0, tDelta.z);
        faceN = d.vec3f(0.0, 0.0, -sgn.z);
      }
    }
  }

  let col = accum + backdrop(uv) * trans;
  col = (col / (col + d.vec3f(0.75))) * 1.32;
  col = std.pow(std.clamp(col, d.vec3f(0.0), d.vec3f(1.0)), d.vec3f(1.05));
  return d.vec4f(col, 1.0);
});
