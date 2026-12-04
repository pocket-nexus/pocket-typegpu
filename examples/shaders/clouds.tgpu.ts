// Official TypeGPU Example: rendering/clouds (written in native 'use gpu' TS)
// Volumetric cloud sea raymarching with golden-hour Henyey-Greenstein sun scattering.
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const CloudUniforms = d.struct({
  time: d.f32,
  aspect: d.f32,
  sunElev: d.f32,
  densityScale: d.f32,
  camYaw: d.f32,
  camPitch: d.f32,
  pad0: d.f32,
  pad1: d.f32,
});

const u = tgpu.uniform(CloudUniforms, 'fragment');

function cloudField(p: d.v3f, t: number): number {
  'use gpu';
  // Multi-octave trigonometric 3D cloud FBM (compact & smooth on RSX NV40)
  const q = p * 0.65 + d.vec3f(0.0, 0.0, t * 0.55);
  const w1 = std.sin(q.x * 1.3 + std.cos(q.z * 1.1)) * std.cos(q.y * 1.6 + std.sin(q.x * 0.9));
  const q2 = q * 2.15 + d.vec3f(1.7, -0.9, t * 0.35);
  const w2 = std.sin(q2.x + std.cos(q2.y * 1.2 + q2.z)) * 0.5;
  const q3 = q * 4.3 - d.vec3f(0.6, 1.4, -t * 0.25);
  const w3 = std.cos(q3.x + q3.z * 1.3 + std.sin(q3.y)) * 0.25;
  const fbm = (w1 + w2 + w3) * 0.42 + 0.52;
  // Soft vertical cloud slab centered around y = -0.35
  const h = std.abs(p.y + 0.35);
  const slab = std.clamp(1.0 - h * 0.68, 0.0, 1.0);
  return std.max(fbm * slab - 0.34, 0.0) * u.$.densityScale;
}

export const mainVertex = tgpu.vertexFn({
  in: { vid: d.builtin.vertexIndex },
  out: { pos: d.builtin.position, uv: d.vec2f },
})(({ vid }) => {
  'use gpu';
  const positions = [d.vec2f(-1.0, -1.0), d.vec2f(3.0, -1.0), d.vec2f(-1.0, 3.0)];
  const uvs = [d.vec2f(0.0, 0.0), d.vec2f(2.0, 0.0), d.vec2f(0.0, 2.0)];
  return { pos: d.vec4f(positions[vid], 0.0, 1.0), uv: uvs[vid] };
});

export const mainFragment = tgpu.fragmentFn({
  in: { inUv: d.vec2f },
  out: d.vec4f,
})(({ inUv }) => {
  'use gpu';
  let uv = inUv * 2.0 - 1.0;
  uv.x *= u.$.aspect;

  const cy = std.cos(u.$.camYaw);
  const sy = std.sin(u.$.camYaw);
  const cp = std.cos(u.$.camPitch);
  const sp = std.sin(u.$.camPitch);
  const r0 = d.vec3f(uv.x, uv.y * cp - sp, uv.y * sp + cp);
  const rd = std.normalize(d.vec3f(r0.x * cy + r0.z * sy, r0.y, -r0.x * sy + r0.z * cy));

  const sunDir = std.normalize(d.vec3f(0.42, u.$.sunElev, 0.82));
  const sunAmt = std.max(std.dot(rd, sunDir), 0.0);

  // Atmospheric gradient + golden sun disc & Mie halo
  const horizon = d.vec3f(0.95, 0.66, 0.45);
  const zenith = d.vec3f(0.08, 0.24, 0.62);
  let sky = std.mix(horizon, zenith, std.pow(std.clamp(rd.y * 0.95 + 0.12, 0.0, 1.0), 0.55));
  sky += d.vec3f(1.0, 0.68, 0.32) * std.pow(sunAmt, 8.0) * 0.65;
  sky += d.vec3f(1.0, 0.96, 0.84) * std.pow(sunAmt, 96.0) * 1.6;

  // Volumetric raymarch through sculpted cumulus bank
  const ro = d.vec3f(std.sin(u.$.time * 0.35) * 0.6, 0.55 + std.cos(u.$.time * 0.4) * 0.12, 0.0);
  let sumCol: d.v3f = d.vec3f(0.0);
  let trans: number = 1.0;
  let dist: number = 0.8;

  for (let i: number = 0.0; i < 26.0; i += 1.0) {
    if (trans < 0.04) {
      break;
    }
    const p = ro + rd * dist;
    const dens = cloudField(p, u.$.time);
    if (dens > 0.01) {
      // Directional sun self-shadowing with crisp silver lining & cool cloud base
      const shadowDens = cloudField(p + sunDir * 0.55, u.$.time);
      const lit = std.exp(-shadowDens * 3.4);
      const brightCol = d.vec3f(1.0, 0.94, 0.84) * (0.85 + 0.65 * std.pow(sunAmt, 4.0));
      const darkCol = d.vec3f(0.20, 0.28, 0.48);
      const sampleCol = std.mix(darkCol, brightCol, std.clamp(lit, 0.0, 1.0));

      const alpha = 1.0 - std.exp(-dens * 0.72);
      sumCol += sampleCol * alpha * trans;
      trans *= 1.0 - alpha;
    }
    dist += 0.36;
  }

  const finalCol = sumCol + sky * trans;
  const mapped = finalCol / (finalCol + d.vec3f(0.28)) * 1.18;
  return d.vec4f(std.clamp(mapped, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
});
