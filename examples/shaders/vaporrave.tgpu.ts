// Official TypeGPU Example: simple/vaporrave (written in native 'use gpu' TS with tgpu.slot!)
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const Uniforms = d.struct({
  floorAngle: d.f32,
  sphereAngle: d.f32,
  glowIntensity: d.f32,
  aspect: d.f32,
  sphereColor: d.vec4f,
});

const u = tgpu.uniform(Uniforms, 'fragment');

function floorCircles(uv: d.v2f, angle: number): d.v3f {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  const centered = d.vec2f(uv.x, uv.y - 12.0);
  const uvRot = d.vec2f(centered.x * c - centered.y * s, centered.x * s + centered.y * c);
  const uvN = std.fract(uvRot / 1.2);
  const d2 = d.vec2f(0.5, 0.5) - uvN;
  const distO = std.sqrt(d2.x * d2.x + d2.y * d2.y);
  return std.mix(d.vec3f(0.0), d.vec3f(0.92, 0.21, 0.96), std.exp(-5.0 * distO));
}

function floorGrid(uv: d.v2f, angle: number): d.v3f {
  'use gpu';
  const uvN = std.fract(d.vec2f(uv.x, uv.y + angle) / 1.2);
  const diff = std.abs(d.vec2f(0.5, 0.5) - uvN);
  const d2 = diff * diff;
  const d4 = d2 * d2;
  const sdf = std.pow(std.max(d4.x + d4.y, 0.0001), 0.25) - 0.5;
  return std.mix(d.vec3f(0.0), d.vec3f(0.92, 0.21, 0.96), std.exp(7.0 * sdf));
}

// TypeGPU slot specialized at compile time into vaporrave_circles & vaporrave_grid
const floorPatternSlot = tgpu.slot(floorCircles);

function sphereWaveNoise(p: d.v3f, t: number): number {
  'use gpu';
  const q = p * 1.15 + d.vec3f(t * 0.6, -t * 0.45, t * 0.35);
  const n1 = std.sin(q.x * 1.9 + std.cos(q.y * 2.1 + q.z * 1.7));
  const n2 = std.cos(q.y * 2.7 - std.sin(q.z * 2.3 + q.x * 1.5));
  return (n1 * 0.55 + n2 * 0.45) * 0.55;
}

function getSphereDist(p: d.v3f, angle: number): number {
  'use gpu';
  const lp = p - d.vec3f(0.0, 6.0, 12.0);
  const cz = std.cos(-angle * 0.3);
  const sz = std.sin(-angle * 0.3);
  const rz = d.vec3f(lp.x * cz - lp.y * sz, lp.x * sz + lp.y * cz, lp.z);
  const cx = std.cos(-angle * 0.7);
  const sx = std.sin(-angle * 0.7);
  const rp = d.vec3f(rz.x, rz.y * cx - rz.z * sx, rz.y * sx + rz.z * cx);

  const radius = 3.0 + std.sin(angle) * 0.85;
  const rawDist = std.length(rp) - radius;
  let n: number = 0.0;
  if (rawDist < 1.2) {
    n = sphereWaveNoise(rp, angle);
  }
  return rawDist + n;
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

  const ro = d.vec3f(0.0, 2.0, -1.0);
  const rd = std.normalize(d.vec3f(uv.x, uv.y, 1.0));

  let dO: number = 0.0;
  let glow: d.v3f = d.vec3f(0.0);
  let hitSphere: number = 0.0;
  let hitPos: d.v3f = ro;

  for (let i: number = 0.0; i < 52.0; i += 1.0) {
    const p = ro + rd * dO;
    const flD = p.y + 1.0;
    const spD = getSphereDist(p, u.$.sphereAngle);
    const sceneD = std.min(flD, spD);

    glow += u.$.sphereColor.xyz * std.exp(-std.max(spD, 0.0) * 1.15);
    dO += std.max(sceneD, 0.02);

    if (dO > 19.0) {
      dO = 19.0;
      hitPos = ro + rd * 19.0;
      break;
    }
    if (sceneD < 0.025) {
      hitPos = p;
      hitSphere = std.select(0.0, 1.0, spD <= flD);
      break;
    }
  }

  const flCol = floorPatternSlot.$(hitPos.xz, u.$.floorAngle);
  const baseCol = std.mix(flCol, u.$.sphereColor.xyz * 1.35, hitSphere);

  const y = rd.y * dO + ro.y - 2.0;
  const sky = std.mix(
    d.vec4f(0.1, 0.0, 0.2, 1.0),
    d.vec4f(0.28, 0.0, 0.54, 1.0),
    std.clamp(y / 19.0 + 0.35, 0.0, 1.0),
  );
  const fog = std.min(dO / 19.0, 1.0);
  const sceneCol = std.mix(d.vec4f(baseCol, 1.0), sky, fog);
  return std.mix(sceneCol, d.vec4f(glow * 0.24, 1.0), u.$.glowIntensity);
});
