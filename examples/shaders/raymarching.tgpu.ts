// Official TypeGPU Example: rendering/ray-marching (written in native 'use gpu' TS)
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const Uniforms = d.struct({
  time: d.f32,
  aspect: d.f32,
  camYaw: d.f32,
  camPitch: d.f32,
  s1Off: d.vec4f,
  s2Off: d.vec4f,
  rotTrig: d.vec4f,
});

const Shape = d.struct({
  color: d.vec3f,
  dist: d.f32,
});

const u = tgpu.uniform(Uniforms, 'fragment');

function sdBoxFrame3d(p: d.v3f, b: d.v3f, e: number): number {
  'use gpu';
  const p1 = std.abs(p) - b;
  const q = std.abs(p1 + e) - e;
  const p0 = std.max(p1, d.vec3f(0.0));
  const q0 = std.max(q, d.vec3f(0.0));
  const p2 = p0 * p0;
  const q2 = q0 * q0;
  const d1 = std.sqrt(p2.x + q2.y + q2.z) + std.min(std.max(p1.x, std.max(q.y, q.z)), 0.0);
  const d2 = std.sqrt(q2.x + p2.y + q2.z) + std.min(std.max(q.x, std.max(p1.y, q.z)), 0.0);
  const d3 = std.sqrt(q2.x + q2.y + p2.z) + std.min(std.max(q.x, std.max(q.y, p1.z)), 0.0);
  return std.min(std.min(d1, d2), d3);
}

function checkerBoard(uv: d.v2f): number {
  'use gpu';
  const fuv = std.floor(uv);
  return std.abs(fuv.x + fuv.y) % 2.0;
}

function smoothShapeUnion(a: Shape, b: Shape, k: number): Shape {
  'use gpu';
  const h = std.max(k - std.abs(a.dist - b.dist), 0.0) / k;
  const m = h * h;
  const dist = std.min(a.dist, b.dist) - m * k * 0.25;
  const weight = m + std.select(0.0, 1.0 - m, a.dist > b.dist);
  const color = std.mix(a.color, b.color, weight);
  return Shape({ color, dist });
}

function rotFrame(lp: d.v3f): d.v3f {
  'use gpu';
  const rx = d.vec3f(
    lp.x,
    lp.y * u.$.rotTrig.x - lp.z * u.$.rotTrig.y,
    lp.y * u.$.rotTrig.y + lp.z * u.$.rotTrig.x,
  );
  return d.vec3f(
    rx.x * u.$.rotTrig.z - rx.y * u.$.rotTrig.w,
    rx.x * u.$.rotTrig.w + rx.y * u.$.rotTrig.z,
    rx.z,
  );
}

function getMorphingDist(p: d.v3f): number {
  'use gpu';
  const localP = p - d.vec3f(0.0, 2.0, 6.0);
  const bound = std.length(localP) - 1.95;
  let dm: number = bound;
  if (bound < 0.25) {
    const d1 = std.length(localP - u.$.s1Off.xyz) - 0.5;
    const d2 = std.length(localP - u.$.s2Off.xyz) - 0.3;
    const d3 = sdBoxFrame3d(rotFrame(localP), d.vec3f(0.7), 0.1);
    const h12 = std.max(0.1 - std.abs(d1 - d2), 0.0) * 10.0;
    const d12 = std.min(d1, d2) - h12 * h12 * 0.025;
    const h123 = std.max(0.2 - std.abs(d12 - d3), 0.0) * 5.0;
    dm = std.min(d12, d3) - h123 * h123 * 0.05;
  }
  return std.min(dm, p.y);
}

function getSceneShape(p: d.v3f): Shape {
  'use gpu';
  const localP = p - d.vec3f(0.0, 2.0, 6.0);
  const sp1 = Shape({ color: d.vec3f(0.4, 0.5, 1.0), dist: std.length(localP - u.$.s1Off.xyz) - 0.5 });
  const sp2 = Shape({ color: d.vec3f(1.0, 0.8, 0.2), dist: std.length(localP - u.$.s2Off.xyz) - 0.3 });
  const bx = Shape({ color: d.vec3f(1.0, 0.3, 0.3), dist: sdBoxFrame3d(rotFrame(localP), d.vec3f(0.7), 0.1) });
  const morph = smoothShapeUnion(smoothShapeUnion(sp1, sp2, 0.1), bx, 0.2);
  const flCol = std.mix(d.vec3f(1.0), d.vec3f(0.2), checkerBoard(p.xz * 2.0));
  return Shape({ color: std.select(morph.color, flCol, morph.dist > p.y), dist: std.min(morph.dist, p.y) });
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

  const cp = std.cos(u.$.camPitch);
  const sp = std.sin(u.$.camPitch);
  const cy = std.cos(u.$.camYaw);
  const sy = std.sin(u.$.camYaw);
  const r0 = d.vec3f(uv.x, uv.y * cp - sp, uv.y * sp + cp);
  const rd = std.normalize(d.vec3f(r0.x * cy + r0.z * sy, r0.y, -r0.x * sy + r0.z * cy));
  const ro = d.vec3f(0.0, 2.0, 3.0);

  let dO: number = 0.0;
  for (let i: number = 0.0; i < 64.0; i += 1.0) {
    const p = ro + rd * dO;
    const dS = getMorphingDist(p);
    dO += dS;
    if (dO > 30.0 || dS < 0.002) {
      break;
    }
  }
  dO = std.min(dO, 30.0);

  const p = ro + rd * dO;
  const hit = getSceneShape(p);
  const fog = std.pow(std.min(dO / 30.0, 1.0), 0.7);

  const e = 0.01;
  const nx = getMorphingDist(p + d.vec3f(e, 0.0, 0.0)) - hit.dist;
  const ny = getMorphingDist(p + d.vec3f(0.0, e, 0.0)) - hit.dist;
  const nz = getMorphingDist(p + d.vec3f(0.0, 0.0, e)) - hit.dist;
  const n = std.normalize(d.vec3f(nx, ny, nz));

  const lightPos = d.vec3f(std.cos(u.$.time) * 3.0, 6.0 + std.sin(u.$.time) * 3.0, 4.0);
  const toLight = lightPos - p;
  const shadowMaxT = std.length(toLight);
  const l = std.normalize(toLight);
  const diff = std.max(std.dot(n, l), 0.0);

  let shadow: number = 1.0;
  let st: number = 0.1;
  for (let j: number = 0.0; j < 24.0; j += 1.0) {
    if (st >= shadowMaxT) {
      break;
    }
    const h = getMorphingDist(p + l * st);
    if (h < 0.002) {
      shadow = 0.0;
      break;
    }
    shadow = std.min(shadow, (16.0 * h) / st);
    st += std.max(h, 0.02);
  }

  const litColor = hit.color * (0.22 + 0.85 * diff);
  const finalColor = std.mix(litColor * 0.48, litColor, std.clamp(shadow, 0.0, 1.0));
  return std.mix(d.vec4f(finalColor, 1.0), d.vec4f(0.7, 0.8, 0.9, 1.0), fog);
});
