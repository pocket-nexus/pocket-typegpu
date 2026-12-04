// Official TypeGPU Example: rendering/phong-reflection (written in native 'use gpu' TS)
// Interactive Blinn-Phong reflection model lab with rotating 3D torus + orbiting specular sphere.
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const PhongUniforms = d.struct({
  time: d.f32,
  aspect: d.f32,
  ambient: d.f32,
  diffuse: d.f32,
  specular: d.f32,
  shininess: d.f32,
  camYaw: d.f32,
  camPitch: d.f32,
  rotTrig: d.vec4f,
});

const u = tgpu.uniform(PhongUniforms, 'fragment');

function sdTorus(p: d.v3f, rMajor: number, rMinor: number): number {
  'use gpu';
  const q = d.vec2f(std.length(p.xz) - rMajor, p.y);
  return std.length(q) - rMinor;
}

function rotObj(p: d.v3f): d.v3f {
  'use gpu';
  const rx = d.vec3f(
    p.x,
    p.y * u.$.rotTrig.x - p.z * u.$.rotTrig.y,
    p.y * u.$.rotTrig.y + p.z * u.$.rotTrig.x,
  );
  return d.vec3f(
    rx.x * u.$.rotTrig.z + rx.z * u.$.rotTrig.w,
    rx.y,
    -rx.x * u.$.rotTrig.w + rx.z * u.$.rotTrig.z,
  );
}

function sceneDist(p: d.v3f): number {
  'use gpu';
  const lp = p - d.vec3f(0.0, 0.15, 0.0);
  const dTor = sdTorus(rotObj(lp), 0.92, 0.31);
  const dSph = std.length(lp) - 0.44;
  return std.min(dTor, dSph);
}

function sceneNormal(p: d.v3f): d.v3f {
  'use gpu';
  const e = 0.005;
  const c = sceneDist(p);
  return std.normalize(
    d.vec3f(
      sceneDist(p + d.vec3f(e, 0.0, 0.0)) - c,
      sceneDist(p + d.vec3f(0.0, e, 0.0)) - c,
      sceneDist(p + d.vec3f(0.0, 0.0, e)) - c,
    ),
  );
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

  const ro = d.vec3f(std.sin(u.$.camYaw) * 3.1, 0.95 + u.$.camPitch * 1.1, std.cos(u.$.camYaw) * 3.1);
  const fwd = std.normalize(d.vec3f(0.0, 0.12, 0.0) - ro);
  const right = std.normalize(std.cross(fwd, d.vec3f(0.0, 1.0, 0.0)));
  const up = std.cross(right, fwd);
  const rd = std.normalize(fwd * 1.75 + right * uv.x + up * uv.y);

  const bg = std.mix(d.vec3f(0.05, 0.07, 0.12), d.vec3f(0.14, 0.19, 0.30), std.clamp(inUv.y, 0.0, 1.0));

  let t: number = 0.0;
  let hit: number = 0.0;
  for (let i: number = 0.0; i < 40.0; i += 1.0) {
    const p = ro + rd * t;
    const dS = sceneDist(p);
    if (dS < 0.004) {
      hit = 1.0;
      break;
    }
    t += dS;
    if (t > 10.0) {
      break;
    }
  }

  let outCol: d.v3f = bg;
  if (hit > 0.5) {
    const p = ro + rd * t;
    const n = sceneNormal(p);
    const v = -rd;
    const lp = p - d.vec3f(0.0, 0.15, 0.0);
    const isSphere = std.step(std.length(lp) - 0.45, 0.01);
    const albedo = std.mix(d.vec3f(0.24, 0.56, 0.96), d.vec3f(0.98, 0.54, 0.18), isSphere);

    // Key warm light + rim cool light
    const l1 = std.normalize(d.vec3f(std.cos(u.$.time * 0.8) * 3.0, 2.6, std.sin(u.$.time * 0.8) * 3.0));
    const l2 = std.normalize(d.vec3f(-2.5, 1.4, -2.0));

    const diff1 = std.max(std.dot(n, l1), 0.0);
    const diff2 = std.max(std.dot(n, l2), 0.0);

    const r1 = std.reflect(-l1, n);
    const spec1 = std.pow(std.max(std.dot(r1, v), 0.0), u.$.shininess);
    const r2 = std.reflect(-l2, n);
    const spec2 = std.pow(std.max(std.dot(r2, v), 0.0), u.$.shininess * 0.6);

    const ambCol = albedo * u.$.ambient;
    const diffCol = albedo * (diff1 * d.vec3f(1.0, 0.94, 0.86) + diff2 * d.vec3f(0.35, 0.55, 0.95)) * u.$.diffuse;
    const specCol = (d.vec3f(1.0, 0.97, 0.92) * spec1 + d.vec3f(0.55, 0.78, 1.0) * spec2 * 0.55) * u.$.specular;
    const rim = std.pow(1.0 - std.max(std.dot(n, v), 0.0), 3.0) * 0.25;

    outCol = std.clamp(ambCol + diffCol + specCol + d.vec3f(rim), d.vec3f(0.0), d.vec3f(1.0));
  } else if (rd.y < -0.001) {
    const ft = (-1.15 - ro.y) / rd.y;
    if (ft > 0.0 && ft < 18.0) {
      const fp = ro + rd * ft;
      const g = std.abs(std.fract(fp.xz * 1.2) - 0.5);
      const line = std.smoothstep(0.04, 0.0, std.min(g.x, g.y));
      const floorCol = std.mix(d.vec3f(0.06, 0.08, 0.14), d.vec3f(0.22, 0.34, 0.55), line * 0.6);
      const fog = std.smoothstep(2.5, 14.0, ft);
      outCol = std.mix(floorCol, bg, fog);
    }
  }

  return d.vec4f(outCol, 1.0);
});
