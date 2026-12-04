// Official TypeGPU Example: simulation/gravity
// Cell 6xSPU 3D N-Body Orbital Gravity Simulation (320 Celestial Bodies) + RSX 3D Additive Glow Rendering.
// Auto-dispatched multi-buffer SPU kernel (bodiesIn -> bodiesOut + vertsOut) with ZERO manual C glue.
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const Body = d.struct({
  pos: d.vec3f,
  mass: d.f32,
  vel: d.vec3f,
  hue: d.f32,
});

const StarVert = d.struct({
  posU: d.vec4f,
  colV: d.vec4f,
});

const GravityParams = d.struct({
  count: d.u32,
  paused: d.u32,
  dt: d.f32,
  softening: d.f32,
  camRight: d.vec3f,
  gConst: d.f32,
  camUp: d.vec3f,
  pointScale: d.f32,
});

const RenderUniforms = d.struct({
  mvp: d.mat4x4f,
});

const params = tgpu.uniform(GravityParams, 'compute');
const bodiesIn = tgpu.storage(d.arrayOf(Body), 'read');
const bodiesOut = tgpu.storage(d.arrayOf(Body), 'read_write');
const vertsOut = tgpu.storage(d.arrayOf(StarVert), 'read_write');

const u = tgpu.uniform(RenderUniforms, 'vertex');

function starColor(hue: number, isStar: number): d.v3f {
  'use gpu';
  if (isStar > 0.5) {
    return d.vec3f(1.0, 0.88, 0.58);
  }
  const r = 0.52 + 0.48 * std.cos(6.28318 * (hue + 0.0));
  const g = 0.52 + 0.48 * std.cos(6.28318 * (hue + 0.28));
  const b = 0.58 + 0.42 * std.cos(6.28318 * (hue + 0.58));
  return d.vec3f(r, g, b);
}

// 3D N-Body Newtonian gravity + billboard vertex expansion running across all 6 Cell SPUs
export const gravityStepCompute = tgpu.computeFn({
  workgroupSize: [64],
})((gid) => {
  'use gpu';
  const idx = gid.x;
  const total = params.$.count;
  if (idx >= total) {
    return;
  }

  const self = bodiesIn[idx];
  let pos = self.pos;
  let vel = self.vel;
  const mass = self.mass;
  const hue = self.hue;

  if (params.$.paused === d.u32(0)) {
    let acc = d.vec3f(0.0, 0.0, 0.0);
    const soft2 = params.$.softening * params.$.softening;
    const gConst = params.$.gConst;

    for (let j: d.u32 = d.u32(0); j < total; j++) {
      if (j === idx) {
        continue;
      }
      const other = bodiesIn[j];
      const diff = other.pos - pos;
      const dist2 = std.dot(diff, diff) + soft2;
      const invDist = 1.0 / std.sqrt(dist2);
      const invDist3 = invDist * invDist * invDist;
      acc += diff * (gConst * other.mass * invDist3);
    }

    vel += acc * params.$.dt;
    pos += vel * params.$.dt;
  }

  bodiesOut[idx] = Body({
    pos: pos,
    mass: mass,
    vel: vel,
    hue: hue,
  });

  // Expand 3D body into camera-facing billboard quad directly on Cell SPU
  const isStar = mass > 15.0 ? 1.0 : 0.0;
  const baseRad = isStar > 0.5 ? 0.95 : (0.14 + std.min(mass * 0.038, 0.14));
  const rad = baseRad * params.$.pointScale;
  const rVec = params.$.camRight * rad;
  const uVec = params.$.camUp * rad;
  const col = starColor(hue, isStar);

  const p0 = pos - rVec - uVec;
  const p1 = pos + rVec - uVec;
  const p2 = pos + rVec + uVec;
  const p3 = pos - rVec + uVec;

  const baseV = idx * d.u32(4);
  vertsOut[baseV + d.u32(0)] = StarVert({ posU: d.vec4f(p0, -1.0), colV: d.vec4f(col, -1.0) });
  vertsOut[baseV + d.u32(1)] = StarVert({ posU: d.vec4f(p1, 1.0), colV: d.vec4f(col, -1.0) });
  vertsOut[baseV + d.u32(2)] = StarVert({ posU: d.vec4f(p2, 1.0), colV: d.vec4f(col, 1.0) });
  vertsOut[baseV + d.u32(3)] = StarVert({ posU: d.vec4f(p3, -1.0), colV: d.vec4f(col, 1.0) });
});

export const mainVertex = tgpu.vertexFn({
  in: { posU: d.vec4f, colV: d.vec4f },
  out: { pos: d.builtin.position, uv: d.vec2f, color: d.vec3f },
})((input) => {
  'use gpu';
  const clip = std.mul(u.$.mvp, d.vec4f(input.posU.xyz, 1.0));
  return {
    pos: clip,
    uv: d.vec2f(input.posU.w, input.colV.w),
    color: input.colV.xyz,
  };
});

export const mainFragment = tgpu.fragmentFn({
  in: { uv: d.vec2f, color: d.vec3f },
  out: d.vec4f,
})(({ uv, color }) => {
  'use gpu';
  const r2 = std.dot(uv, uv);
  const edge = std.clamp(1.0 - r2, 0.0, 1.0);
  const fade = edge * edge;
  const core = std.exp(-r2 * 18.0) * fade;
  const halo = std.exp(-r2 * 5.2) * 0.52 * fade;
  const glow = core * 1.35 + halo;
  const rgb = color * glow + d.vec3f(1.0, 0.97, 0.90) * (core * 0.72);
  return d.vec4f(rgb, glow);
});
