// Official TypeGPU Example: simulation/boids (written in native 'use gpu' TS -> Cell 6xSPU + RSX)
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const Params = d.struct({
  separationDistance: d.f32,
  separationStrength: d.f32,
  alignmentDistance: d.f32,
  alignmentStrength: d.f32,
  cohesionDistance: d.f32,
  cohesionStrength: d.f32,
  triangleSize: d.f32,
  count: d.f32,
});

const TriangleData = d.struct({
  position: d.vec2f,
  velocity: d.vec2f,
});

const RenderUniforms = d.struct({
  colorPalette: d.vec4f,
  aspect: d.f32,
  pad0: d.f32,
  pad1: d.f32,
  pad2: d.f32,
});

const params = tgpu.uniform(Params, 'compute');
const currentPos = tgpu.storage(d.arrayOf(TriangleData), 'read');
const nextPos = tgpu.storage(d.arrayOf(TriangleData), 'read_write');
const u = tgpu.uniform(RenderUniforms, 'vertex');

export const simulateCompute = tgpu.computeFn({
  workgroupSize: [64],
})((gid) => {
  'use gpu';
  const index = gid.x;
  const total = std.arrayLength(currentPos);
  if (index >= total) {
    return;
  }

  let selfData = currentPos[index];
  let separation = d.vec2f(0.0, 0.0);
  let alignment = d.vec2f(0.0, 0.0);
  let cohesion = d.vec2f(0.0, 0.0);
  let alignmentCount: d.u32 = d.u32(0);
  let cohesionCount: d.u32 = d.u32(0);

  for (let i: d.u32 = d.u32(0); i < total; i++) {
    const other = currentPos[i];
    const dist = std.distance(selfData.position, other.position);
    if (dist < params.$.separationDistance) {
      separation += selfData.position - other.position;
    }
    if (dist < params.$.alignmentDistance) {
      alignment += other.velocity;
      alignmentCount++;
    }
    if (dist < params.$.cohesionDistance) {
      cohesion += other.position;
      cohesionCount++;
    }
  }

  if (alignmentCount > d.u32(0)) {
    alignment /= d.f32(alignmentCount);
  }
  if (cohesionCount > d.u32(0)) {
    cohesion /= d.f32(cohesionCount);
    cohesion -= selfData.position;
  }

  const velDelta =
    separation * params.$.separationStrength +
    alignment * params.$.alignmentStrength +
    cohesion * params.$.cohesionStrength;

  selfData.velocity += velDelta;
  const speed = std.clamp(std.length(selfData.velocity), 0.001, 0.012);
  selfData.velocity = std.normalize(selfData.velocity) * speed;
  selfData.position += selfData.velocity;

  const domain = (1.0 + params.$.triangleSize) * 2.0;
  selfData.position = (std.fract(selfData.position / domain + 0.5) - 0.5) * domain;

  nextPos[index] = selfData;
});

export const mainVertex = tgpu.vertexFn({
  in: { v: d.vec2f, center: d.vec2f, velocity: d.vec2f },
  out: { pos: d.builtin.position, color: d.vec4f },
})(({ v, center, velocity }) => {
  'use gpu';
  const angle = -std.atan2(velocity.x, velocity.y);
  const c = std.cos(angle);
  const s = std.sin(angle);
  const rotated = d.vec2f(v.x * c - v.y * s, v.x * s + v.y * c);
  const p = rotated + center;
  const col = std.sin(u.$.colorPalette.xyz + d.vec3f(angle)) * 0.45 + 0.45;
  return {
    pos: d.vec4f(p.x / u.$.aspect, p.y, 0.0, 1.0),
    color: d.vec4f(col, 1.0),
  };
});

export const mainFragment = tgpu.fragmentFn({
  in: { color: d.vec4f },
  out: d.vec4f,
})(({ color }) => {
  'use gpu';
  return color;
});
