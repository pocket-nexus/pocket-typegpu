// Official TypeGPU Example: simulation/slime-mold (written in native 'use gpu' TS -> Cell 6xSPU + RSX)
// Physarum polycephalum biological transport network: 6xSPU trail diffusion + 2048 sensing agents
// rendered with bioluminescent color ramps at native 1080p 60 FPS on PS3!
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const SlimeParams = d.struct({
  gridSize: d.u32,
  agentCount: d.u32,
  moveSpeed: d.f32,
  sensorAngle: d.f32,
  sensorDist: d.f32,
  turnSpeed: d.f32,
  evaporation: d.f32,
  seed: d.u32,
});

const RenderUniforms = d.struct({
  aspect: d.f32,
  paletteMode: d.f32,
  glowBoost: d.f32,
  pad0: d.f32,
});

const params = tgpu.uniform(SlimeParams, 'compute');
const trailIn = tgpu.storage(d.arrayOf(d.u32), 'read');
const trailOut = tgpu.storage(d.arrayOf(d.u32), 'read_write');

const u = tgpu.uniform(RenderUniforms, 'fragment');
const trailTex = tgpu.texture2d();
const trailSamp = tgpu.sampler();

// 2D 3x3 box-blur diffusion + evaporation kernel compiled to Cell 6xSPU C99
export const diffuseCompute = tgpu.computeFn({
  workgroupSize: [8, 8],
})((gid) => {
  'use gpu';
  const size = params.$.gridSize;
  const x = gid.x;
  const y = gid.y;
  if (x >= size || y >= size) {
    return;
  }

  const xm = (x + size - d.u32(1)) % size;
  const xp = (x + d.u32(1)) % size;
  const ym = (y + size - d.u32(1)) % size;
  const yp = (y + d.u32(1)) % size;

  const s0 = trailIn[ym * size + xm] + trailIn[ym * size + x] + trailIn[ym * size + xp];
  const s1 = trailIn[y * size + xm] + trailIn[y * size + x] * d.u32(2) + trailIn[y * size + xp];
  const s2 = trailIn[yp * size + xm] + trailIn[yp * size + x] + trailIn[yp * size + xp];
  const blurred = d.f32(s0 + s1 + s2) * 0.1;
  const decayed = std.max(blurred * params.$.evaporation - 0.65, 0.0);
  trailOut[y * size + x] = d.u32(std.min(decayed, 255.0));
});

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
  const centered = (inUv - d.vec2f(0.5, 0.5)) * d.vec2f(u.$.aspect, 1.0);
  const uv = centered + d.vec2f(0.5, 0.5);
  const inBounds = std.step(0.0, uv.x) * std.step(uv.x, 1.0) * std.step(0.0, uv.y) * std.step(uv.y, 1.0);

  const sampleVal = std.textureSample(trailTex, trailSamp, std.clamp(uv, d.vec2f(0.0), d.vec2f(0.999))).x;
  const v = std.clamp(std.pow(std.max(sampleVal * u.$.glowBoost, 0.0001), 0.78), 0.0, 1.0);

  // Palette 0: Bioluminescent Cyan/Gold  |  Palette 1: Cyber Magenta/Violet  |  Palette 2: Emerald Slime
  const p0 = std.mix(
    std.mix(d.vec3f(0.01, 0.03, 0.07), d.vec3f(0.04, 0.62, 0.85), std.clamp(v * 1.6, 0.0, 1.0)),
    d.vec3f(0.98, 0.96, 0.72),
    std.smoothstep(0.52, 0.96, v),
  );
  const p1 = std.mix(
    std.mix(d.vec3f(0.03, 0.01, 0.06), d.vec3f(0.75, 0.12, 0.92), std.clamp(v * 1.6, 0.0, 1.0)),
    d.vec3f(1.0, 0.78, 0.95),
    std.smoothstep(0.52, 0.96, v),
  );
  const p2 = std.mix(
    std.mix(d.vec3f(0.01, 0.04, 0.02), d.vec3f(0.18, 0.85, 0.36), std.clamp(v * 1.6, 0.0, 1.0)),
    d.vec3f(0.92, 1.0, 0.62),
    std.smoothstep(0.52, 0.96, v),
  );

  const c01 = std.mix(p0, p1, std.step(0.5, u.$.paletteMode));
  const col = std.mix(c01, p2, std.step(1.5, u.$.paletteMode));
  const outCol = std.mix(d.vec3f(0.01, 0.015, 0.03), col, inBounds);
  return d.vec4f(outCol, 1.0);
});
