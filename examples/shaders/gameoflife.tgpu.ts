// Official TypeGPU Example: simulation/game-of-life (written in native 'use gpu' TS -> Cell 6xSPU 2D + RSX)
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const GolParams = d.struct({
  gridSize: d.u32,
  brushX: d.f32,
  brushY: d.f32,
  brushActive: d.u32,
  brushRadius: d.f32,
  paused: d.u32,
  seed: d.u32,
  initRandom: d.u32,
});

const RenderUniforms = d.struct({
  aspect: d.f32,
  zoom: d.f32,
  centerX: d.f32,
  centerY: d.f32,
  brushX: d.f32,
  brushY: d.f32,
  brushRadius: d.f32,
  gridSize: d.f32,
});

const params = tgpu.uniform(GolParams, 'compute');
const currentGrid = tgpu.storage(d.arrayOf(d.u32), 'read');
const nextGrid = tgpu.storage(d.arrayOf(d.u32), 'read_write');

const u = tgpu.uniform(RenderUniforms, 'fragment');
const stateTex = tgpu.texture2d();
const stateSamp = tgpu.sampler();

export const stepCompute = tgpu.computeFn({
  workgroupSize: [8, 8],
})((gid) => {
  'use gpu';
  const size = params.$.gridSize;
  const x = gid.x;
  const y = gid.y;
  if (x >= size || y >= size) {
    return;
  }
  const idx = y * size + x;

  if (params.$.initRandom !== d.u32(0)) {
    let h: d.u32 = (x * d.u32(374761393)) ^ (y * d.u32(668265263)) ^ (params.$.seed * d.u32(2246822519));
    h = (h ^ (h >> d.u32(13))) * d.u32(1274126177);
    h = h ^ (h >> d.u32(16));
    const alive = std.select(d.u32(0), d.u32(255), (h & d.u32(7)) < d.u32(2));
    nextGrid[idx] = alive;
    return;
  }

  const curVal = currentGrid[idx];
  let nextVal: d.u32 = curVal;

  if (params.$.paused === d.u32(0)) {
    const xm = (x + size - d.u32(1)) % size;
    const xp = (x + d.u32(1)) % size;
    const ym = (y + size - d.u32(1)) % size;
    const yp = (y + d.u32(1)) % size;

    let neighbors: d.u32 = d.u32(0);
    if (currentGrid[ym * size + xm] >= d.u32(255)) { neighbors++; }
    if (currentGrid[ym * size + x] >= d.u32(255)) { neighbors++; }
    if (currentGrid[ym * size + xp] >= d.u32(255)) { neighbors++; }
    if (currentGrid[y * size + xm] >= d.u32(255)) { neighbors++; }
    if (currentGrid[y * size + xp] >= d.u32(255)) { neighbors++; }
    if (currentGrid[yp * size + xm] >= d.u32(255)) { neighbors++; }
    if (currentGrid[yp * size + x] >= d.u32(255)) { neighbors++; }
    if (currentGrid[yp * size + xp] >= d.u32(255)) { neighbors++; }

    const isAlive = curVal >= d.u32(255);
    if ((isAlive && (neighbors === d.u32(2) || neighbors === d.u32(3))) || (!isAlive && neighbors === d.u32(3))) {
      nextVal = d.u32(255);
    } else if (curVal > d.u32(18)) {
      nextVal = curVal - d.u32(18);
    } else {
      nextVal = d.u32(0);
    }
  }

  if (params.$.brushActive !== d.u32(0)) {
    const fx = (d.f32(x) + 0.5) / d.f32(size);
    const fy = (d.f32(y) + 0.5) / d.f32(size);
    const dx = fx - params.$.brushX;
    const dy = fy - params.$.brushY;
    if (dx * dx + dy * dy <= params.$.brushRadius * params.$.brushRadius) {
      const h = (x * d.u32(1597334677)) ^ (y * d.u32(3812015801)) ^ (params.$.seed * d.u32(279470273));
      if ((h & d.u32(3)) !== d.u32(0)) {
        nextVal = d.u32(255);
      }
    }
  }

  nextGrid[idx] = nextVal;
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
  const uv = centered / u.$.zoom + d.vec2f(u.$.centerX, u.$.centerY);

  const inBounds = std.step(0.0, uv.x) * std.step(uv.x, 1.0) * std.step(0.0, uv.y) * std.step(uv.y, 1.0);
  const cell = std.textureSample(stateTex, stateSamp, std.clamp(uv, d.vec2f(0.0), d.vec2f(0.999)));

  const cellFrac = std.fract(uv * u.$.gridSize);
  const border = std.step(0.07, cellFrac.x) * std.step(0.07, cellFrac.y);

  const bg = d.vec3f(0.04, 0.06, 0.11);
  const trail = d.vec3f(0.14, 0.42, 0.85);
  const alive = d.vec3f(0.45, 0.96, 1.0);
  const isLive = std.step(0.95, cell.x);
  const cTrail = std.mix(bg, trail, cell.x * 0.9);
  const cellCol = std.mix(cTrail, alive, isLive) * std.mix(0.75, 1.0, border);

  const dBrush = std.distance(uv, d.vec2f(u.$.brushX, u.$.brushY));
  const ring = std.smoothstep(0.008, 0.002, std.abs(dBrush - u.$.brushRadius));

  const frameCol = std.mix(d.vec3f(0.02, 0.03, 0.06), cellCol, inBounds);
  const finalCol = std.mix(frameCol, d.vec3f(1.0, 0.85, 0.25), ring * 0.85);
  return d.vec4f(finalCol, 1.0);
});
