// Official TypeGPU Example: algorithms/sort
// Live Cell 6xSPU Parallel Atomic Counting/Radix Sort!
// Pass 1: 6xSPU concurrent LL/SC atomicAdd histogram across 512 keys (0..255)
// Pass 2: Local Store workgroupVar + workgroupBarrier exclusive prefix sum
// Pass 3: 6xSPU concurrent LL/SC atomicAdd offset reservation + atomicStore scatter
// Verified live in JS via buffer.read() (monotonic non-decreasing + exact multiset checksum)!
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const SortParams = d.struct({
  count: d.u32,
  buckets: d.u32,
  pad0: d.u32,
  pad1: d.u32,
});

const RenderUniforms = d.struct({
  aspect: d.f32,
  progress: d.f32,
  verifiedOk: d.f32,
  time: d.f32,
});

const params = tgpu.uniform(SortParams, 'compute');

const keysIn = tgpu.storage(d.arrayOf(d.u32), 'read');
const histAtomic = tgpu.storage(d.arrayOf(d.atomic(d.u32)), 'read_write');
const offsetsAtomic = tgpu.storage(d.arrayOf(d.atomic(d.u32)), 'read_write');
const keysOutAtomic = tgpu.storage(d.arrayOf(d.atomic(d.u32)), 'read_write');

const wgScan = tgpu.workgroupVar(d.arrayOf(d.u32, 256));

const u = tgpu.uniform(RenderUniforms, 'fragment');
const barsTex = tgpu.texture2d();
const barsSamp = tgpu.sampler();

// Pass 1: 6xSPU parallel atomic histogram (real Cell MFC LL/SC atomicAdd)
export const sortHistogram = tgpu.computeFn({
  workgroupSize: [64, 1, 1],
})((gid) => {
  'use gpu';
  const i = gid.x;
  if (i >= params.$.count) {
    return;
  }
  const key = keysIn[i] & d.u32(255);
  std.atomicAdd(histAtomic[key], d.u32(1));
});

// Pass 2: Parallel Hillis-Steele exclusive prefix sum in SPU Local Store (workgroupVar + workgroupBarrier)
export const sortPrefix = tgpu.computeFn({
  workgroupSize: [256, 1, 1],
  in: {
    lid: d.builtin.localInvocationId,
  },
})((input) => {
  'use gpu';
  const tid = input.lid.x;
  // Atomically read & clear histogram bucket so next sort starts clean!
  const val = std.atomicExchange(histAtomic[tid], d.u32(0));
  wgScan.$[tid] = val;
  std.workgroupBarrier();

  for (let offset: d.u32 = d.u32(1); offset < d.u32(256); offset = offset * d.u32(2)) {
    let addVal: d.u32 = d.u32(0);
    if (tid >= offset) {
      addVal = wgScan.$[tid - offset];
    }
    std.workgroupBarrier();
    wgScan.$[tid] = wgScan.$[tid] + addVal;
    std.workgroupBarrier();
  }

  // Convert inclusive scan to exclusive prefix sum and store in atomic offsets
  let excl: d.u32 = d.u32(0);
  if (tid > d.u32(0)) {
    excl = wgScan.$[tid - d.u32(1)];
  }
  std.atomicStore(offsetsAtomic[tid], excl);
});

// Pass 3: 6xSPU parallel LL/SC atomic scatter into final sorted output array!
export const sortScatter = tgpu.computeFn({
  workgroupSize: [64, 1, 1],
})((gid) => {
  'use gpu';
  const i = gid.x;
  if (i >= params.$.count) {
    return;
  }
  const key = keysIn[i] & d.u32(255);
  const dstIdx = std.atomicAdd(offsetsAtomic[key], d.u32(1));
  std.atomicStore(keysOutAtomic[dstIdx], key);
});

export const mainVertex = tgpu.vertexFn({
  in: { vid: d.builtin.vertexIndex },
  out: { pos: d.builtin.position, uv: d.vec2f },
})((input) => {
  'use gpu';
  const positions = [d.vec2f(-1.0, -1.0), d.vec2f(3.0, -1.0), d.vec2f(-1.0, 3.0)];
  const uvs = [d.vec2f(0.0, 0.0), d.vec2f(2.0, 0.0), d.vec2f(0.0, 2.0)];
  return { pos: d.vec4f(positions[input.vid], 0.0, 1.0), uv: uvs[input.vid] };
});

function rainbowSpectrum(t: number): d.v3f {
  'use gpu';
  const r = 0.52 + 0.48 * std.cos(6.28318 * (t * 0.85 + 0.00));
  const g = 0.52 + 0.48 * std.cos(6.28318 * (t * 0.85 + 0.33));
  const b = 0.52 + 0.48 * std.cos(6.28318 * (t * 0.85 + 0.67));
  return d.vec3f(r, g, b);
}

export const mainFragment = tgpu.fragmentFn({
  in: { inUv: d.vec2f },
  out: d.vec4f,
})((input) => {
  'use gpu';
  const uv = input.inUv;
  // Background dark studio slate
  let col = std.mix(d.vec3f(0.025, 0.038, 0.075), d.vec3f(0.055, 0.078, 0.145), uv.y);

  // Subtle horizontal guide lines in chart area
  const marginX = 0.055;
  const chartBottom = 0.18;
  const chartTop = 0.84;

  if (uv.x >= marginX && uv.x <= 1.0 - marginX && uv.y >= chartBottom && uv.y <= chartTop) {
    const cx = (uv.x - marginX) / (1.0 - 2.0 * marginX);
    const cy = (uv.y - chartBottom) / (chartTop - chartBottom);

    // Subtle chart frame & gridlines
    const gridY = std.abs(std.fract(cy * 4.0) - 0.5);
    const gLine = 1.0 - std.smoothstep(0.485, 0.5, gridY);
    col = col + d.vec3f(0.08, 0.14, 0.24) * gLine;

    // Sample row 0 (unsorted) and row 1 (sorted) from 512x2 texture
    const rawVal = std.textureSample(barsTex, barsSamp, d.vec2f(cx, 0.25)).x;
    const sortedVal = std.textureSample(barsTex, barsSamp, d.vec2f(cx, 0.75)).x;

    // Animated sweep across bars when progress < 1.0
    const sweep = std.smoothstep(cx - 0.04, cx + 0.01, u.$.progress);
    const barVal = std.mix(rawVal, sortedVal, sweep);
    const h = 0.04 + barVal * 0.94;

    if (cy <= h) {
      const grad = 0.62 + 0.48 * (cy / std.max(h, 0.05));
      const spec = rainbowSpectrum(barVal);
      // Thin crisp vertical bar separator every bar
      const barFrac = std.abs(std.fract(cx * 256.0) - 0.5);
      const sep = 1.0 - std.smoothstep(0.38, 0.5, barFrac) * 0.22;
      col = spec * grad * sep;
      // Glowing cap at top of each bar
      const cap = std.smoothstep(h - 0.022, h, cy);
      col = col + d.vec3f(0.45, 0.52, 0.60) * cap;
    }

    // Active sorting scanline beam during animated sweep
    if (u.$.progress > 0.01 && u.$.progress < 0.99) {
      const beam = std.exp(-std.abs(cx - u.$.progress) * 90.0);
      col = col + d.vec3f(0.55, 0.95, 1.0) * (beam * 0.85);
    }

    // Crisp verified chart border
    const borderX = std.min(cx, 1.0 - cx);
    const borderY = std.min(cy, 1.0 - cy);
    if (borderX < 0.004 || borderY < 0.006) {
      const bCol = std.mix(d.vec3f(0.95, 0.30, 0.35), d.vec3f(0.22, 0.92, 0.58), u.$.verifiedOk);
      col = std.mix(col, bCol, 0.75);
    }
  } else if (uv.x >= marginX && uv.x <= 1.0 - marginX && uv.y < chartBottom && uv.y >= 0.08) {
    // Soft floor reflection beneath the bars
    const cx = (uv.x - marginX) / (1.0 - 2.0 * marginX);
    const ry = (chartBottom - uv.y) / 0.10;
    const rawVal = std.textureSample(barsTex, barsSamp, d.vec2f(cx, 0.25)).x;
    const sortedVal = std.textureSample(barsTex, barsSamp, d.vec2f(cx, 0.75)).x;
    const sweep = std.smoothstep(cx - 0.04, cx + 0.01, u.$.progress);
    const barVal = std.mix(rawVal, sortedVal, sweep);
    col = col + rainbowSpectrum(barVal) * ((1.0 - ry) * (1.0 - ry) * 0.24);
  }

  return d.vec4f(std.clamp(col, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
});
