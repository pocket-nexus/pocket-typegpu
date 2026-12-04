// Official TypeGPU Example: algorithms/matrix-multiplication
// Cell 6xSPU 8x8 Tiled Shared-Memory Matrix Multiplication (var<workgroup> + workgroupBarrier)
// with JS buffer.read() CPU verification + 3-Panel RSX Heatmap Visualization (A x B = C).
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const MatMulParams = d.struct({
  size: d.u32,
  pad0: d.u32,
  pad1: d.u32,
  pad2: d.u32,
});

const RenderUniforms = d.struct({
  aspect: d.f32,
  matSize: d.f32,
  time: d.f32,
  verifiedOk: d.f32,
});

const params = tgpu.uniform(MatMulParams, 'compute');
const matA = tgpu.storage(d.arrayOf(d.f32), 'read');
const matB = tgpu.storage(d.arrayOf(d.f32), 'read');
const matC = tgpu.storage(d.arrayOf(d.f32), 'read_write');

const tileA = tgpu.workgroupVar(d.arrayOf(d.f32, 64));
const tileB = tgpu.workgroupVar(d.arrayOf(d.f32, 64));

const u = tgpu.uniform(RenderUniforms, 'fragment');
const texA = tgpu.texture2d();
const texB = tgpu.texture2d();
const texC = tgpu.texture2d();
const samp = tgpu.sampler();

// 8x8 Tiled Shared-Memory MatMul running across all 6 Cell SPUs in Local Store SRAM
export const matmulTiledCompute = tgpu.computeFn({
  workgroupSize: [8, 8, 1],
  in: {
    gid: d.builtin.globalInvocationId,
    lid: d.builtin.localInvocationId,
    wid: d.builtin.workgroupId,
  },
})((input) => {
  'use gpu';
  const n = params.$.size;
  const numTiles = (n + d.u32(7)) / d.u32(8);
  const row = input.wid.y * d.u32(8) + input.lid.y;
  const col = input.wid.x * d.u32(8) + input.lid.x;
  const localRow = input.lid.y;
  const localCol = input.lid.x;
  const tileIdx = localRow * d.u32(8) + localCol;

  let acc: d.f32 = 0.0;

  for (let tileIdxStep: d.u32 = d.u32(0); tileIdxStep < numTiles; tileIdxStep++) {
    const aCol = tileIdxStep * d.u32(8) + localCol;
    let valA: d.f32 = 0.0;
    if (row < n && aCol < n) {
      valA = matA[row * n + aCol];
    }
    tileA.$[tileIdx] = valA;

    const bRow = tileIdxStep * d.u32(8) + localRow;
    let valB: d.f32 = 0.0;
    if (bRow < n && col < n) {
      valB = matB[bRow * n + col];
    }
    tileB.$[tileIdx] = valB;

    std.workgroupBarrier();

    for (let k: d.u32 = d.u32(0); k < d.u32(8); k++) {
      acc += tileA.$[localRow * d.u32(8) + k] * tileB.$[k * d.u32(8) + localCol];
    }

    std.workgroupBarrier();
  }

  if (row < n && col < n) {
    matC[row * n + col] = acc;
  }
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

function tileGrid(p: d.v2f, n: number): number {
  'use gpu';
  const f = std.fract(p * (n * 0.125));
  const e = std.min(std.min(f.x, 1.0 - f.x), std.min(f.y, 1.0 - f.y));
  return std.step(e, 0.03) * 0.22;
}

export const mainFragment = tgpu.fragmentFn({
  in: { inUv: d.vec2f },
  out: d.vec4f,
})(({ inUv }) => {
  'use gpu';
  // Work in aspect-corrected centered space: x in [-aspect, aspect], y in [-1, 1]
  const p = d.vec2f((inUv.x - 0.5) * 2.0 * u.$.aspect, (inUv.y - 0.5) * 2.0);
  let col = d.vec3f(0.035, 0.055, 0.115);

  // 3 Square Panels: A (left), B (center), C = A*B (right)
  const half = 0.44;
  const cy = -0.08;
  const invSize = 1.0 / (half * 2.0);

  // Panel A
  const dA = std.abs(p - d.vec2f(-1.08, cy)) - d.vec2f(half, half);
  if (dA.x <= 0.025 && dA.y <= 0.025) {
    if (dA.x <= 0.0 && dA.y <= 0.0) {
      const uvA = (p - d.vec2f(-1.08 - half, cy - half)) * invSize;
      col = std.textureSample(texA, samp, uvA).xyz + d.vec3f(0.22, 0.52, 0.78) * tileGrid(uvA, u.$.matSize);
    } else {
      col = d.vec3f(0.22, 0.74, 0.97);
    }
  }

  // Panel B
  const dB = std.abs(p - d.vec2f(0.0, cy)) - d.vec2f(half, half);
  if (dB.x <= 0.025 && dB.y <= 0.025) {
    if (dB.x <= 0.0 && dB.y <= 0.0) {
      const uvB = (p - d.vec2f(-half, cy - half)) * invSize;
      col = std.textureSample(texB, samp, uvB).xyz + d.vec3f(0.55, 0.38, 0.92) * tileGrid(uvB, u.$.matSize);
    } else {
      col = d.vec3f(0.66, 0.45, 0.98);
    }
  }

  // Panel C = A * B (bright emerald verified border!)
  const dC = std.abs(p - d.vec2f(1.08, cy)) - d.vec2f(half, half);
  if (dC.x <= 0.028 && dC.y <= 0.028) {
    if (dC.x <= 0.0 && dC.y <= 0.0) {
      const uvC = (p - d.vec2f(1.08 - half, cy - half)) * invSize;
      col = std.textureSample(texC, samp, uvC).xyz + d.vec3f(0.20, 0.88, 0.55) * tileGrid(uvC, u.$.matSize);
    } else {
      col = std.mix(d.vec3f(0.98, 0.25, 0.32), d.vec3f(0.22, 0.94, 0.52), u.$.verifiedOk);
    }
  }

  // Operator 'x' between A and B at (-0.54, cy)
  const qx = p - d.vec2f(-0.54, cy);
  if (std.abs(qx.x) < 0.075 && std.abs(qx.y) < 0.075) {
    if (std.min(std.abs(qx.x - qx.y), std.abs(qx.x + qx.y)) < 0.018) {
      col = d.vec3f(0.92, 0.96, 1.0);
    }
  }

  // Operator '=' between B and C at (+0.54, cy)
  const qe = p - d.vec2f(0.54, cy);
  if (std.abs(qe.x) < 0.075 && std.abs(std.abs(qe.y) - 0.032) < 0.014) {
    col = d.vec3f(0.28, 0.96, 0.62);
  }

  return d.vec4f(col, 1.0);
});
