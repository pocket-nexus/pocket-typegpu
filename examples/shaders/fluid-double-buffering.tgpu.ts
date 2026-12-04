// Official TypeGPU Example: simulation/fluid-double-buffering
// Cell 6xSPU 2D Navier-Stokes Fluid Double-Buffering (64x64 ping-pong velocity, divergence,
// Jacobi pressure solver, velocity projection, and 64 KiB semi-Lagrangian dye advection)
// rendered at native 1080p with bilinear RSX texture filtering & vivid dye palettes!
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const FluidParams = d.struct({
  gridSize: d.u32,
  palette: d.u32,
  burst: d.u32,
  stirActive: d.u32,
  dt: d.f32,
  time: d.f32,
  stirX: d.f32,
  stirY: d.f32,
  stirVx: d.f32,
  stirVy: d.f32,
  dissipation: d.f32,
  pad0: d.f32,
});

const RenderUniforms = d.struct({
  aspect: d.f32,
  palette: d.f32,
  stirX: d.f32,
  stirY: d.f32,
});

const params = tgpu.uniform(FluidParams, 'compute');

// Double-buffered Navier-Stokes storage fields (auto-bound per compute entry!)
const velIn = tgpu.storage(d.arrayOf(d.vec2f), 'read');
const velOut = tgpu.storage(d.arrayOf(d.vec2f), 'read_write');
const divIn = tgpu.storage(d.arrayOf(d.f32), 'read');
const divOut = tgpu.storage(d.arrayOf(d.f32), 'read_write');
const presIn = tgpu.storage(d.arrayOf(d.f32), 'read');
const presOut = tgpu.storage(d.arrayOf(d.f32), 'read_write');
const dyeIn = tgpu.storage(d.arrayOf(d.vec4f), 'read');
const dyeOut = tgpu.storage(d.arrayOf(d.vec4f), 'read_write');

const u = tgpu.uniform(RenderUniforms, 'fragment');
const dyeTex = tgpu.texture2d();
const dyeSamp = tgpu.sampler();

function clampCoord(v: d.i32, n: d.i32): d.u32 {
  'use gpu';
  return d.u32(std.clamp(v, d.i32(0), n - d.i32(1)));
}

function jetColor(pal: d.u32, idx: d.u32, t: number): d.v3f {
  'use gpu';
  const shift = 0.5 + 0.5 * std.sin(t * 0.7 + d.f32(idx) * 2.1);
  if (pal === d.u32(1)) {
    // Magma Plasma
    if (idx === d.u32(0)) return std.mix(d.vec3f(1.0, 0.22, 0.04), d.vec3f(1.0, 0.72, 0.10), shift);
    if (idx === d.u32(1)) return std.mix(d.vec3f(0.95, 0.08, 0.45), d.vec3f(1.0, 0.35, 0.15), shift);
    return d.vec3f(1.0, 0.92, 0.35);
  }
  if (pal === d.u32(2)) {
    // Ocean Bioluminescence
    if (idx === d.u32(0)) return std.mix(d.vec3f(0.02, 0.78, 0.98), d.vec3f(0.12, 0.98, 0.65), shift);
    if (idx === d.u32(1)) return std.mix(d.vec3f(0.14, 0.32, 1.0), d.vec3f(0.04, 0.88, 0.95), shift);
    return d.vec3f(0.55, 1.0, 0.88);
  }
  // Cosmic Nebula (default)
  if (idx === d.u32(0)) return std.mix(d.vec3f(0.08, 0.78, 1.0), d.vec3f(0.28, 0.95, 0.72), shift);
  if (idx === d.u32(1)) return std.mix(d.vec3f(1.0, 0.16, 0.62), d.vec3f(0.68, 0.22, 1.0), shift);
  return d.vec3f(1.0, 0.82, 0.25);
}

// Pass 1: Semi-Lagrangian velocity advection + swirling jets + L-Stick stir force
export const fluidAdvectVel = tgpu.computeFn({
  workgroupSize: [8, 8, 1],
})((gid) => {
  'use gpu';
  const n = params.$.gridSize;
  const x = gid.x;
  const y = gid.y;
  if (x >= n || y >= n) {
    return;
  }

  const idx = y * n + x;
  const fn = d.f32(n);
  const ni = d.i32(n);
  const v = velIn[idx];

  // Semi-Lagrangian backtrace with bilinear interpolation
  const sx = std.clamp(d.f32(x) - v.x * params.$.dt * fn, 0.5, fn - 1.5);
  const sy = std.clamp(d.f32(y) - v.y * params.$.dt * fn, 0.5, fn - 1.5);
  const x0 = d.i32(std.floor(sx));
  const y0 = d.i32(std.floor(sy));
  const fx = sx - d.f32(x0);
  const fy = sy - d.f32(y0);

  const cx0 = clampCoord(x0, ni);
  const cx1 = clampCoord(x0 + d.i32(1), ni);
  const cy0 = clampCoord(y0, ni);
  const cy1 = clampCoord(y0 + d.i32(1), ni);

  const v00 = velIn[cy0 * n + cx0];
  const v10 = velIn[cy0 * n + cx1];
  const v01 = velIn[cy1 * n + cx0];
  const v11 = velIn[cy1 * n + cx1];
  let adv = std.mix(std.mix(v00, v10, fx), std.mix(v01, v11, fx), fy) * 0.992;

  const uv = d.vec2f((d.f32(x) + 0.5) / fn, (d.f32(y) + 0.5) / fn);
  const t = params.$.time;

  // Three orbiting crisp vortex jets creating rich multi-colored eddies
  const j1Pos = d.vec2f(0.22 + 0.06 * std.sin(t * 1.1), 0.5 + 0.22 * std.cos(t * 0.85));
  const j2Pos = d.vec2f(0.78 - 0.06 * std.sin(t * 1.1), 0.5 - 0.22 * std.cos(t * 0.85));
  const j3Pos = d.vec2f(0.5 + 0.16 * std.cos(t * 1.25), 0.26 + 0.08 * std.sin(t * 1.4));
  const d1 = std.distance(uv, j1Pos);
  const d2 = std.distance(uv, j2Pos);
  const d3 = std.distance(uv, j3Pos);
  const w1 = std.exp(-d1 * d1 * 380.0);
  const w2 = std.exp(-d2 * d2 * 380.0);
  const w3 = std.exp(-d3 * d3 * 420.0);
  const dir1 = d.vec2f(0.95, std.sin(t * 1.35) * 0.72);
  const dir2 = d.vec2f(-0.95, -std.sin(t * 1.35) * 0.72);
  const dir3 = d.vec2f(-std.sin(t * 1.25) * 0.75, 0.88);
  adv += dir1 * (w1 * 0.58) + dir2 * (w2 * 0.58) + dir3 * (w3 * 0.52);

  // Interactive L-Stick fluid stirrer
  if (params.$.stirActive !== d.u32(0)) {
    const ds = std.distance(uv, d.vec2f(params.$.stirX, params.$.stirY));
    const ws = std.exp(-ds * ds * 140.0);
    adv += d.vec2f(params.$.stirVx, params.$.stirVy) * (ws * 1.45);
  }

  // Vortex burst trigger ([SQR])
  if (params.$.burst !== d.u32(0)) {
    const c = uv - d.vec2f(0.5, 0.5);
    const cr = std.length(c) + 0.02;
    const tang = d.vec2f(-c.y, c.x) / cr;
    adv += tang * (std.exp(-cr * cr * 8.0) * 1.35);
  }

  // No-slip domain walls
  if (x === d.u32(0) || x === n - d.u32(1) || y === d.u32(0) || y === n - d.u32(1)) {
    adv = d.vec2f(0.0, 0.0);
  }

  velOut[idx] = std.clamp(adv, d.vec2f(-2.5, -2.5), d.vec2f(2.5, 2.5));
});

// Pass 2: Divergence of intermediate velocity field
export const fluidDivergence = tgpu.computeFn({
  workgroupSize: [8, 8, 1],
})((gid) => {
  'use gpu';
  const n = params.$.gridSize;
  const x = gid.x;
  const y = gid.y;
  if (x >= n || y >= n) {
    return;
  }
  const xm = x > d.u32(0) ? x - d.u32(1) : d.u32(0);
  const xp = x + d.u32(1) < n ? x + d.u32(1) : n - d.u32(1);
  const ym = y > d.u32(0) ? y - d.u32(1) : d.u32(0);
  const yp = y + d.u32(1) < n ? y + d.u32(1) : n - d.u32(1);

  const vL = velIn[y * n + xm].x;
  const vR = velIn[y * n + xp].x;
  const vB = velIn[ym * n + x].y;
  const vT = velIn[yp * n + x].y;
  divOut[y * n + x] = 0.5 * ((vR - vL) + (vT - vB));
});

// Pass 3: Jacobi Poisson Pressure Solver (ping-pong double buffering)
export const fluidPressure = tgpu.computeFn({
  workgroupSize: [8, 8, 1],
})((gid) => {
  'use gpu';
  const n = params.$.gridSize;
  const x = gid.x;
  const y = gid.y;
  if (x >= n || y >= n) {
    return;
  }
  const xm = x > d.u32(0) ? x - d.u32(1) : d.u32(0);
  const xp = x + d.u32(1) < n ? x + d.u32(1) : n - d.u32(1);
  const ym = y > d.u32(0) ? y - d.u32(1) : d.u32(0);
  const yp = y + d.u32(1) < n ? y + d.u32(1) : n - d.u32(1);

  const pL = presIn[y * n + xm];
  const pR = presIn[y * n + xp];
  const pB = presIn[ym * n + x];
  const pT = presIn[yp * n + x];
  const div = divIn[y * n + x];
  presOut[y * n + x] = (pL + pR + pB + pT - div) * 0.25;
});

// Pass 4: Subtract pressure gradient to enforce incompressible divergence-free velocity
export const fluidProject = tgpu.computeFn({
  workgroupSize: [8, 8, 1],
})((gid) => {
  'use gpu';
  const n = params.$.gridSize;
  const x = gid.x;
  const y = gid.y;
  if (x >= n || y >= n) {
    return;
  }
  const idx = y * n + x;
  if (x === d.u32(0) || x === n - d.u32(1) || y === d.u32(0) || y === n - d.u32(1)) {
    velOut[idx] = d.vec2f(0.0, 0.0);
    return;
  }
  const pL = presIn[y * n + (x - d.u32(1))];
  const pR = presIn[y * n + (x + d.u32(1))];
  const pB = presIn[(y - d.u32(1)) * n + x];
  const pT = presIn[(y + d.u32(1)) * n + x];

  let v = velIn[idx];
  v.x -= 0.5 * (pR - pL);
  v.y -= 0.5 * (pT - pB);
  velOut[idx] = v;
});

// Pass 5: Semi-Lagrangian Dye Advection + Colored Fluid Emitters (64 KiB vec4f double buffer!)
export const fluidAdvectDye = tgpu.computeFn({
  workgroupSize: [8, 8, 1],
})((gid) => {
  'use gpu';
  const n = params.$.gridSize;
  const x = gid.x;
  const y = gid.y;
  if (x >= n || y >= n) {
    return;
  }
  const idx = y * n + x;
  const fn = d.f32(n);
  const ni = d.i32(n);
  const v = velIn[idx];

  const sx = std.clamp(d.f32(x) - v.x * params.$.dt * fn, 0.5, fn - 1.5);
  const sy = std.clamp(d.f32(y) - v.y * params.$.dt * fn, 0.5, fn - 1.5);
  const x0 = d.i32(std.floor(sx));
  const y0 = d.i32(std.floor(sy));
  const fx = sx - d.f32(x0);
  const fy = sy - d.f32(y0);

  const cx0 = clampCoord(x0, ni);
  const cx1 = clampCoord(x0 + d.i32(1), ni);
  const cy0 = clampCoord(y0, ni);
  const cy1 = clampCoord(y0 + d.i32(1), ni);

  const c00 = dyeIn[cy0 * n + cx0];
  const c10 = dyeIn[cy0 * n + cx1];
  const c01 = dyeIn[cy1 * n + cx0];
  const c11 = dyeIn[cy1 * n + cx1];
  let dye = std.mix(std.mix(c00, c10, fx), std.mix(c01, c11, fx), fy) * params.$.dissipation;

  const uv = d.vec2f((d.f32(x) + 0.5) / fn, (d.f32(y) + 0.5) / fn);
  const t = params.$.time;

  const j1Pos = d.vec2f(0.22 + 0.06 * std.sin(t * 1.1), 0.5 + 0.22 * std.cos(t * 0.85));
  const j2Pos = d.vec2f(0.78 - 0.06 * std.sin(t * 1.1), 0.5 - 0.22 * std.cos(t * 0.85));
  const j3Pos = d.vec2f(0.5 + 0.16 * std.cos(t * 1.25), 0.26 + 0.08 * std.sin(t * 1.4));
  const d1 = std.distance(uv, j1Pos);
  const d2 = std.distance(uv, j2Pos);
  const d3 = std.distance(uv, j3Pos);
  const w1 = std.exp(-d1 * d1 * 420.0) * 0.24;
  const w2 = std.exp(-d2 * d2 * 420.0) * 0.24;
  const w3 = std.exp(-d3 * d3 * 460.0) * 0.22;

  const col1 = jetColor(params.$.palette, d.u32(0), t);
  const col2 = jetColor(params.$.palette, d.u32(1), t);
  const col3 = jetColor(params.$.palette, d.u32(2), t);
  dye = d.vec4f(dye.xyz + col1 * w1 + col2 * w2 + col3 * w3, 1.0);

  if (params.$.stirActive !== d.u32(0)) {
    const ds = std.distance(uv, d.vec2f(params.$.stirX, params.$.stirY));
    const ws = std.exp(-ds * ds * 180.0) * 0.65;
    const colS = jetColor(params.$.palette, d.u32(2), t);
    dye = d.vec4f(dye.xyz + colS * ws, 1.0);
  }

  if (params.$.burst !== d.u32(0)) {
    const dc = std.distance(uv, d.vec2f(0.5, 0.5));
    const ring = std.exp(-std.abs(dc - 0.18) * 26.0) * 0.75;
    const colB = jetColor(params.$.palette, d.u32(2), t);
    dye = d.vec4f(dye.xyz + colB * ring, 1.0);
  }

  dyeOut[idx] = std.clamp(dye, d.vec4f(0.0, 0.0, 0.0, 1.0), d.vec4f(1.0, 1.0, 1.0, 1.0));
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
  const raw = std.textureSample(dyeTex, dyeSamp, inUv).xyz;
  // Subtle glossy fluid surface shading using NV40 hardware DDX/DDY derivatives!
  const luma = std.dot(raw, d.vec3f(0.299, 0.587, 0.114));
  const gx = std.dpdx(luma) * 32.0;
  const gy = std.dpdy(luma) * 32.0;
  const n = std.normalize(d.vec3f(-gx, -gy, 1.0));
  const spec = std.pow(std.max(std.dot(n, std.normalize(d.vec3f(0.35, 0.45, 0.82))), 0.0), 16.0) * 0.24;

  // Rich midnight fluid tank backdrop + vibrant HDR dye glow
  const baseBg = d.vec3f(0.015, 0.025, 0.055);
  let col = baseBg + raw * 1.18 + d.vec3f(spec * luma);

  // Subtle interactive stir reticle
  const diff = (inUv - d.vec2f(u.$.stirX, u.$.stirY)) * d.vec2f(u.$.aspect, 1.0);
  const ring = std.exp(-std.abs(std.length(diff) - 0.032) * 140.0) * 0.45;
  col += d.vec3f(0.9, 0.96, 1.0) * ring;

  return d.vec4f(std.clamp(col, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
});
