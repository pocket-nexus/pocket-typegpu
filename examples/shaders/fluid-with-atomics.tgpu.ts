// Official TypeGPU Example: simulation/fluid-with-atomics
// Live Cell 6xSPU Hardware LL/SC Atomic (mfc_getllar/mfc_putllc) FLIP/PIC Particle-Grid Fluid!
// 1536 particles concurrently splat mass & momentum onto a 64x64 atomic grid via atomicAdd/atomicMax,
// resolve & clear atomically via atomicExchange, and advect across all 6 Cell SPUs in real time.
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const FluidParticle = d.struct({
  pos: d.vec2f,
  vel: d.vec2f,
});

const AtomicFluidParams = d.struct({
  gridSize: d.u32,
  particleCount: d.u32,
  splashBurst: d.u32,
  palette: d.u32,
  dt: d.f32,
  time: d.f32,
  gravX: d.f32,
  gravY: d.f32,
  stirX: d.f32,
  stirY: d.f32,
  stirActive: d.f32,
  pad0: d.f32,
});

const RenderUniforms = d.struct({
  aspect: d.f32,
  palette: d.f32,
  time: d.f32,
  stirX: d.f32,
  stirY: d.f32,
  pad0: d.f32,
  pad1: d.f32,
  pad2: d.f32,
});

const params = tgpu.uniform(AtomicFluidParams, 'compute');

// Storage buffers (auto-filtered per compute entry!)
const particlesIn = tgpu.storage(d.arrayOf(FluidParticle), 'read');
const particlesOut = tgpu.storage(d.arrayOf(FluidParticle), 'read_write');
const atomicGrid = tgpu.storage(d.arrayOf(d.atomic(d.u32)), 'read_write');
const gridIn = tgpu.storage(d.arrayOf(d.vec4f), 'read');
const gridOut = tgpu.storage(d.arrayOf(d.vec4f), 'read_write');

const u = tgpu.uniform(RenderUniforms, 'fragment');
const fluidTex = tgpu.texture2d();
const fluidSamp = tgpu.sampler();

// Pass 1: Concurrent 6xSPU LL/SC atomic particle-to-grid (P2G) splat!
// atomicGrid layout (size = 64*64*3 + 4 = 12292 u32s):
//   [cell*3 + 0] = atomic mass count
//   [cell*3 + 1] = atomic biased X momentum (vx * 256 + 4096)
//   [cell*3 + 2] = atomic biased Y momentum (vy * 256 + 4096)
//   [12288]      = global atomic splat counter (verified live on HUD via buffer.read)
//   [12289]      = atomic max speed peak (mfc_getllar/mfc_putllc atomicMax)
export const fluidAtomSplat = tgpu.computeFn({
  workgroupSize: [64, 1, 1],
})((gid) => {
  'use gpu';
  const i = gid.x;
  if (i >= params.$.particleCount) {
    return;
  }

  const n = params.$.gridSize;
  const fn = d.f32(n);
  const p = particlesIn[i];

  const gx = d.u32(std.clamp(std.floor(p.pos.x * fn), 0.0, fn - 1.0));
  const gy = d.u32(std.clamp(std.floor(p.pos.y * fn), 0.0, fn - 1.0));
  const base = (gy * n + gx) * d.u32(3);

  const qx = d.u32(std.clamp(p.vel.x * 256.0 + 4096.0, 0.0, 8191.0));
  const qy = d.u32(std.clamp(p.vel.y * 256.0 + 4096.0, 0.0, 8191.0));

  std.atomicAdd(atomicGrid[base], d.u32(1));
  std.atomicAdd(atomicGrid[base + d.u32(1)], qx);
  std.atomicAdd(atomicGrid[base + d.u32(2)], qy);

  const spd = d.u32(std.clamp(std.length(p.vel) * 1000.0, 0.0, 65000.0));
  std.atomicAdd(atomicGrid[d.u32(12288)], d.u32(1));
  std.atomicMax(atomicGrid[d.u32(12289)], spd);
});

// Pass 2: Atomic Grid Resolve & Clear (atomicExchange reads + clears in 1 pass) + smooth diffusion
export const fluidAtomResolve = tgpu.computeFn({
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
  const base = idx * d.u32(3);

  const cnt = std.atomicExchange(atomicGrid[base], d.u32(0));
  const sumVx = std.atomicExchange(atomicGrid[base + d.u32(1)], d.u32(0));
  const sumVy = std.atomicExchange(atomicGrid[base + d.u32(2)], d.u32(0));

  const xm = x > d.u32(0) ? x - d.u32(1) : d.u32(0);
  const xp = x + d.u32(1) < n ? x + d.u32(1) : n - d.u32(1);
  const ym = y > d.u32(0) ? y - d.u32(1) : d.u32(0);
  const yp = y + d.u32(1) < n ? y + d.u32(1) : n - d.u32(1);

  const prev = gridIn[idx];
  const avg = (gridIn[y * n + xm] + gridIn[y * n + xp] + gridIn[ym * n + x] + gridIn[yp * n + x]) * 0.25;
  const smooth = std.mix(prev, avg, 0.38);

  // Unpack velocity from [0,1] storage back to [-1,1] before damping & blending!
  let vx = (smooth.x - 0.5) * 2.0 * 0.95;
  let vy = (smooth.y - 0.5) * 2.0 * 0.95;
  let dens = smooth.z * 0.935;
  let energy = smooth.w * 0.94;

  if (cnt > d.u32(0)) {
    const fcnt = d.f32(cnt);
    const pvx = (d.f32(sumVx) / fcnt - 4096.0) / 256.0;
    const pvy = (d.f32(sumVy) / fcnt - 4096.0) / 256.0;
    vx = std.mix(vx, pvx, 0.72);
    vy = std.mix(vy, pvy, 0.72);
    dens = std.min(1.0, dens * 0.62 + fcnt * 0.42);
    energy = std.min(1.0, energy * 0.65 + std.clamp(std.length(d.vec2f(pvx, pvy)) * 0.95, 0.0, 1.0) * 0.65);
  }

  // Pack RGBA for direct vec4f->texture upload: R=velX*0.5+0.5, G=velY*0.5+0.5, B=density, A=energy
  gridOut[idx] = d.vec4f(
    std.clamp(vx * 0.5 + 0.5, 0.0, 1.0),
    std.clamp(vy * 0.5 + 0.5, 0.0, 1.0),
    std.clamp(dens, 0.0, 1.0),
    std.clamp(energy, 0.0, 1.0),
  );
});

// Pass 3: Grid-to-Particle (G2P) Advection + Pressure Gradient + Swirl/Gravity/Splash
export const fluidAtomAdvect = tgpu.computeFn({
  workgroupSize: [64, 1, 1],
})((gid) => {
  'use gpu';
  const i = gid.x;
  if (i >= params.$.particleCount) {
    return;
  }

  const n = params.$.gridSize;
  const fn = d.f32(n);
  const p = particlesIn[i];

  const gx = d.u32(std.clamp(std.floor(p.pos.x * fn), 0.0, fn - 1.0));
  const gy = d.u32(std.clamp(std.floor(p.pos.y * fn), 0.0, fn - 1.0));
  const xm = gx > d.u32(0) ? gx - d.u32(1) : d.u32(0);
  const xp = gx + d.u32(1) < n ? gx + d.u32(1) : n - d.u32(1);
  const ym = gy > d.u32(0) ? gy - d.u32(1) : d.u32(0);
  const yp = gy + d.u32(1) < n ? gy + d.u32(1) : n - d.u32(1);

  const cell = gridIn[gy * n + gx];
  const gVel = d.vec2f((cell.x - 0.5) * 2.0, (cell.y - 0.5) * 2.0);

  // Incompressible-style pressure gradient pushes particles away from overcrowded cells
  const dL = gridIn[gy * n + xm].z;
  const dR = gridIn[gy * n + xp].z;
  const dB = gridIn[ym * n + gx].z;
  const dT = gridIn[yp * n + gx].z;
  const pressForce = d.vec2f(dL - dR, dB - dT) * 2.4;

  // FLIP/PIC velocity blend
  let vel = std.mix(p.vel, gVel, 0.24) + pressForce * params.$.dt;

  // Gravity tilt + triple orbiting vortex jets to keep fluid swirling across the whole tank
  vel = vel + d.vec2f(params.$.gravX, params.$.gravY) * params.$.dt;

  const t = params.$.time;
  const j1 = d.vec2f(0.28 + 0.14 * std.cos(t * 0.9), 0.42 + 0.16 * std.sin(t * 1.1));
  const j2 = d.vec2f(0.72 - 0.14 * std.cos(t * 0.9), 0.56 - 0.16 * std.sin(t * 1.1));
  const j3 = d.vec2f(0.50 + 0.18 * std.sin(t * 0.75), 0.28 + 0.10 * std.cos(t * 1.3));
  const r1 = p.pos - j1;
  const r2 = p.pos - j2;
  const r3 = p.pos - j3;
  const w1 = std.exp(-std.dot(r1, r1) * 18.0);
  const w2 = std.exp(-std.dot(r2, r2) * 18.0);
  const w3 = std.exp(-std.dot(r3, r3) * 22.0);
  vel = vel + d.vec2f(-r1.y, r1.x) * (w1 * 7.5 * params.$.dt);
  vel = vel + d.vec2f(r2.y, -r2.x) * (w2 * 7.5 * params.$.dt);
  vel = vel + d.vec2f(std.cos(t * 1.2) * 1.4, 2.2) * (w3 * 2.5 * params.$.dt);

  // Interactive L-Stick stir vortex
  if (params.$.stirActive > 0.5) {
    const rs = p.pos - d.vec2f(params.$.stirX, params.$.stirY);
    const ws = std.exp(-std.dot(rs, rs) * 32.0);
    vel = vel + d.vec2f(-rs.y * 4.5 + params.$.gravX * 1.8, rs.x * 4.5 + params.$.gravY * 1.8) * (ws * 3.5 * params.$.dt);
  }

  // [X] Splash burst impulse from center
  if (params.$.splashBurst > d.u32(0)) {
    const rc = p.pos - d.vec2f(0.5, 0.42);
    const dist = std.max(std.length(rc), 0.03);
    const dir = rc / dist;
    const wave = std.exp(-dist * dist * 16.0);
    vel = vel + (dir * 1.15 + d.vec2f(0.0, 0.72)) * wave;
  }

  // Soft velocity damping + clamp
  vel = vel * 0.992;
  const spd = std.length(vel);
  if (spd > 1.85) {
    vel = vel * (1.85 / spd);
  }

  let pos = p.pos + vel * params.$.dt;

  // Container wall collisions with elastic restitution
  if (pos.x < 0.025) {
    pos.x = 0.025;
    vel.x = std.abs(vel.x) * 0.72;
  } else if (pos.x > 0.975) {
    pos.x = 0.975;
    vel.x = -std.abs(vel.x) * 0.72;
  }
  if (pos.y < 0.025) {
    pos.y = 0.025;
    vel.y = std.abs(vel.y) * 0.68;
  } else if (pos.y > 0.975) {
    pos.y = 0.975;
    vel.y = -std.abs(vel.y) * 0.68;
  }

  particlesOut[i] = FluidParticle({ pos, vel });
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

export const mainFragment = tgpu.fragmentFn({
  in: { inUv: d.vec2f },
  out: d.vec4f,
})((input) => {
  'use gpu';
  const uv = input.inUv;
  const s = std.textureSample(fluidTex, fluidSamp, uv);
  const sR = std.textureSample(fluidTex, fluidSamp, uv + d.vec2f(0.015, 0.0));
  const sU = std.textureSample(fluidTex, fluidSamp, uv + d.vec2f(0.0, 0.015));

  const vx = (s.x - 0.5) * 2.0;
  const vy = (s.y - 0.5) * 2.0;
  const dens = s.z;
  const energy = s.w;

  // Fluid surface normal from density gradient for crisp glossy specular highlights
  const gradX = (sR.z - dens) * 5.0;
  const gradY = (sU.z - dens) * 5.0;
  const n = std.normalize(d.vec3f(-gradX, -gradY, 0.45));
  const lightDir = std.normalize(d.vec3f(0.45, 0.68, 0.58));
  const spec = std.pow(std.max(std.dot(n, lightDir), 0.0), 22.0) * std.smoothstep(0.08, 0.45, dens);

  // Palette color mapping
  let deepCol = d.vec3f(0.02, 0.06, 0.14);
  let midCol = d.vec3f(0.04, 0.58, 0.92);
  let crestCol = d.vec3f(0.32, 0.98, 0.92);
  if (u.$.palette > 1.5) {
    // Emerald Aurora
    deepCol = d.vec3f(0.02, 0.09, 0.08);
    midCol = d.vec3f(0.06, 0.78, 0.54);
    crestCol = d.vec3f(0.82, 1.0, 0.35);
  } else if (u.$.palette > 0.5) {
    // Magma Plasma
    deepCol = d.vec3f(0.11, 0.03, 0.08);
    midCol = d.vec3f(0.95, 0.24, 0.38);
    crestCol = d.vec3f(1.0, 0.88, 0.28);
  }

  const flowShift = std.clamp(0.5 + 0.5 * std.sin(vx * 2.8 - vy * 2.4 + u.$.time * 0.9), 0.0, 1.0);
  const fluidHue = std.mix(midCol, crestCol, std.clamp(energy * 0.72 + flowShift * 0.38, 0.0, 1.0));

  // Subtle background grid
  const gx = std.abs(std.fract(uv.x * 16.0) - 0.5);
  const gy = std.abs(std.fract(uv.y * 9.0) - 0.5);
  const grid = std.max(1.0 - std.smoothstep(0.47, 0.5, gx), 1.0 - std.smoothstep(0.47, 0.5, gy)) * 0.07;
  const bg = deepCol + d.vec3f(0.10, 0.22, 0.34) * grid;

  const mask = std.smoothstep(0.03, 0.52, dens);
  const foam = std.smoothstep(0.55, 0.96, dens + energy * 0.25);
  let col = std.mix(bg, fluidHue * (0.45 + 0.85 * dens), mask);
  col = col + crestCol * (foam * 0.38) + d.vec3f(0.95, 0.98, 1.0) * (spec * 0.85);

  // Subtle cursor glow ring at stir position
  const dStir = std.length(d.vec2f((uv.x - u.$.stirX) * u.$.aspect, uv.y - u.$.stirY));
  const ring = std.exp(-std.abs(dStir - 0.055) * 55.0) * 0.35;
  col = col + d.vec3f(0.4, 0.9, 1.0) * ring;

  return d.vec4f(std.clamp(col, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
});
