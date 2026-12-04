// Official TypeGPU Example: simulation/confetti
// Cell 6xSPU 3D Tumbling Confetti Ribbon Physics (512 Particles) + RSX 3D Specular Ribbon Rendering.
// Auto-dispatched multi-buffer SPU kernel (particles [read_write] + vertsOut [read_write]) with zero manual C glue.
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const ConfettiParticle = d.struct({
  pos: d.vec3f,
  phase: d.f32,
  vel: d.vec3f,
  spinSpeed: d.f32,
  rot: d.vec3f,
  size: d.f32,
  color: d.vec3f,
  seed: d.f32,
});

const ConfettiVert = d.struct({
  posU: d.vec4f,
  colV: d.vec4f,
});

const ConfettiParams = d.struct({
  count: d.u32,
  burstTrigger: d.u32,
  theme: d.u32,
  frameSeed: d.u32,
  dt: d.f32,
  time: d.f32,
  windX: d.f32,
  gravity: d.f32,
});

const RenderUniforms = d.struct({
  mvp: d.mat4x4f,
});

const params = tgpu.uniform(ConfettiParams, 'compute');
const particles = tgpu.storage(d.arrayOf(ConfettiParticle), 'read_write');
const vertsOut = tgpu.storage(d.arrayOf(ConfettiVert), 'read_write');

const u = tgpu.uniform(RenderUniforms, 'vertex');

function hashRand(n: d.u32): number {
  'use gpu';
  let x: d.u32 = (n ^ d.u32(61)) ^ (n >> d.u32(16));
  x = x + (x << d.u32(3));
  x = x ^ (x >> d.u32(4));
  x = x * d.u32(668265261);
  x = x ^ (x >> d.u32(15));
  return d.f32(x & d.u32(65535)) * 0.000015259;
}

function themeColor(theme: d.u32, r: number): d.v3f {
  'use gpu';
  if (theme === d.u32(1)) {
    // Gold & Champagne Celebration
    if (r < 0.34) return d.vec3f(1.0, 0.84, 0.24);
    if (r < 0.68) return d.vec3f(0.98, 0.68, 0.16);
    return d.vec3f(1.0, 0.96, 0.76);
  }
  if (theme === d.u32(2)) {
    // Cyber Neon
    if (r < 0.25) return d.vec3f(0.06, 0.95, 0.98);
    if (r < 0.50) return d.vec3f(1.0, 0.08, 0.65);
    if (r < 0.75) return d.vec3f(0.58, 0.24, 1.0);
    return d.vec3f(0.28, 1.0, 0.45);
  }
  // Classic Official TypeGPU Party Palette
  if (r < 0.20) return d.vec3f(1.0, 0.745, 0.043);
  if (r < 0.40) return d.vec3f(0.984, 0.337, 0.027);
  if (r < 0.60) return d.vec3f(1.0, 0.0, 0.431);
  if (r < 0.80) return d.vec3f(0.514, 0.220, 0.925);
  return d.vec3f(0.227, 0.525, 1.0);
}

// 512 3D Tumbling Confetti Ribbons simulated & expanded to 3D quads on Cell 6xSPU
export const confettiStepCompute = tgpu.computeFn({
  workgroupSize: [64],
})((gid) => {
  'use gpu';
  const idx = gid.x;
  if (idx >= params.$.count) {
    return;
  }

  let p = particles[idx];
  const dt = params.$.dt;

  // Respawn on manual burst or when ribbon drifts below camera floor
  if (params.$.burstTrigger !== d.u32(0) || p.pos.y < -2.65) {
    const hBase = idx * d.u32(1973) + params.$.frameSeed * d.u32(9277) + d.u32(26699);
    const r0 = hashRand(hBase);
    const r1 = hashRand(hBase + d.u32(17));
    const r2 = hashRand(hBase + d.u32(53));
    const r3 = hashRand(hBase + d.u32(131));
    const r4 = hashRand(hBase + d.u32(257));

    if (params.$.burstTrigger !== d.u32(0)) {
      // Twin festive bottom cannons bursting upward into 3D space
      const cannonX = (idx & d.u32(1)) === d.u32(0) ? -1.45 : 1.45;
      const aimX = cannonX < 0.0 ? 0.95 : -0.95;
      p.pos = d.vec3f(cannonX + (r0 - 0.5) * 0.45, -1.85 + r1 * 0.3, (r2 - 0.5) * 0.8);
      p.vel = d.vec3f(aimX + (r0 - 0.5) * 2.4, 2.8 + r1 * 2.8, (r2 - 0.5) * 1.9);
    } else {
      // Gentle continuous overhead confetti rain
      p.pos = d.vec3f((r0 - 0.5) * 6.4, 2.55 + r1 * 1.4, (r2 - 0.5) * 2.4);
      p.vel = d.vec3f((r0 - 0.5) * 0.65, -0.45 - r1 * 0.75, (r2 - 0.5) * 0.45);
    }
    p.rot = d.vec3f(r0 * 6.283, r1 * 6.283, r2 * 6.283);
    p.spinSpeed = 2.6 + r3 * 4.8;
    p.size = 0.075 + r4 * 0.055;
    p.phase = r3 * 6.28318;
    p.seed = r4;
  } else {
    // Aerodynamic flutter, wind sway, gravity, and air drag
    const flutter = params.$.time * 3.1 + p.phase;
    const swayX = std.sin(flutter) * 1.45 + params.$.windX;
    const swayZ = std.cos(flutter * 0.85) * 1.15;

    p.vel.x += swayX * dt;
    p.vel.y -= params.$.gravity * dt;
    p.vel.z += swayZ * dt;

    const drag = std.max(0.84, 1.0 - 1.35 * dt);
    p.vel = p.vel * drag;
    p.pos += p.vel * dt;

    // Wrap horizontally so strong wind keeps the screen lush with confetti
    if (p.pos.x > 3.9) p.pos.x -= 7.8;
    if (p.pos.x < -3.9) p.pos.x += 7.8;

    p.rot += d.vec3f(p.spinSpeed * 1.15, p.spinSpeed * 0.82, p.spinSpeed * 0.64) * dt;
  }

  p.color = themeColor(params.$.theme, p.seed);
  particles[idx] = p;

  // Build 3D oriented ribbon basis (width x height = 1.9 : 1.0)
  const cx = std.cos(p.rot.x);
  const sx = std.sin(p.rot.x);
  const cy = std.cos(p.rot.y);
  const sy = std.sin(p.rot.y);
  const cz = std.cos(p.rot.z);
  const sz = std.sin(p.rot.z);

  const rx = cy * cz;
  const ry = cy * sz;
  const rz = -sy;

  const ux = sx * sy * cz - cx * sz;
  const uy = sx * sy * sz + cx * cz;
  const uz = sx * cy;

  const right = d.vec3f(rx, ry, rz) * (p.size * 1.25);
  const up = d.vec3f(ux, uy, uz) * (p.size * 0.62);
  const norm = std.normalize(std.cross(right, up));

  // Two-sided metallic foil lighting + crisp specular shimmer
  const lightDir = std.normalize(d.vec3f(0.38, 0.78, 0.52));
  const ndl = std.abs(std.dot(norm, lightDir));
  const spec = std.pow(ndl, 10.0) * 0.65;
  const lit = p.color * (0.42 + 0.68 * ndl) + d.vec3f(1.0, 0.98, 0.94) * spec;

  const v0 = p.pos - right - up;
  const v1 = p.pos + right - up;
  const v2 = p.pos + right + up;
  const v3 = p.pos - right + up;

  const baseV = idx * d.u32(4);
  vertsOut[baseV + d.u32(0)] = ConfettiVert({ posU: d.vec4f(v0, -1.0), colV: d.vec4f(lit, -1.0) });
  vertsOut[baseV + d.u32(1)] = ConfettiVert({ posU: d.vec4f(v1, 1.0), colV: d.vec4f(lit, -1.0) });
  vertsOut[baseV + d.u32(2)] = ConfettiVert({ posU: d.vec4f(v2, 1.0), colV: d.vec4f(lit, 1.0) });
  vertsOut[baseV + d.u32(3)] = ConfettiVert({ posU: d.vec4f(v3, -1.0), colV: d.vec4f(lit, 1.0) });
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
  // Subtle foil bevel sheen across the confetti ribbon face
  const edge = std.max(std.abs(uv.x), std.abs(uv.y));
  const rim = std.smoothstep(0.75, 1.0, edge) * 0.16;
  const sheen = (1.0 - edge) * 0.08;
  return d.vec4f(std.clamp(color + d.vec3f(rim + sheen), d.vec3f(0.0), d.vec3f(1.0)), 1.0);
});
