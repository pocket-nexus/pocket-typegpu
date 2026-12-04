// Official TypeGPU Example: simulation/slime-mold-3d
// Live Cell 6xSPU 3D Physarum Slime Mold -> RSX 32x32x32 Hardware 3D Texture Raymarching!
// Pass 1 (6xSPU): 1536 3D agents sense the 32x32x32 pheromone volume, steer, and deposit via LL/SC atomicAdd
// Pass 2 (6xSPU): 3D 6-neighbor diffusion + evaporation + atomicExchange deposit drain
// Upload: Zero-JS-bounce C Morton-3D uploadComputeBufferToTexture3D straight into RSX GCM_TEXTURE_DIMS_3D!
// Render: RSX NV40 FP2.0 3D volumetric raymarching (TEX ..., 3D) inside an orbiting glass cube.
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const Agent3D = d.struct({
  pos: d.vec3f,
  pad0: d.f32,
  dir: d.vec3f,
  pad1: d.f32,
});

const Slime3DParams = d.struct({
  volSize: d.u32,
  agentCount: d.u32,
  seed: d.u32,
  pad0: d.u32,
  dt: d.f32,
  moveSpeed: d.f32,
  sensorAngle: d.f32,
  sensorDist: d.f32,
  turnSpeed: d.f32,
  evapRate: d.f32,
  depositGain: d.f32,
  diffuseMix: d.f32,
});

const RenderUniforms = d.struct({
  camPos: d.vec3f,
  aspect: d.f32,
  camRight: d.vec3f,
  densityGain: d.f32,
  camUp: d.vec3f,
  palette: d.f32,
  camFwd: d.vec3f,
  time: d.f32,
});

const params = tgpu.uniform(Slime3DParams, 'compute');

const agentsIn = tgpu.storage(d.arrayOf(Agent3D), 'read');
const agentsOut = tgpu.storage(d.arrayOf(Agent3D), 'read_write');
const volIn = tgpu.storage(d.arrayOf(d.f32), 'read');
const volOut = tgpu.storage(d.arrayOf(d.f32), 'read_write');
const depositAtomic = tgpu.storage(d.arrayOf(d.atomic(d.u32)), 'read_write');

const u = tgpu.uniform(RenderUniforms, 'fragment');
const volTex = tgpu.texture3d();
const volSamp = tgpu.sampler();

function getPerp3D(dir: d.v3f): d.v3f {
  'use gpu';
  let axis = d.vec3f(1.0, 0.0, 0.0);
  const ax = std.abs(dir.x);
  const ay = std.abs(dir.y);
  const az = std.abs(dir.z);
  if (ay <= ax && ay <= az) {
    axis = d.vec3f(0.0, 1.0, 0.0);
  } else if (az <= ax && az <= ay) {
    axis = d.vec3f(0.0, 0.0, 1.0);
  }
  return std.normalize(std.cross(dir, axis));
}

// Pass 1: 6xSPU 3D Physarum Agent Sensing, Steering, Motion & Atomic 3D Voxel Deposit
export const slime3dAgents = tgpu.computeFn({
  workgroupSize: [64, 1, 1],
})((gid) => {
  'use gpu';
  const i = gid.x;
  if (i >= params.$.agentCount) {
    return;
  }

  const n = params.$.volSize;
  const fn = d.f32(n);
  const fm = fn - 1.0;
  const ag = agentsIn[i];

  let dir = std.normalize(ag.dir);
  const perp1 = getPerp3D(dir);
  const perp2 = std.cross(dir, perp1);
  const sAng = std.sin(params.$.sensorAngle);
  const sDist = params.$.sensorDist;

  // 6-sample 3D cone sensor ring around heading
  let wDir = d.vec3f(0.0, 0.0, 0.0);
  let wSum: d.f32 = 0.0;
  for (let k: d.u32 = d.u32(0); k < d.u32(6); k++) {
    const theta = d.f32(k) * 1.0471975;
    const cone = perp1 * std.cos(theta) + perp2 * std.sin(theta);
    const sDir = std.normalize(dir + cone * sAng);
    const sPos = ag.pos + sDir * sDist;
    const sx = d.u32(std.clamp(std.floor(sPos.x), 0.0, fm));
    const sy = d.u32(std.clamp(std.floor(sPos.y), 0.0, fm));
    const sz = d.u32(std.clamp(std.floor(sPos.z), 0.0, fm));
    const w = volIn[(sz * n + sy) * n + sx];
    wDir = wDir + sDir * w;
    wSum = wSum + w;
  }

  // Deterministic per-agent hash for organic 3D wander
  let h = i * d.u32(747796405) + params.$.seed * d.u32(2891336453);
  h = ((h >> d.u32(13)) ^ h) * d.u32(277803737);
  const rx = d.f32((h >> d.u32(4)) & d.u32(1023)) * (2.0 / 1023.0) - 1.0;
  const ry = d.f32((h >> d.u32(14)) & d.u32(1023)) * (2.0 / 1023.0) - 1.0;
  const rz = d.f32((h >> d.u32(22)) & d.u32(1023)) * (2.0 / 1023.0) - 1.0;
  const randDir = std.normalize(dir + d.vec3f(rx, ry, rz) * 0.45);

  let targetDir = randDir;
  if (wSum > 0.015) {
    targetDir = std.normalize(wDir);
  }
  dir = std.normalize(dir + targetDir * (params.$.turnSpeed * params.$.dt));

  let pos = ag.pos + dir * (params.$.moveSpeed * params.$.dt);
  const center = d.vec3f(fn * 0.5, fn * 0.5, fn * 0.5);
  const toC = pos - center;
  const distC = std.length(toC);
  const maxR = fn * 0.44;
  if (distC > maxR) {
    pos = center + toC * (maxR / distC);
    dir = std.normalize(std.normalize(center - pos) * 0.72 + randDir * 0.28);
  }

  agentsOut[i] = Agent3D({ pos, pad0: 0.0, dir, pad1: 0.0 });

  // Deposit pheromone into 3D volume atomically via Cell SPU LL/SC atomicAdd
  const vx = d.u32(std.clamp(std.floor(pos.x), 0.0, fn - 1.0));
  const vy = d.u32(std.clamp(std.floor(pos.y), 0.0, fn - 1.0));
  const vz = d.u32(std.clamp(std.floor(pos.z), 0.0, fn - 1.0));
  std.atomicAdd(depositAtomic[(vz * n + vy) * n + vx], d.u32(1));
});

// Pass 2: 6xSPU 3D 6-Neighbor Volume Diffusion + Evaporation + Atomic Deposit Drain
export const slime3dDiffuse = tgpu.computeFn({
  workgroupSize: [8, 8, 4],
})((gid) => {
  'use gpu';
  const n = params.$.volSize;
  const x = gid.x;
  const y = gid.y;
  const z = gid.z;
  if (x >= n || y >= n || z >= n) {
    return;
  }

  const idx = (z * n + y) * n + x;
  const xm = x > d.u32(0) ? x - d.u32(1) : d.u32(0);
  const xp = x + d.u32(1) < n ? x + d.u32(1) : n - d.u32(1);
  const ym = y > d.u32(0) ? y - d.u32(1) : d.u32(0);
  const yp = y + d.u32(1) < n ? y + d.u32(1) : n - d.u32(1);
  const zm = z > d.u32(0) ? z - d.u32(1) : d.u32(0);
  const zp = z + d.u32(1) < n ? z + d.u32(1) : n - d.u32(1);

  const cur = volIn[idx];
  const nSum =
    volIn[(z * n + y) * n + xm] +
    volIn[(z * n + y) * n + xp] +
    volIn[(z * n + ym) * n + x] +
    volIn[(z * n + yp) * n + x] +
    volIn[(zm * n + y) * n + x] +
    volIn[(zp * n + y) * n + x];
  const diffused = std.mix(cur, nSum * 0.1666667, params.$.diffuseMix);

  const dep = std.atomicExchange(depositAtomic[idx], d.u32(0));
  const nextVal = std.clamp(diffused * params.$.evapRate + d.f32(dep) * params.$.depositGain, 0.0, 1.0);
  volOut[idx] = nextVal;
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

// RSX NV40 FP2.0 3D Volume Raymarcher sampling real hardware GCM_TEXTURE_DIMS_3D!
export const mainFragment = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})((input) => {
  'use gpu';
  const uv = input.uv;
  const ndc = uv * 2.0 - d.vec2f(1.0, 1.0);
  const rd = std.normalize(
    u.$.camFwd * 1.65 +
      u.$.camRight * (ndc.x * u.$.aspect) +
      u.$.camUp * ndc.y,
  );

  // Deep cosmic vignette backdrop
  const vig = std.clamp(1.0 - std.dot(ndc, ndc) * 0.30, 0.0, 1.0);
  const bg = std.mix(d.vec3f(0.015, 0.024, 0.055), d.vec3f(0.045, 0.075, 0.14), uv.y) * (0.65 + 0.45 * vig);

  // Ray-AABB intersection against unit cube [-0.5, 0.5]^3
  const sgn = std.step(d.vec3f(0.0), rd) * 2.0 - d.vec3f(1.0);
  const invRd = d.vec3f(
    1.0 / (rd.x + sgn.x * 0.0001),
    1.0 / (rd.y + sgn.y * 0.0001),
    1.0 / (rd.z + sgn.z * 0.0001),
  );
  const t0 = (d.vec3f(-0.5) - u.$.camPos) * invRd;
  const t1 = (d.vec3f(0.5) - u.$.camPos) * invRd;
  const tMinV = std.min(t0, t1);
  const tMaxV = std.max(t0, t1);
  const tEnter = std.max(std.max(tMinV.x, tMinV.y), std.max(tMinV.z, 0.001));
  const tExit = std.min(std.min(tMaxV.x, tMaxV.y), tMaxV.z);

  let accum = d.vec3f(0.0, 0.0, 0.0);
  let trans = 1.0;

  if (tExit > tEnter) {
    // Subtle wireframe edge highlight on entry/exit faces of the 3D volume cube
    const hitIn = std.abs(u.$.camPos + rd * tEnter);
    const e1 = std.smoothstep(0.465, 0.498, std.min(std.max(hitIn.x, hitIn.y), std.min(std.max(hitIn.y, hitIn.z), std.max(hitIn.z, hitIn.x))));
    const frameCol = std.mix(d.vec3f(0.18, 0.82, 0.95), d.vec3f(0.95, 0.35, 0.85), u.$.palette);
    accum = accum + frameCol * (e1 * 0.24);

    // 32-step front-to-back volumetric raymarch sampling hardware 3D texture
    const steps = 32.0;
    const stepLen = (tExit - tEnter) / steps;
    let t = tEnter + stepLen * 0.5;
    for (let sIdx = 0; sIdx < 32; sIdx = sIdx + 1) {
      const p = u.$.camPos + rd * t;
      const uvw = p + d.vec3f(0.5, 0.5, 0.5);
      const sample = std.textureSample(volTex, volSamp, uvw);
      const dens = sample.a * u.$.densityGain;
      if (dens > 0.02) {
        const a = 1.0 - std.exp(-dens * stepLen * 6.5);
        accum = accum + sample.rgb * (a * trans * 1.45);
        trans = trans * (1.0 - a);
        if (trans < 0.04) {
          break;
        }
      }
      t = t + stepLen;
    }
  }

  let col = accum + bg * trans;
  // Filmic soft tonemap
  col = (col / (col + d.vec3f(0.82))) * 1.28;
  return d.vec4f(std.clamp(col, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
});
