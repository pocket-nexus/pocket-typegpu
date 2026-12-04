struct FluidParticle {
  pos: vec2f,
  vel: vec2f,
};

struct AtomicFluidParams {
  gridSize: u32,
  particleCount: u32,
  splashBurst: u32,
  palette: u32,
  dt: f32,
  time: f32,
  gravX: f32,
  gravY: f32,
  stirX: f32,
  stirY: f32,
  stirActive: f32,
  pad0: f32,
};

struct RenderUniforms {
  aspect: f32,
  palette: f32,
  time: f32,
  stirX: f32,
  stirY: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

@group(0) @binding(0) var<uniform> params: AtomicFluidParams;

@group(0) @binding(1) var<storage, read> particlesIn: array<FluidParticle>;

@group(0) @binding(2) var<storage, read_write> particlesOut: array<FluidParticle>;

@group(0) @binding(4) var<storage, read> gridIn: array<vec4f>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if ((i >= params.particleCount)) {
    return;
  }
  let n = params.gridSize;
  let fn = f32(n);
  let p = particlesIn[i];
  let gx = u32(clamp(floor((p.pos.x * fn)), 0, (fn - 1)));
  let gy = u32(clamp(floor((p.pos.y * fn)), 0, (fn - 1)));
  let xm = select(0u, (gx - 1u), (gx > 0u));
  let xp = select((n - 1u), (gx + 1u), ((gx + 1u) < n));
  let ym = select(0u, (gy - 1u), (gy > 0u));
  let yp = select((n - 1u), (gy + 1u), ((gy + 1u) < n));
  let cell = gridIn[((gy * n) + gx)];
  let gVel = vec2f((((cell.x - 0.5)) * 2), (((cell.y - 0.5)) * 2));
  let dL = gridIn[((gy * n) + xm)].z;
  let dR = gridIn[((gy * n) + xp)].z;
  let dB = gridIn[((ym * n) + gx)].z;
  let dT = gridIn[((yp * n) + gx)].z;
  let pressForce = (vec2f((dL - dR), (dB - dT)) * 2.4);
  var vel = (mix(p.vel, gVel, 0.24) + (pressForce * params.dt));
  vel = (vel + (vec2f(params.gravX, params.gravY) * params.dt));
  let t = params.time;
  let j1 = vec2f((0.28 + (0.14 * cos((t * 0.9)))), (0.42 + (0.16 * sin((t * 1.1)))));
  let j2 = vec2f((0.72 - (0.14 * cos((t * 0.9)))), (0.56 - (0.16 * sin((t * 1.1)))));
  let j3 = vec2f((0.5 + (0.18 * sin((t * 0.75)))), (0.28 + (0.1 * cos((t * 1.3)))));
  let r1 = (p.pos - j1);
  let r2 = (p.pos - j2);
  let r3 = (p.pos - j3);
  let w1 = exp((-dot(r1, r1) * 18));
  let w2 = exp((-dot(r2, r2) * 18));
  let w3 = exp((-dot(r3, r3) * 22));
  vel = (vel + (vec2f(-r1.y, r1.x) * (((w1 * 7.5) * params.dt))));
  vel = (vel + (vec2f(r2.y, -r2.x) * (((w2 * 7.5) * params.dt))));
  vel = (vel + (vec2f((cos((t * 1.2)) * 1.4), 2.2) * (((w3 * 2.5) * params.dt))));
  if ((params.stirActive > 0.5)) {
    let rs = (p.pos - vec2f(params.stirX, params.stirY));
    let ws = exp((-dot(rs, rs) * 32));
    vel = (vel + (vec2f(((-rs.y * 4.5) + (params.gravX * 1.8)), ((rs.x * 4.5) + (params.gravY * 1.8))) * (((ws * 3.5) * params.dt))));
  }
  if ((params.splashBurst > 0u)) {
    let rc = (p.pos - vec2f(0.5, 0.42));
    let dist = max(length(rc), 0.03);
    let dir = (rc / dist);
    let wave = exp(((-dist * dist) * 16));
    vel = (vel + ((((dir * 1.15) + vec2f(0, 0.72))) * wave));
  }
  vel = (vel * 0.992);
  let spd = length(vel);
  if ((spd > 1.85)) {
    vel = (vel * ((1.85 / spd)));
  }
  var pos = (p.pos + (vel * params.dt));
  if ((pos.x < 0.025)) {
    pos.x = 0.025;
    vel.x = (abs(vel.x) * 0.72);
  } else if ((pos.x > 0.975)) {
    pos.x = 0.975;
    vel.x = (-abs(vel.x) * 0.72);
  }
  if ((pos.y < 0.025)) {
    pos.y = 0.025;
    vel.y = (abs(vel.y) * 0.68);
  } else if ((pos.y > 0.975)) {
    pos.y = 0.975;
    vel.y = (-abs(vel.y) * 0.68);
  }
  particlesOut[i] = FluidParticle(pos, vel);
}
