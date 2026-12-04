struct ConfettiParticle {
  pos: vec3f,
  phase: f32,
  vel: vec3f,
  spinSpeed: f32,
  rot: vec3f,
  size: f32,
  color: vec3f,
  seed: f32,
};

struct ConfettiVert {
  posU: vec4f,
  colV: vec4f,
};

struct ConfettiParams {
  count: u32,
  burstTrigger: u32,
  theme: u32,
  frameSeed: u32,
  dt: f32,
  time: f32,
  windX: f32,
  gravity: f32,
};

struct RenderUniforms {
  mvp: mat4x4f,
};

@group(0) @binding(0) var<uniform> params: ConfettiParams;

@group(0) @binding(1) var<storage, read_write> particles: array<ConfettiParticle>;

@group(0) @binding(2) var<storage, read_write> vertsOut: array<ConfettiVert>;

fn hashRand(n: u32) -> f32 {
  var x: u32 = (((n ^ 61u)) ^ ((n >> 16u)));
  x = (x + ((x << 3u)));
  x = (x ^ ((x >> 4u)));
  x = (x * 668265261u);
  x = (x ^ ((x >> 15u)));
  return (f32((x & 65535u)) * 0.000015259);
}

fn themeColor(theme: u32, r: f32) -> vec3f {
  if ((theme == 1u)) {
    if ((r < 0.34)) {
      return vec3f(1, 0.84, 0.24);
    }
    if ((r < 0.68)) {
      return vec3f(0.98, 0.68, 0.16);
    }
    return vec3f(1, 0.96, 0.76);
  }
  if ((theme == 2u)) {
    if ((r < 0.25)) {
      return vec3f(0.06, 0.95, 0.98);
    }
    if ((r < 0.5)) {
      return vec3f(1, 0.08, 0.65);
    }
    if ((r < 0.75)) {
      return vec3f(0.58, 0.24, 1);
    }
    return vec3f(0.28, 1, 0.45);
  }
  if ((r < 0.2)) {
    return vec3f(1, 0.745, 0.043);
  }
  if ((r < 0.4)) {
    return vec3f(0.984, 0.337, 0.027);
  }
  if ((r < 0.6)) {
    return vec3f(1, 0, 0.431);
  }
  if ((r < 0.8)) {
    return vec3f(0.514, 0.22, 0.925);
  }
  return vec3f(0.227, 0.525, 1);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if ((idx >= params.count)) {
    return;
  }
  var p = particles[idx];
  let dt = params.dt;
  if (((params.burstTrigger != 0u) || (p.pos.y < -2.65))) {
    let hBase = (((idx * 1973u) + (params.frameSeed * 9277u)) + 26699u);
    let r0 = hashRand(hBase);
    let r1 = hashRand((hBase + 17u));
    let r2 = hashRand((hBase + 53u));
    let r3 = hashRand((hBase + 131u));
    let r4 = hashRand((hBase + 257u));
    if ((params.burstTrigger != 0u)) {
      let cannonX = select(1.45, -1.45, (((idx & 1u)) == 0u));
      let aimX = select(-0.95, 0.95, (cannonX < 0));
      p.pos = vec3f((cannonX + (((r0 - 0.5)) * 0.45)), (-1.85 + (r1 * 0.3)), (((r2 - 0.5)) * 0.8));
      p.vel = vec3f((aimX + (((r0 - 0.5)) * 2.4)), (2.8 + (r1 * 2.8)), (((r2 - 0.5)) * 1.9));
    } else {
      p.pos = vec3f((((r0 - 0.5)) * 6.4), (2.55 + (r1 * 1.4)), (((r2 - 0.5)) * 2.4));
      p.vel = vec3f((((r0 - 0.5)) * 0.65), (-0.45 - (r1 * 0.75)), (((r2 - 0.5)) * 0.45));
    }
    p.rot = vec3f((r0 * 6.283), (r1 * 6.283), (r2 * 6.283));
    p.spinSpeed = (2.6 + (r3 * 4.8));
    p.size = (0.075 + (r4 * 0.055));
    p.phase = (r3 * 6.28318);
    p.seed = r4;
  } else {
    let flutter = ((params.time * 3.1) + p.phase);
    let swayX = ((sin(flutter) * 1.45) + params.windX);
    let swayZ = (cos((flutter * 0.85)) * 1.15);
    p.vel.x += (swayX * dt);
    p.vel.y -= (params.gravity * dt);
    p.vel.z += (swayZ * dt);
    let drag = max(0.84, (1 - (1.35 * dt)));
    p.vel = (p.vel * drag);
    p.pos += (p.vel * dt);
    if ((p.pos.x > 3.9)) {
      p.pos.x -= 7.8;
    }
    if ((p.pos.x < -3.9)) {
      p.pos.x += 7.8;
    }
    p.rot += (vec3f((p.spinSpeed * 1.15), (p.spinSpeed * 0.82), (p.spinSpeed * 0.64)) * dt);
  }
  p.color = themeColor(params.theme, p.seed);
  particles[idx] = p;
  let cx = cos(p.rot.x);
  let sx = sin(p.rot.x);
  let cy = cos(p.rot.y);
  let sy = sin(p.rot.y);
  let cz = cos(p.rot.z);
  let sz = sin(p.rot.z);
  let rx = (cy * cz);
  let ry = (cy * sz);
  let rz = -sy;
  let ux = (((sx * sy) * cz) - (cx * sz));
  let uy = (((sx * sy) * sz) + (cx * cz));
  let uz = (sx * cy);
  let right = (vec3f(rx, ry, rz) * ((p.size * 1.25)));
  let up = (vec3f(ux, uy, uz) * ((p.size * 0.62)));
  let norm = normalize(cross(right, up));
  let lightDir = normalize(vec3f(0.38, 0.78, 0.52));
  let ndl = abs(dot(norm, lightDir));
  let spec = (pow(ndl, 10) * 0.65);
  let lit = ((p.color * ((0.42 + (0.68 * ndl)))) + (vec3f(1, 0.98, 0.94) * spec));
  let v0 = ((p.pos - right) - up);
  let v1 = ((p.pos + right) - up);
  let v2 = ((p.pos + right) + up);
  let v3 = ((p.pos - right) + up);
  let baseV = (idx * 4u);
  vertsOut[(baseV + 0u)] = ConfettiVert(vec4f(v0, -1), vec4f(lit, -1));
  vertsOut[(baseV + 1u)] = ConfettiVert(vec4f(v1, 1), vec4f(lit, -1));
  vertsOut[(baseV + 2u)] = ConfettiVert(vec4f(v2, 1), vec4f(lit, 1));
  vertsOut[(baseV + 3u)] = ConfettiVert(vec4f(v3, -1), vec4f(lit, 1));
}
