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

@fragment
fn main(@location(0) uv: vec2f, @location(1) color: vec3f) -> @location(0) vec4f {
  let edge = max(abs(uv.x), abs(uv.y));
  let rim = (smoothstep(0.75, 1, edge) * 0.16);
  let sheen = (((1 - edge)) * 0.08);
  return vec4f(clamp((color + vec3f((rim + sheen))), vec3f(0), vec3f(1)), 1);
}
