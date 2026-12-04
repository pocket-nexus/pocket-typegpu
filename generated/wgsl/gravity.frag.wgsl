struct Body {
  pos: vec3f,
  mass: f32,
  vel: vec3f,
  hue: f32,
};

struct StarVert {
  posU: vec4f,
  colV: vec4f,
};

struct GravityParams {
  count: u32,
  paused: u32,
  dt: f32,
  softening: f32,
  camRight: vec3f,
  gConst: f32,
  camUp: vec3f,
  pointScale: f32,
};

struct RenderUniforms {
  mvp: mat4x4f,
};

fn starColor(hue: f32, isStar: f32) -> vec3f {
  if ((isStar > 0.5)) {
    return vec3f(1, 0.88, 0.58);
  }
  let r = (0.52 + (0.48 * cos((6.28318 * ((hue + 0))))));
  let g = (0.52 + (0.48 * cos((6.28318 * ((hue + 0.28))))));
  let b = (0.58 + (0.42 * cos((6.28318 * ((hue + 0.58))))));
  return vec3f(r, g, b);
}

@fragment
fn main(@location(0) uv: vec2f, @location(1) color: vec3f) -> @location(0) vec4f {
  let r2 = dot(uv, uv);
  let edge = clamp((1 - r2), 0, 1);
  let fade = (edge * edge);
  let core = (exp((-r2 * 18)) * fade);
  let halo = ((exp((-r2 * 5.2)) * 0.52) * fade);
  let glow = ((core * 1.35) + halo);
  let rgb = ((color * glow) + (vec3f(1, 0.97, 0.9) * ((core * 0.72))));
  return vec4f(rgb, glow);
}
