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

@group(0) @binding(4) var<uniform> u: RenderUniforms;

struct VertexIn {
  @location(0) posU: vec4f,
  @location(1) colV: vec4f,
};

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) color: vec3f,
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

@vertex
fn main(input: VertexIn) -> VertexOut {
  let clip = (u.mvp * vec4f(input.posU.xyz, 1));
  return VertexOut(clip, vec2f(input.posU.w, input.colV.w), input.colV.xyz);
}
