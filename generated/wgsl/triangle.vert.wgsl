struct Uniforms {
  aspect: f32,
  time: f32,
  spin: f32,
  scale: f32,
};

const purple = vec4f(0.769, 0.392, 1, 1);

const blue = vec4f(0.114, 0.447, 0.941, 1);

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

fn getGradientColor(ratio: f32) -> vec4f {
  return mix(purple, blue, ratio);
}

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(0, 0.58), vec2f(-0.55, -0.45), vec2f(0.55, -0.45));
  let uvs = array<vec2f, 3>(vec2f(0.5, 1), vec2f(0, 0), vec2f(1, 0));
  let p0 = (positions[vid] * u.scale);
  let ang = (u.time * u.spin);
  let c = cos(ang);
  let s = sin(ang);
  let rot = vec2f(((p0.x * c) - (p0.y * s)), ((p0.x * s) + (p0.y * c)));
  return VertexOut(vec4f((rot.x / u.aspect), rot.y, 0, 1), uvs[vid]);
}
