struct BoxRayUniforms {
  camPos: vec3f,
  aspect: f32,
  camRight: vec3f,
  density: f32,
  camUp: vec3f,
  solidMode: f32,
  camFwd: vec3f,
  time: f32,
};

struct VertexOut {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
};

fn backdrop(uv: vec2f) -> vec3f {
  let ndc = ((uv * 2) - vec2f(1, 1));
  let vig = clamp((1 - (dot(ndc, ndc) * 0.28)), 0, 1);
  let grad = mix(vec3f(0.03, 0.04, 0.09), vec3f(0.1, 0.14, 0.24), clamp(((uv.y * 0.85) + 0.15), 0, 1));
  return (grad * ((0.72 + (0.35 * vig))));
}

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  let uvs = array<vec2f, 3>(vec2f(0, 0), vec2f(2, 0), vec2f(0, 2));
  return VertexOut(vec4f(positions[vid], 0, 1), uvs[vid]);
}
