struct Params {
  time: f32,
  aspectRatio: f32,
  cameraPos: vec2f,
  tunnelDepth: f32,
  bigStrips: f32,
  smallStrips: f32,
  dollyZoom: f32,
  color: vec3f,
};

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  return VertexOut(vec4f(positions[vid], 0, 1), positions[vid]);
}
