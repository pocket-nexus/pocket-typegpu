struct FpUniforms {
  span: vec2f,
  aspect: f32,
  time: f32,
  paletteMode: f32,
  showGrout: f32,
  pad0: f32,
  pad1: f32,
};

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  let uvs = array<vec2f, 3>(vec2f(0, 0), vec2f(2, 0), vec2f(0, 2));
  let p = positions[vid];
  return VertexOut(vec4f(p.x, p.y, 0, 1), uvs[vid]);
}
