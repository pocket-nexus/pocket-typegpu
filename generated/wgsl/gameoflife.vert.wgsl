struct GolParams {
  gridSize: u32,
  brushX: f32,
  brushY: f32,
  brushActive: u32,
  brushRadius: f32,
  paused: u32,
  seed: u32,
  initRandom: u32,
};

struct RenderUniforms {
  aspect: f32,
  zoom: f32,
  centerX: f32,
  centerY: f32,
  brushX: f32,
  brushY: f32,
  brushRadius: f32,
  gridSize: f32,
};

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  let uvs = array<vec2f, 3>(vec2f(0, 0), vec2f(2, 0), vec2f(0, 2));
  return VertexOut(vec4f(positions[vid], 0, 1), uvs[vid]);
}
