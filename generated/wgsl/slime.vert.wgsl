struct SlimeParams {
  gridSize: u32,
  agentCount: u32,
  moveSpeed: f32,
  sensorAngle: f32,
  sensorDist: f32,
  turnSpeed: f32,
  evaporation: f32,
  seed: u32,
};

struct RenderUniforms {
  aspect: f32,
  paletteMode: f32,
  glowBoost: f32,
  pad0: f32,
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
