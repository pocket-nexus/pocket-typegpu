struct MatMulParams {
  size: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

struct RenderUniforms {
  aspect: f32,
  matSize: f32,
  time: f32,
  verifiedOk: f32,
};

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

fn tileGrid(p: vec2f, n: f32) -> f32 {
  let f = fract((p * ((n * 0.125))));
  let e = min(min(f.x, (1 - f.x)), min(f.y, (1 - f.y)));
  return (step(e, 0.03) * 0.22);
}

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  let uvs = array<vec2f, 3>(vec2f(0, 0), vec2f(2, 0), vec2f(0, 2));
  return VertexOut(vec4f(positions[vid], 0, 1), uvs[vid]);
}
