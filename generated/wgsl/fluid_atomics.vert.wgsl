struct FluidParticle {
  pos: vec2f,
  vel: vec2f,
};

struct AtomicFluidParams {
  gridSize: u32,
  particleCount: u32,
  splashBurst: u32,
  palette: u32,
  dt: f32,
  time: f32,
  gravX: f32,
  gravY: f32,
  stirX: f32,
  stirY: f32,
  stirActive: f32,
  pad0: f32,
};

struct RenderUniforms {
  aspect: f32,
  palette: f32,
  time: f32,
  stirX: f32,
  stirY: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

struct VertexIn {
  @builtin(vertex_index) vid: u32,
};

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn main(input: VertexIn) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  let uvs = array<vec2f, 3>(vec2f(0, 0), vec2f(2, 0), vec2f(0, 2));
  return VertexOut(vec4f(positions[input.vid], 0, 1), uvs[input.vid]);
}
