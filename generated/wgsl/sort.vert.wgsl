struct SortParams {
  count: u32,
  buckets: u32,
  pad0: u32,
  pad1: u32,
};

struct RenderUniforms {
  aspect: f32,
  progress: f32,
  verifiedOk: f32,
  time: f32,
};

struct VertexIn {
  @builtin(vertex_index) vid: u32,
};

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

fn rainbowSpectrum(t: f32) -> vec3f {
  let r = (0.52 + (0.48 * cos((6.28318 * (((t * 0.85) + 0))))));
  let g = (0.52 + (0.48 * cos((6.28318 * (((t * 0.85) + 0.33))))));
  let b = (0.52 + (0.48 * cos((6.28318 * (((t * 0.85) + 0.67))))));
  return vec3f(r, g, b);
}

@vertex
fn main(input: VertexIn) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  let uvs = array<vec2f, 3>(vec2f(0, 0), vec2f(2, 0), vec2f(0, 2));
  return VertexOut(vec4f(positions[input.vid], 0, 1), uvs[input.vid]);
}
