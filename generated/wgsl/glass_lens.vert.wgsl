struct GlassBgUniforms {
  time: f32,
  aspect: f32,
  bgMode: f32,
  pad0: f32,
};

struct GlassLensUniforms {
  lensPos: vec2f,
  aspect: f32,
  cornerRadius: f32,
  halfSize: vec2f,
  refractStrength: f32,
  chromaStrength: f32,
  tintStrength: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

struct VertexOut {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
};

fn sdCircle(p: vec2f, r: f32) -> f32 {
  return length(p) - r;
}

fn sdRoundedBox2d(p: vec2f, b: vec2f, r: f32) -> f32 {
  let q = abs(p) - b + vec2f(r);
  return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  let uvs = array<vec2f, 3>(vec2f(0, 1), vec2f(2, 1), vec2f(0, -1));
  return VertexOut(vec4f(positions[vid], 0, 1), uvs[vid]);
}
