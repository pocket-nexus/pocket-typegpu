struct JfaStepUniforms {
  stepUv: f32,
  aspect: f32,
  pad0: f32,
  pad1: f32,
};

struct JfaDisplayUniforms {
  aspect: f32,
  time: f32,
  viewMode: f32,
  texelSize: f32,
};

struct VertexOut {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
};

fn seedPalette(id: f32) -> vec3f {
  let a = vec3f(0.5, 0.42, 0.64);
  let b = vec3f(0.46, 0.38, 0.36);
  let c = vec3f(1, 1, 0.85);
  let ph = vec3f(0.05, 0.32, 0.58);
  return clamp((a + (b * cos(((((c * id) + ph)) * 6.2831853)))), vec3f(0.08), vec3f(0.98));
}

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  let uvs = array<vec2f, 3>(vec2f(0, 1), vec2f(2, 1), vec2f(0, -1));
  return VertexOut(vec4f(positions[vid], 0, 1), uvs[vid]);
}
