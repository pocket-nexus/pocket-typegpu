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
  @location(0) seedInfo: vec3f,
};

fn seedPalette(id: f32) -> vec3f {
  let a = vec3f(0.5, 0.42, 0.64);
  let b = vec3f(0.46, 0.38, 0.36);
  let c = vec3f(1, 1, 0.85);
  let ph = vec3f(0.05, 0.32, 0.58);
  return clamp((a + (b * cos(((((c * id) + ph)) * 6.2831853)))), vec3f(0.08), vec3f(0.98));
}

@vertex
fn main(@location(0) pos: vec2f, @location(1) seedInfo: vec3f) -> VertexOut {
  return VertexOut(vec4f(pos.x, pos.y, 0, 1), seedInfo);
}
