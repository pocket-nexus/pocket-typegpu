struct Params {
  separationDistance: f32,
  separationStrength: f32,
  alignmentDistance: f32,
  alignmentStrength: f32,
  cohesionDistance: f32,
  cohesionStrength: f32,
  triangleSize: f32,
  count: f32,
};

struct TriangleData {
  position: vec2f,
  velocity: vec2f,
};

struct RenderUniforms {
  colorPalette: vec4f,
  aspect: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

@fragment
fn main(@location(0) color: vec4f) -> @location(0) vec4f {
  return color;
}
