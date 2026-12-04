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

@group(0) @binding(3) var<uniform> u: RenderUniforms;

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) color: vec4f,
};

@vertex
fn main(@location(0) v: vec2f, @location(1) center: vec2f, @location(2) velocity: vec2f) -> VertexOut {
  let angle = -atan2(velocity.x, velocity.y);
  let c = cos(angle);
  let s = sin(angle);
  let rotated = vec2f(((v.x * c) - (v.y * s)), ((v.x * s) + (v.y * c)));
  let p = (rotated + center);
  let col = ((sin((u.colorPalette.xyz + vec3f(angle))) * 0.45) + 0.45);
  return VertexOut(vec4f((p.x / u.aspect), p.y, 0, 1), vec4f(col, 1));
}
