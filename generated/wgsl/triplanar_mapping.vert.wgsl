struct TriplanarVpUniforms {
  mvp: mat4x4f,
  model: mat4x4f,
  normalMat: mat3x3f,
};

struct TriplanarFpUniforms {
  camPos: vec3f,
  sharpness: f32,
  lightDir: vec3f,
  texScale: f32,
  bumpStrength: f32,
  showWeights: f32,
  rimTint: vec2f,
};

@group(0) @binding(0) var<uniform> vpU: TriplanarVpUniforms;

struct VertexOut {
  @builtin(position) position: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) worldNormal: vec3f,
  @location(2) localPos: vec3f,
};

@vertex
fn main(@location(0) pos: vec3f, @location(1) normal: vec3f, @location(2) uv: vec2f) -> VertexOut {
  let wp = (vpU.model * vec4f(pos.x, pos.y, pos.z, 1));
  let clip = (vpU.mvp * vec4f(pos.x, pos.y, pos.z, 1));
  let wn = normalize((vpU.normalMat * normal));
  return VertexOut(clip, wp.xyz, wn, pos);
}
