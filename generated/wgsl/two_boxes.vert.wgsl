struct TwoBoxesVpUniforms {
  mvp: mat4x4f,
  model: mat4x4f,
  normalMat: mat3x3f,
};

struct TwoBoxesFpUniforms {
  camPos: vec3f,
  isFloor: f32,
  lightDir: vec3f,
  time: f32,
};

@group(0) @binding(0) var<uniform> vpU: TwoBoxesVpUniforms;

struct VertexOut {
  @builtin(position) position: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) worldNormal: vec3f,
  @location(2) uv: vec2f,
  @location(3) color: vec3f,
};

@vertex
fn main(@location(0) pos: vec3f, @location(1) normal: vec3f, @location(2) uv: vec2f, @location(3) color: vec3f) -> VertexOut {
  let wp = (vpU.model * vec4f(pos.x, pos.y, pos.z, 1));
  let clip = (vpU.mvp * vec4f(pos.x, pos.y, pos.z, 1));
  let wn = normalize((vpU.normalMat * normal));
  return VertexOut(clip, wp.xyz, wn, uv, color);
}
