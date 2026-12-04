struct SkinVpUniforms {
  viewProj: mat4x4f,
  bones: array<mat4x4f, 4>,
};

struct SkinFpUniforms {
  camPos: vec3f,
  heatmapMode: f32,
  lightDir: vec3f,
  isFloor: f32,
};

@group(0) @binding(0) var<uniform> vpU: SkinVpUniforms;

struct VertexIn {
  @location(0) pos: vec3f,
  @location(1) normal: vec3f,
  @location(2) joints: vec4f,
  @location(3) weights: vec4f,
};

struct VertexOut {
  @builtin(position) position: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) worldNormal: vec3f,
  @location(2) weightsOut: vec4f,
  @location(3) localY: vec2f,
};

@vertex
fn main(input: VertexIn) -> VertexOut {
  let p = vec4f(input.pos.x, input.pos.y, input.pos.z, 1);
  let n = vec4f(input.normal.x, input.normal.y, input.normal.z, 0);
  let w = input.weights;
  let wp = (((((vpU.bones[0] * p) * w.x) + ((vpU.bones[1] * p) * w.y)) + ((vpU.bones[2] * p) * w.z)) + ((vpU.bones[3] * p) * w.w));
  let wn4 = (((((vpU.bones[0] * n) * w.x) + ((vpU.bones[1] * n) * w.y)) + ((vpU.bones[2] * n) * w.z)) + ((vpU.bones[3] * n) * w.w));
  let clip = (vpU.viewProj * vec4f(wp.x, wp.y, wp.z, 1));
  return VertexOut(clip, wp.xyz, normalize(wn4.xyz), w, vec2f(input.pos.y, input.joints.x));
}
