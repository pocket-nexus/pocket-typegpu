struct CubeVpUniforms {
  mvp: mat4x4f,
  model: mat4x4f,
  normalMat: mat3x3f,
};

struct CubeFpUniforms {
  camPos: vec3f,
  reflectivity: f32,
  lightDir: vec3f,
  tintMix: f32,
  baseTint: vec3f,
  shininess: f32,
};

@group(0) @binding(0) var<uniform> vpU: CubeVpUniforms;

struct VertexOut {
  @builtin(position) position: vec4f,
  @location(0) texDir: vec3f,
};

@vertex
fn main(@location(0) pos: vec3f) -> VertexOut {
  let clip = (vpU.mvp * vec4f(pos.x, pos.y, pos.z, 1));
  return VertexOut(vec4f(clip.x, clip.y, (clip.w * 0.999), clip.w), pos);
}
