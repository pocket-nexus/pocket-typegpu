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

@group(0) @binding(1) var<uniform> fpU: CubeFpUniforms;

@group(0) @binding(2) var envCube: texture_cube<f32>;

@group(0) @binding(3) var envSamp: sampler;

@fragment
fn main(@location(0) texDir: vec3f) -> @location(0) vec4f {
  let dir = normalize(texDir);
  let env = textureSample(envCube, envSamp, dir);
  return vec4f(env.rgb, 1);
}
