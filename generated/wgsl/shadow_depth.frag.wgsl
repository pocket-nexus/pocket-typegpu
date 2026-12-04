struct ShadowVpUniforms {
  mvp: mat4x4f,
  model: mat4x4f,
  normalMat: mat3x3f,
};

struct ShadowFpUniforms {
  lightViewProj: mat4x4f,
  camPos: vec3f,
  isFloor: f32,
  lightDir: vec3f,
  visMode: f32,
  albedo: vec3f,
  texelSize: f32,
};

@group(0) @binding(1) var<uniform> fpU: ShadowFpUniforms;

@group(0) @binding(2) var shadowMap: texture_2d<f32>;

@group(0) @binding(3) var shadowSamp: sampler;

fn packDepth(depth: f32) -> vec4f {
  let c = clamp(depth, 0, 0.99999);
  let enc = fract((vec3f(1, 255, 65025) * c));
  let adj = (enc - (vec3f(enc.y, enc.z, 0) * ((1 / 255))));
  return vec4f(adj.x, adj.y, adj.z, 1);
}

fn unpackDepth(rgba: vec4f) -> f32 {
  return dot(rgba.xyz, vec3f(1, (1 / 255), (1 / 65025)));
}

@fragment
fn main(@location(0) depthCoord: vec2f) -> @location(0) vec4f {
  let z = (depthCoord.x / depthCoord.y);
  return packDepth(z);
}
