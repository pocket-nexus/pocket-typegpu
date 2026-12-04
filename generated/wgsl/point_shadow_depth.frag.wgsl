struct PointShadowVpUniforms {
  mvp: mat4x4f,
  model: mat4x4f,
  normalMat: mat3x3f,
  albedoMode: vec4f,
};

struct PointShadowMainFpUniforms {
  lightPos: vec3f,
  farPlane: f32,
  camPos: vec3f,
  pad0: f32,
  lightColor: vec3f,
  pad1: f32,
};

@group(0) @binding(1) var<uniform> mainFpU: PointShadowMainFpUniforms;

@group(0) @binding(2) var shadowCube: texture_cube<f32>;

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
fn main(@location(0) relLight: vec3f) -> @location(0) vec4f {
  let dist = length(relLight);
  return packDepth(dist);
}
