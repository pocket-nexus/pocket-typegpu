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

@group(0) @binding(0) var<uniform> vpU: ShadowVpUniforms;

struct VertexOut {
  @builtin(position) position: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) worldNormal: vec3f,
  @location(2) uv: vec2f,
};

fn packDepth(depth: f32) -> vec4f {
  let c = clamp(depth, 0, 0.99999);
  let enc = fract((vec3f(1, 255, 65025) * c));
  let adj = (enc - (vec3f(enc.y, enc.z, 0) * ((1 / 255))));
  return vec4f(adj.x, adj.y, adj.z, 1);
}

fn unpackDepth(rgba: vec4f) -> f32 {
  return dot(rgba.xyz, vec3f(1, (1 / 255), (1 / 65025)));
}

@vertex
fn main(@location(0) pos: vec3f, @location(1) normal: vec3f, @location(2) uv: vec2f) -> VertexOut {
  let wp = (vpU.model * vec4f(pos.x, pos.y, pos.z, 1));
  let clip = (vpU.mvp * vec4f(pos.x, pos.y, pos.z, 1));
  let wn = normalize((vpU.normalMat * normal));
  return VertexOut(clip, wp.xyz, wn, uv);
}
