struct VpUniforms {
  aspect: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

struct FpUniforms {
  time: f32,
  tileDensity: f32,
  godRayStrength: f32,
  fullScreen: f32,
};

@group(0) @binding(0) var<uniform> uvParams: VpUniforms;

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

fn hash31(p: vec3f) -> f32 {
  return ((fract((sin(dot(p, vec3f(127.1, 311.7, 74.7))) * 43758.5453)) * 2) - 1);
}

fn perlin3d(p: vec3f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let w = ((f * f) * ((3 - (2 * f))));
  let n000 = hash31((i + vec3f(0, 0, 0)));
  let n100 = hash31((i + vec3f(1, 0, 0)));
  let n010 = hash31((i + vec3f(0, 1, 0)));
  let n110 = hash31((i + vec3f(1, 1, 0)));
  let n001 = hash31((i + vec3f(0, 0, 1)));
  let n101 = hash31((i + vec3f(1, 0, 1)));
  let n011 = hash31((i + vec3f(0, 1, 1)));
  let n111 = hash31((i + vec3f(1, 1, 1)));
  let nx00 = mix(n000, n100, w.x);
  let nx10 = mix(n010, n110, w.x);
  let nx01 = mix(n001, n101, w.x);
  let nx11 = mix(n011, n111, w.x);
  let nxy0 = mix(nx00, nx10, w.y);
  let nxy1 = mix(nx01, nx11, w.y);
  return mix(nxy0, nxy1, w.z);
}

fn tilePattern(uv: vec2f) -> f32 {
  let tiledUv = fract(uv);
  let proximity = abs(((tiledUv * 2) - 1));
  let maxProximity = max(proximity.x, proximity.y);
  return saturate((pow(max((1 - maxProximity), 0.0001), 0.6) * 5));
}

fn causticsLayer(uv: vec2f, t: f32, profile: vec3f) -> vec3f {
  let distortion = perlin3d(vec3f((uv * 0.5), (t * 0.2)));
  let uv2 = (uv + vec2f(distortion, distortion));
  let n = abs(perlin3d(vec3f((uv2 * 5), t)));
  return pow(vec3f(max((1 - n), 0.0001)), profile);
}

fn rotateXY(angle: f32) -> mat2x2f {
  return mat2x2f(vec2f(cos(angle), sin(angle)), vec2f(-sin(angle), cos(angle)));
}

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(0, 0.86), vec2f(-0.86, -0.82), vec2f(0.86, -0.82));
  let uvs = array<vec2f, 3>(vec2f(0.5, 1), vec2f(0, 0), vec2f(1, 0));
  let p = positions[vid];
  return VertexOut(vec4f((p.x / uvParams.aspect), p.y, 0, 1), uvs[vid]);
}
