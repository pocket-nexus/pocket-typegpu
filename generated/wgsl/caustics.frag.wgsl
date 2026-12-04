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

@group(0) @binding(1) var<uniform> u: FpUniforms;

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

@fragment
fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
  let angle = 0.2;
  let fogColor = vec3f(0.05, 0.2, 0.7);
  let ambientColor = vec3f(0.2, 0.5, 1);
  let skewMat = mat2x2f(vec2f(cos(angle), sin(angle)), vec2f(((-sin(angle) * 10) + (uv.x * 3)), (cos(angle) * 5)));
  let skewedUv = (skewMat * uv);
  let tile = tilePattern((skewedUv * u.tileDensity));
  let albedo = mix(vec3f(0.1), vec3f(1), tile);
  let y15 = (uv.y * 1.5);
  let cuv = vec2f(((uv.x * ((((y15 * y15) * y15) + 0.1))) * 5), pow((((y15 + 0.1)) * 1.5), 3));
  let c1 = (causticsLayer(cuv, (u.time * 0.2), vec3f(4, 4, 1)) * vec3f(0.4, 0.65, 1));
  let c2 = (causticsLayer((cuv * 2), (u.time * 0.4), vec3f(16, 1, 4)) * vec3f(0.18, 0.3, 0.5));
  let blendCoord = vec3f((uv * vec2f(5, 10)), ((u.time * 0.2) + 5));
  let blend = saturate((perlin3d(blendCoord) + 0.3));
  let noFogColor = (albedo * mix(ambientColor, (c1 + c2), blend));
  let fog = min((sqrt(max(uv.y, 0)) * 1.2), 1);
  let godRayUv = (((rotateXY(-0.3) * uv)) * vec2f(15, 3));
  let godRayFactor = (uv.y * u.godRayStrength);
  let gr1 = ((((perlin3d(vec3f(godRayUv, (u.time * 0.5))) + 1)) * vec3f(0.18, 0.3, 0.5)) * godRayFactor);
  let gr2 = (((((perlin3d(vec3f((godRayUv * 2), (u.time * 0.3))) + 1)) * vec3f(0.18, 0.3, 0.5)) * godRayFactor) * 0.4);
  return vec4f(((mix(noFogColor, fogColor, fog) + gr1) + gr2), 1);
}
