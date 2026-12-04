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
fn main(@location(0) worldPos: vec3f, @location(1) worldNormal: vec3f, @location(2) uv: vec2f, @location(3) albedoMode: vec4f) -> @location(0) vec4f {
  let surfMode = albedoMode.w;
  let baseAlbedo = albedoMode.xyz;
  if ((surfMode > 2.5)) {
    let N = normalize(worldNormal);
    let V = normalize((mainFpU.camPos - worldPos));
    let core = pow(max(dot(N, V), 0), 1.5);
    let bulb = ((mainFpU.lightColor * ((0.95 + (core * 0.6)))) + (vec3f(0.45, 0.42, 0.35) * core));
    return vec4f(clamp(bulb, vec3f(0), vec3f(1)), 1);
  }
  let N = normalize(worldNormal);
  let toLight = (mainFpU.lightPos - worldPos);
  let dist = length(toLight);
  let L = (toLight / max(dist, 0.001));
  let ndotl = max(dot(N, L), 0);
  var shadow = 0;
  {
    let bias = (0.12 + (0.14 * ((1 - ndotl))));
    let biasedVec = ((worldPos + (N * bias)) - mainFpU.lightPos);
    let biasedDist = length(biasedVec);
    let dir = (biasedVec / max(biasedDist, 0.001));
    let refZ = ((biasedDist / mainFpU.farPlane) - 0.006);
    let storedZ = unpackDepth(textureSample(shadowCube, shadowSamp, dir));
    shadow = (step(refZ, storedZ) * step(0.001, ndotl));
  }
  var surf = baseAlbedo;
  if (((surfMode > 0.5) && (surfMode < 1.5))) {
    let cell = floor((worldPos.xz * 0.72));
    let chk = (fract((((cell.x + cell.y)) * 0.5)) * 2);
    surf = mix((baseAlbedo * 0.74), (baseAlbedo * 1.12), chk);
  } else if ((surfMode >= 1.5)) {
    let wf = abs((fract(((uv * 4) + vec2f(0.5))) - vec2f(0.5)));
    let seam = step(min(wf.x, wf.y), 0.022);
    surf = mix(baseAlbedo, (baseAlbedo * 0.78), (seam * 0.32));
  }
  let V = normalize((mainFpU.camPos - worldPos));
  let H = normalize((L + V));
  let att = (1 / (((1 + (0.048 * dist)) + ((0.014 * dist) * dist))));
  let ambient = (surf * ((vec3f(0.09, 0.11, 0.16) + (mainFpU.lightColor * 0.06))));
  let diffuse = ((surf * mainFpU.lightColor) * (((ndotl * 2.25) * att)));
  let spec = (mainFpU.lightColor * (((pow(max(dot(N, H), 0), 32) * 0.65) * att)));
  let lit = (ambient + (((diffuse + spec)) * shadow));
  return vec4f(clamp(lit, vec3f(0), vec3f(1)), 1);
}
