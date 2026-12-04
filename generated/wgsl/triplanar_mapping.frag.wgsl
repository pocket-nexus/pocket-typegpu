struct TriplanarVpUniforms {
  mvp: mat4x4f,
  model: mat4x4f,
  normalMat: mat3x3f,
};

struct TriplanarFpUniforms {
  camPos: vec3f,
  sharpness: f32,
  lightDir: vec3f,
  texScale: f32,
  bumpStrength: f32,
  showWeights: f32,
  rimTint: vec2f,
};

@group(0) @binding(1) var<uniform> fpU: TriplanarFpUniforms;

@group(0) @binding(2) var albedoTex: texture_2d<f32>;

@group(0) @binding(3) var normalTex: texture_2d<f32>;

@group(0) @binding(4) var texSamp: sampler;

@fragment
fn main(@location(0) worldPos: vec3f, @location(1) worldNormal: vec3f, @location(2) localPos: vec3f) -> @location(0) vec4f {
  let N = normalize(worldNormal);
  let absN = abs(N);
  let rawW = pow(max(absN, vec3f(0.0001)), vec3f(fpU.sharpness));
  let wSum = max(((rawW.x + rawW.y) + rawW.z), 0.0001);
  let w = (rawW / wSum);
  let p = (localPos * fpU.texScale);
  let sgn = ((step(vec3f(0), N) * 2) - vec3f(1));
  let uvX = vec2f((p.z * sgn.x), p.y);
  let uvY = vec2f((p.x * sgn.y), p.z);
  let uvZ = vec2f((p.x * sgn.z), p.y);
  let ax = textureSample(albedoTex, texSamp, uvX);
  let ay = textureSample(albedoTex, texSamp, uvY);
  let az = textureSample(albedoTex, texSamp, uvZ);
  let albedo = (((ax.rgb * w.x) + (ay.rgb * w.y)) + (az.rgb * w.z));
  let nxS = textureSample(normalTex, texSamp, uvX);
  let nyS = textureSample(normalTex, texSamp, uvY);
  let nzS = textureSample(normalTex, texSamp, uvZ);
  let tx = ((nxS.xyz * 2) - vec3f(1));
  let ty = ((nyS.xyz * 2) - vec3f(1));
  let tz = ((nzS.xyz * 2) - vec3f(1));
  let detail = (((vec3f(0, tx.y, (tx.x * sgn.x)) * w.x) + (vec3f((ty.x * sgn.y), 0, ty.y) * w.y)) + (vec3f((tz.x * sgn.z), tz.y, 0) * w.z));
  let shadedN = normalize((N + (detail * fpU.bumpStrength)));
  let roughness = clamp((((nxS.a * w.x) + (nyS.a * w.y)) + (nzS.a * w.z)), 0.12, 0.95);
  let L = normalize(fpU.lightDir);
  let V = normalize((fpU.camPos - worldPos));
  let H = normalize((L + V));
  let ndotl = max(dot(shadedN, L), 0);
  let ndoth = max(dot(shadedN, H), 0);
  let ndotv = max(dot(shadedN, V), 0);
  let hemi = mix(vec3f(0.1, 0.12, 0.18), vec3f(0.28, 0.31, 0.38), ((shadedN.y * 0.5) + 0.5));
  let fillL = normalize(vec3f(-0.65, -0.25, -0.55));
  let fill = (max(dot(shadedN, fillL), 0) * 0.24);
  let specPow = mix(72, 10, roughness);
  let specAmt = ((pow(ndoth, specPow) * ((1 - (roughness * 0.72)))) * 0.78);
  let rim = (pow((1 - ndotv), 3) * 0.32);
  let lit = (((albedo * (((hemi + (vec3f(1.02, 0.97, 0.9) * ((ndotl * 0.92)))) + (vec3f(0.45, 0.65, 0.95) * fill)))) + (vec3f(1, 0.97, 0.92) * specAmt)) + (vec3f(0.42, 0.72, 1) * rim));
  let outCol = mix(lit, w, fpU.showWeights);
  return vec4f(clamp(outCol, vec3f(0), vec3f(1)), 1);
}
