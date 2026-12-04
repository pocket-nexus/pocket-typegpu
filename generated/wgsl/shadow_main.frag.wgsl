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
fn main(@location(0) worldPos: vec3f, @location(1) worldNormal: vec3f, @location(2) uv: vec2f) -> @location(0) vec4f {
  let N = normalize(worldNormal);
  let L = normalize(fpU.lightDir);
  let V = normalize((fpU.camPos - worldPos));
  let H = normalize((L + V));
  let ndotl = max(dot(N, L), 0);
  let lp4 = (fpU.lightViewProj * vec4f(worldPos.x, worldPos.y, worldPos.z, 1));
  let invW = (1 / lp4.w);
  let curDepth = (lp4.z * invW);
  let suv = vec2f((((lp4.x * invW) * 0.5) + 0.5), (0.5 - ((lp4.y * invW) * 0.5)));
  let bias = max(0.004, (0.012 * ((1 - ndotl))));
  let halfTs = (fpU.texelSize * 0.65);
  var shadow = 1;
  if (((((((suv.x > 0.01) && (suv.x < 0.99)) && (suv.y > 0.01)) && (suv.y < 0.99)) && (curDepth > 0)) && (curDepth < 1))) {
    let refZ = (curDepth - bias);
    let s00 = step(refZ, unpackDepth(textureSample(shadowMap, shadowSamp, (suv + vec2f(-halfTs, -halfTs)))));
    let s10 = step(refZ, unpackDepth(textureSample(shadowMap, shadowSamp, (suv + vec2f(halfTs, -halfTs)))));
    let s01 = step(refZ, unpackDepth(textureSample(shadowMap, shadowSamp, (suv + vec2f(-halfTs, halfTs)))));
    let s11 = step(refZ, unpackDepth(textureSample(shadowMap, shadowSamp, (suv + vec2f(halfTs, halfTs)))));
    shadow = (((((s00 + s10) + s01) + s11)) * 0.25);
  }
  var surfColor = fpU.albedo;
  if ((fpU.isFloor > 0.5)) {
    let g = (worldPos.xz * 0.65);
    let cell = floor(g);
    let chk = (fract((((cell.x + cell.y)) * 0.5)) * 2);
    let frac = abs((fract((g + vec2f(0.5))) - vec2f(0.5)));
    let fw = fwidth(g);
    let grid = max((1 - smoothstep(0, ((fw.x * 1.6) + 0.012), frac.x)), (1 - smoothstep(0, ((fw.y * 1.6) + 0.012), frac.y)));
    let tile = mix((fpU.albedo * 0.86), (fpU.albedo * 1.08), chk);
    surfColor = mix(tile, vec3f(0.82, 0.88, 1), (grid * 0.25));
  } else {
    let dEdge = min(min(uv.x, (1 - uv.x)), min(uv.y, (1 - uv.y)));
    let edge = (1 - smoothstep(0.015, 0.04, dEdge));
    surfColor = mix(fpU.albedo, vec3f(1, 0.98, 0.95), (edge * 0.25));
  }
  let ambient = (surfColor * vec3f(0.22, 0.26, 0.38));
  let diffuse = ((surfColor * vec3f(1, 0.96, 0.88)) * ((ndotl * 1.05)));
  let spec = (vec3f(1, 0.97, 0.92) * ((pow(max(dot(N, H), 0), 32) * 0.45)));
  let lit = (ambient + (((diffuse + spec)) * shadow));
  let distFade = exp((-length(worldPos.xz) * 0.045));
  let shaded = select(lit, mix(vec3f(0.05, 0.08, 0.14), lit, distFade), (fpU.isFloor > 0.5));
  let outCol = mix(shaded, vec3f(shadow, shadow, shadow), fpU.visMode);
  return vec4f(clamp(outCol, vec3f(0), vec3f(1)), 1);
}
