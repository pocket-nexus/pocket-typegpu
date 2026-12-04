struct SkinVpUniforms {
  viewProj: mat4x4f,
  bones: array<mat4x4f, 4>,
};

struct SkinFpUniforms {
  camPos: vec3f,
  heatmapMode: f32,
  lightDir: vec3f,
  isFloor: f32,
};

@group(0) @binding(1) var<uniform> fpU: SkinFpUniforms;

struct FragmentIn {
  @location(0) worldPos: vec3f,
  @location(1) worldNormal: vec3f,
  @location(2) weightsOut: vec4f,
  @location(3) localY: vec2f,
};

@fragment
fn main(input: FragmentIn) -> @location(0) vec4f {
  let N = normalize(input.worldNormal);
  let L = normalize(fpU.lightDir);
  let V = normalize((fpU.camPos - input.worldPos));
  let H = normalize((L + V));
  let key = max(dot(N, L), 0);
  let fill = max(dot(N, normalize(vec3f(-0.75, 0.25, 0.55))), 0);
  let spec = pow(max(dot(N, H), 0), 36);
  let rim = pow((1 - max(dot(N, V), 0)), 2.8);
  if ((fpU.isFloor > 0.5)) {
    let g = (input.worldPos.xz * 0.65);
    let cell = floor(g);
    let chk = (fract((((cell.x + cell.y)) * 0.5)) * 2);
    let frac = abs((fract((g + vec2f(0.5))) - vec2f(0.5)));
    let fw = fwidth(g);
    let grid = max((1 - smoothstep(0, ((fw.x * 1.8) + 0.012), frac.x)), (1 - smoothstep(0, ((fw.y * 1.8) + 0.012), frac.y)));
    let tileCol = mix(vec3f(0.11, 0.14, 0.22), vec3f(0.17, 0.22, 0.32), chk);
    let base = mix(tileCol, vec3f(0.32, 0.66, 0.96), (grid * 0.42));
    let fade = exp((-length(input.worldPos.xz) * 0.12));
    let shadow = (1 - (0.55 * exp((-dot(input.worldPos.xz, input.worldPos.xz) * 1.6))));
    let lit = (((base * ((0.42 + (key * 0.65)))) * shadow) + vec3f((spec * 0.14)));
    let outFloor = mix(vec3f(0.04, 0.06, 0.11), lit, fade);
    return vec4f(clamp(outFloor, vec3f(0), vec3f(1)), 1);
  }
  let w = input.weightsOut;
  let boneHeat = ((((vec3f(0.14, 0.68, 1) * w.x) + (vec3f(0.18, 0.94, 0.58) * w.y)) + (vec3f(1, 0.78, 0.16) * w.z)) + (vec3f(1, 0.24, 0.56) * w.w));
  let rib = (0.5 + (0.5 * sin((input.localY.x * 18))));
  let studioMat = mix(vec3f(0.72, 0.78, 0.88), vec3f(0.28, 0.56, 0.92), smoothstep(0.75, 0.98, rib));
  let albedo = mix(studioMat, boneHeat, fpU.heatmapMode);
  let hemi = mix(vec3f(0.16, 0.2, 0.3), vec3f(0.45, 0.52, 0.68), ((N.y * 0.5) + 0.5));
  let lit = (((albedo * ((((hemi * 0.55) + (vec3f(1, 0.97, 0.92) * ((key * 0.92)))) + (vec3f(0.55, 0.72, 1) * ((fill * 0.35)))))) + (vec3f(1, 0.96, 0.9) * ((spec * 0.52)))) + (mix(vec3f(0.35, 0.75, 1), boneHeat, fpU.heatmapMode) * ((rim * 0.34))));
  return vec4f(clamp(lit, vec3f(0), vec3f(1)), 1);
}
