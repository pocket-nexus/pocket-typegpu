struct TwoBoxesVpUniforms {
  mvp: mat4x4f,
  model: mat4x4f,
  normalMat: mat3x3f,
};

struct TwoBoxesFpUniforms {
  camPos: vec3f,
  isFloor: f32,
  lightDir: vec3f,
  time: f32,
};

@group(0) @binding(1) var<uniform> fpU: TwoBoxesFpUniforms;

@fragment
fn main(@location(0) worldPos: vec3f, @location(1) worldNormal: vec3f, @location(2) uv: vec2f, @location(3) color: vec3f) -> @location(0) vec4f {
  let N = normalize(worldNormal);
  let L = normalize(fpU.lightDir);
  let V = normalize((fpU.camPos - worldPos));
  let H = normalize((L + V));
  let ndotl = max(dot(N, L), 0);
  let spec = pow(max(dot(N, H), 0), 32);
  let hemi = mix(vec3f(0.16, 0.19, 0.28), vec3f(0.4, 0.48, 0.64), ((N.y * 0.5) + 0.5));
  var outCol = vec3f(0);
  if ((fpU.isFloor > 0.5)) {
    let g = (worldPos.xz * 0.5);
    let cell = floor(g);
    let chk = (fract((((cell.x + cell.y)) * 0.5)) * 2);
    let frac = abs((fract((g + vec2f(0.5))) - vec2f(0.5)));
    let fw = fwidth(g);
    let grid = max((1 - smoothstep(0, ((fw.x * 1.8) + 0.012), frac.x)), (1 - smoothstep(0, ((fw.y * 1.8) + 0.012), frac.y)));
    let tileCol = mix(vec3f(0.14, 0.18, 0.27), vec3f(0.23, 0.3, 0.42), chk);
    let base = mix(tileCol, vec3f(0.36, 0.68, 0.98), (grid * 0.45));
    let distFade = exp((-length(worldPos.xz) * 0.065));
    let lit = ((base * (((hemi * 0.75) + (vec3f(0.85, 0.88, 0.95) * ((ndotl * 0.65)))))) + vec3f((spec * 0.18)));
    outCol = mix(vec3f(0.05, 0.08, 0.14), lit, distFade);
  } else {
    let dEdge = min(min(uv.x, (1 - uv.x)), min(uv.y, (1 - uv.y)));
    let fwEdge = max(fwidth(uv.x), fwidth(uv.y));
    let edgeMask = (1 - smoothstep(0.018, (0.032 + (fwEdge * 1.5)), dEdge));
    let rim = pow((1 - max(dot(N, V), 0)), 3);
    let albedo = mix(color, vec3f(0.95, 0.98, 1), (edgeMask * 0.55));
    outCol = ((albedo * (((hemi * 0.8) + (vec3f(1, 0.97, 0.92) * ((ndotl * 0.88)))))) + (vec3f(0.78, 0.9, 1) * (((spec * 0.55) + (rim * 0.22)))));
  }
  return vec4f(clamp(outCol, vec3f(0), vec3f(1)), 1);
}
