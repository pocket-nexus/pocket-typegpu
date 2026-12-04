struct FluidParticle {
  pos: vec2f,
  vel: vec2f,
};

struct AtomicFluidParams {
  gridSize: u32,
  particleCount: u32,
  splashBurst: u32,
  palette: u32,
  dt: f32,
  time: f32,
  gravX: f32,
  gravY: f32,
  stirX: f32,
  stirY: f32,
  stirActive: f32,
  pad0: f32,
};

struct RenderUniforms {
  aspect: f32,
  palette: f32,
  time: f32,
  stirX: f32,
  stirY: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

@group(0) @binding(6) var<uniform> u: RenderUniforms;

@group(0) @binding(7) var fluidTex: texture_2d<f32>;

@group(0) @binding(8) var fluidSamp: sampler;

struct FragmentIn {
  @location(0) inUv: vec2f,
};

@fragment
fn main(input: FragmentIn) -> @location(0) vec4f {
  let uv = input.inUv;
  let s = textureSample(fluidTex, fluidSamp, uv);
  let sR = textureSample(fluidTex, fluidSamp, (uv + vec2f(0.015, 0)));
  let sU = textureSample(fluidTex, fluidSamp, (uv + vec2f(0, 0.015)));
  let vx = (((s.x - 0.5)) * 2);
  let vy = (((s.y - 0.5)) * 2);
  let dens = s.z;
  let energy = s.w;
  let gradX = (((sR.z - dens)) * 5);
  let gradY = (((sU.z - dens)) * 5);
  let n = normalize(vec3f(-gradX, -gradY, 0.45));
  let lightDir = normalize(vec3f(0.45, 0.68, 0.58));
  let spec = (pow(max(dot(n, lightDir), 0), 22) * smoothstep(0.08, 0.45, dens));
  var deepCol = vec3f(0.02, 0.06, 0.14);
  var midCol = vec3f(0.04, 0.58, 0.92);
  var crestCol = vec3f(0.32, 0.98, 0.92);
  if ((u.palette > 1.5)) {
    deepCol = vec3f(0.02, 0.09, 0.08);
    midCol = vec3f(0.06, 0.78, 0.54);
    crestCol = vec3f(0.82, 1, 0.35);
  } else if ((u.palette > 0.5)) {
    deepCol = vec3f(0.11, 0.03, 0.08);
    midCol = vec3f(0.95, 0.24, 0.38);
    crestCol = vec3f(1, 0.88, 0.28);
  }
  let flowShift = clamp((0.5 + (0.5 * sin((((vx * 2.8) - (vy * 2.4)) + (u.time * 0.9))))), 0, 1);
  let fluidHue = mix(midCol, crestCol, clamp(((energy * 0.72) + (flowShift * 0.38)), 0, 1));
  let gx = abs((fract((uv.x * 16)) - 0.5));
  let gy = abs((fract((uv.y * 9)) - 0.5));
  let grid = (max((1 - smoothstep(0.47, 0.5, gx)), (1 - smoothstep(0.47, 0.5, gy))) * 0.07);
  let bg = (deepCol + (vec3f(0.1, 0.22, 0.34) * grid));
  let mask = smoothstep(0.03, 0.52, dens);
  let foam = smoothstep(0.55, 0.96, (dens + (energy * 0.25)));
  var col = mix(bg, (fluidHue * ((0.45 + (0.85 * dens)))), mask);
  col = ((col + (crestCol * ((foam * 0.38)))) + (vec3f(0.95, 0.98, 1) * ((spec * 0.85))));
  let dStir = length(vec2f((((uv.x - u.stirX)) * u.aspect), (uv.y - u.stirY)));
  let ring = (exp((-abs((dStir - 0.055)) * 55)) * 0.35);
  col = (col + (vec3f(0.4, 0.9, 1) * ring));
  return vec4f(clamp(col, vec3f(0), vec3f(1)), 1);
}
