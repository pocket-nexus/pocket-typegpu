struct FluidParams {
  gridSize: u32,
  palette: u32,
  burst: u32,
  stirActive: u32,
  dt: f32,
  time: f32,
  stirX: f32,
  stirY: f32,
  stirVx: f32,
  stirVy: f32,
  dissipation: f32,
  pad0: f32,
};

struct RenderUniforms {
  aspect: f32,
  palette: f32,
  stirX: f32,
  stirY: f32,
};

@group(0) @binding(9) var<uniform> u: RenderUniforms;

@group(0) @binding(10) var dyeTex: texture_2d<f32>;

@group(0) @binding(11) var dyeSamp: sampler;

fn clampCoord(v: i32, n: i32) -> u32 {
  return u32(clamp(v, 0i, (n - 1i)));
}

fn jetColor(pal: u32, idx: u32, t: f32) -> vec3f {
  let shift = (0.5 + (0.5 * sin(((t * 0.7) + (f32(idx) * 2.1)))));
  if ((pal == 1u)) {
    if ((idx == 0u)) {
      return mix(vec3f(1, 0.22, 0.04), vec3f(1, 0.72, 0.1), shift);
    }
    if ((idx == 1u)) {
      return mix(vec3f(0.95, 0.08, 0.45), vec3f(1, 0.35, 0.15), shift);
    }
    return vec3f(1, 0.92, 0.35);
  }
  if ((pal == 2u)) {
    if ((idx == 0u)) {
      return mix(vec3f(0.02, 0.78, 0.98), vec3f(0.12, 0.98, 0.65), shift);
    }
    if ((idx == 1u)) {
      return mix(vec3f(0.14, 0.32, 1), vec3f(0.04, 0.88, 0.95), shift);
    }
    return vec3f(0.55, 1, 0.88);
  }
  if ((idx == 0u)) {
    return mix(vec3f(0.08, 0.78, 1), vec3f(0.28, 0.95, 0.72), shift);
  }
  if ((idx == 1u)) {
    return mix(vec3f(1, 0.16, 0.62), vec3f(0.68, 0.22, 1), shift);
  }
  return vec3f(1, 0.82, 0.25);
}

@fragment
fn main(@location(0) inUv: vec2f) -> @location(0) vec4f {
  let raw = textureSample(dyeTex, dyeSamp, inUv).xyz;
  let luma = dot(raw, vec3f(0.299, 0.587, 0.114));
  let gx = (dpdx(luma) * 32);
  let gy = (dpdy(luma) * 32);
  let n = normalize(vec3f(-gx, -gy, 1));
  let spec = (pow(max(dot(n, normalize(vec3f(0.35, 0.45, 0.82))), 0), 16) * 0.24);
  let baseBg = vec3f(0.015, 0.025, 0.055);
  var col = ((baseBg + (raw * 1.18)) + vec3f((spec * luma)));
  let diff = (((inUv - vec2f(u.stirX, u.stirY))) * vec2f(u.aspect, 1));
  let ring = (exp((-abs((length(diff) - 0.032)) * 140)) * 0.45);
  col += (vec3f(0.9, 0.96, 1) * ring);
  return vec4f(clamp(col, vec3f(0), vec3f(1)), 1);
}
