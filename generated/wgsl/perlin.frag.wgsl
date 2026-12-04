struct FpUniforms {
  time: f32,
  aspect: f32,
  gridSize: f32,
  sharpness: f32,
  sharpenMode: f32,
  paletteMode: f32,
  pad0: f32,
  pad1: f32,
};

const OCTAVES = 3;

@group(0) @binding(0) var<uniform> u: FpUniforms;

fn hash22(p: vec2f) -> vec2f {
  let h = vec2f(dot(p, vec2f(127.1, 311.7)), dot(p, vec2f(269.5, 183.3)));
  return (fract((sin(h) * 43758.5453)) * 6.2831853);
}

fn gradDot(cell: vec2f, frac: vec2f, off: vec2f, phase: f32) -> f32 {
  let angle = (hash22((cell + off)).x + phase);
  let g = vec2f(cos(angle), sin(angle));
  return dot(g, (frac - off));
}

fn perlin2dAnim(p: vec2f, phase: f32) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let w = (((f * f) * f) * (((f * (((f * 6) - 15))) + 10)));
  let n00 = gradDot(i, f, vec2f(0, 0), phase);
  let n10 = gradDot(i, f, vec2f(1, 0), phase);
  let n01 = gradDot(i, f, vec2f(0, 1), phase);
  let n11 = gradDot(i, f, vec2f(1, 1), phase);
  let nx0 = mix(n00, n10, w.x);
  let nx1 = mix(n01, n11, w.x);
  return (mix(nx0, nx1, w.y) * 1.4142);
}

fn exponentialSharpen(n: f32, sharpness: f32) -> f32 {
  return (sign(n) * pow(max(abs(n), 0.0001), (1 - sharpness)));
}

fn tanhSharpen(n: f32, sharpness: f32) -> f32 {
  return tanh((n * ((1 + (sharpness * 10)))));
}

@fragment
fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
  let suv = (vec2f((uv.x * u.aspect), uv.y) * u.gridSize);
  var total = 0;
  var amp = 0.62;
  var freq = 1;
  var norm = 0;
  {
    total += (perlin2dAnim(((suv * freq) + vec2f((0.0 * 3.7), (0.0 * 1.9))), (u.time * ((1 + (0.0 * 0.45))))) * amp);
    norm += amp;
    freq *= 2.02;
    amp *= 0.48;
  }
  {
    total += (perlin2dAnim(((suv * freq) + vec2f((1.0 * 3.7), (1.0 * 1.9))), (u.time * ((1 + (1.0 * 0.45))))) * amp);
    norm += amp;
    freq *= 2.02;
    amp *= 0.48;
  }
  {
    total += (perlin2dAnim(((suv * freq) + vec2f((2.0 * 3.7), (2.0 * 1.9))), (u.time * ((1 + (2.0 * 0.45))))) * amp);
    norm += amp;
    freq *= 2.02;
    amp *= 0.48;
  }
  let n = (total / norm);
  var sharp = 0;
  if ((u.sharpenMode < 0.5)) {
    sharp = exponentialSharpen(n, u.sharpness);
  } else {
    sharp = tanhSharpen(n, u.sharpness);
  }
  let n01 = saturate(((sharp * 0.5) + 0.5));
  let contour = abs((fract((n01 * 8)) - 0.5));
  let cw = max(fwidth((n01 * 8)), 0.002);
  let line = (1 - smoothstep(0, (cw * 1.4), contour));
  var dark = vec3f(0, 0.2, 1);
  var light = vec3f(1, 0.3, 0.5);
  if (((u.paletteMode > 0.5) && (u.paletteMode < 1.5))) {
    dark = vec3f(0.02, 0.14, 0.24);
    light = vec3f(0.18, 0.96, 0.72);
  } else if ((u.paletteMode >= 1.5)) {
    dark = vec3f(0.1, 0.04, 0.22);
    light = vec3f(1, 0.72, 0.16);
  }
  let col = (mix(dark, light, n01) + (vec3f(0.12, 0.14, 0.18) * line));
  return vec4f(col, 1);
}
