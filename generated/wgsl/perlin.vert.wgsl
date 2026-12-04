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

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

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

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  let uvs = array<vec2f, 3>(vec2f(0, 0), vec2f(2, 0), vec2f(0, 2));
  let p = positions[vid];
  return VertexOut(vec4f(p.x, p.y, 0, 1), uvs[vid]);
}
