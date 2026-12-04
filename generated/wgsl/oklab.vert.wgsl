struct FpUniforms {
  hue: f32,
  aspect: f32,
  patternMode: f32,
  time: f32,
  colA: vec4f,
  colB: vec4f,
};

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

fn oklabToLinearRgb(lab: vec3f) -> vec3f {
  let l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
  let m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
  let s_ = lab.x - 0.0894841775 * lab.y - 1.291485548 * lab.z;
  let l = l_ * l_ * l_;
  let m = m_ * m_ * m_;
  let s = s_ * s_ * s_;
  return vec3f(
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s
  );
}

fn linearToSrgb(linear: vec3f) -> vec3f {
  let c = clamp(linear, vec3f(0.0), vec3f(1.0));
  return select(
    12.92 * c,
    1.055 * pow(c, vec3f(0.41666667)) - vec3f(0.055),
    gt(c, vec3f(0.0031308))
  );
}

fn oklabToRgb(lab: vec3f) -> vec3f {
  return linearToSrgb(oklabToLinearRgb(lab));
}

fn srgbToLinear(rgb: vec3f) -> vec3f {
  return select(
    rgb / 12.92,
    pow((rgb + vec3f(0.055)) / 1.055, vec3f(2.4)),
    gt(rgb, vec3f(0.04045))
  );
}

fn linearRgbToOklab(rgb: vec3f) -> vec3f {
  let l = 0.4122214708 * rgb.x + 0.5363325363 * rgb.y + 0.0514459929 * rgb.z;
  let m = 0.2119034982 * rgb.x + 0.6806995451 * rgb.y + 0.1073969566 * rgb.z;
  let s = 0.0883024619 * rgb.x + 0.2817188376 * rgb.y + 0.6299787005 * rgb.z;
  let l_ = sign(l) * pow(abs(l), 0.33333334);
  let m_ = sign(m) * pow(abs(m), 0.33333334);
  let s_ = sign(s) * pow(abs(s), 0.33333334);
  return vec3f(
    0.2104542553 * l_ + 0.793617785 * m_ - 0.0040720468 * s_,
    1.9779984951 * l_ - 2.428592205 * m_ + 0.4505937099 * s_,
    0.0259040371 * l_ + 0.7827717662 * m_ - 0.808675766 * s_
  );
}

fn rgbToOklab(rgb: vec3f) -> vec3f {
  return linearRgbToOklab(srgbToLinear(rgb));
}

fn patternOutOfGamut(uv: vec2f, mode: f32) -> f32 {
  if ((mode < 0.5)) {
    let suv = floor((uv * 24));
    let s = (suv.x + suv.y);
    return (s - (2 * floor((s * 0.5))));
  }
  if ((mode < 1.5)) {
    let dval = (((uv.x + uv.y)) * 18);
    let f = abs((fract(dval) - 0.5));
    let w = max(fwidth(dval), 0.002);
    return smoothstep((w * 0.6), (w * 1.8), f);
  }
  return 1;
}

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  let uvs = array<vec2f, 3>(vec2f(0, 0), vec2f(2, 0), vec2f(0, 2));
  let p = positions[vid];
  return VertexOut(vec4f(p.x, p.y, 0, 1), uvs[vid]);
}
