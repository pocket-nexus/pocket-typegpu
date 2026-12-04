struct FpUniforms {
  hue: f32,
  aspect: f32,
  patternMode: f32,
  time: f32,
  colA: vec4f,
  colB: vec4f,
};

@group(0) @binding(0) var<uniform> u: FpUniforms;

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

@fragment
fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
  let splitX = 0.56;
  let fwX = max(fwidth(uv.x), 0.0015);
  let fwY = max(fwidth(uv.y), 0.0015);
  if ((abs((uv.x - splitX)) < (fwX * 1.8))) {
    return vec4f(0.92, 0.95, 1, 1);
  }
  if ((uv.x < splitX)) {
    let t = saturate((uv.x / splitX));
    if ((abs((uv.y - 0.5)) < (fwY * 1.8))) {
      return vec4f(0.95, 0.97, 1, 1);
    }
    let cA = u.colA.xyz;
    let cB = u.colB.xyz;
    if ((uv.y > 0.5)) {
      let labA = rgbToOklab(cA);
      let labB = rgbToOklab(cB);
      let labMix = mix(labA, labB, t);
      let rgb = oklabToRgb(labMix);
      if ((uv.y < 0.58)) {
        let q = (floor((t * 12)) / 11);
        return vec4f(oklabToRgb(mix(labA, labB, q)), 1);
      }
      return vec4f(rgb, 1);
    }
    if ((uv.y > 0.42)) {
      let q = (floor((t * 12)) / 11);
      return vec4f(mix(cA, cB, q), 1);
    }
    return vec4f(mix(cA, cB, t), 1);
  }
  let localU = (((uv.x - splitX)) / ((1 - splitX)));
  let localV = saturate(uv.y);
  let chroma = (localU * 0.34);
  let lightness = localV;
  let yzDir = vec2f(cos(u.hue), sin(u.hue));
  let lab = vec3f(lightness, (yzDir.x * chroma), (yzDir.y * chroma));
  let linRgb = oklabToLinearRgb(lab);
  let outLo = any(lt(linRgb, vec3f(0)));
  let outHi = any(gt(linRgb, vec3f(1)));
  let outOfGamut = (outLo || outHi);
  let srgb = oklabToRgb(lab);
  let pat = ((patternOutOfGamut(vec2f(localU, localV), u.patternMode) * 0.16) + 0.84);
  let minC = min(linRgb.x, min(linRgb.y, linRgb.z));
  let maxC = max(linRgb.x, max(linRgb.y, linRgb.z));
  let gamutDist = min(minC, (1 - maxC));
  let edgeW = max(fwidth(gamutDist), 0.004);
  let boundary = (1 - smoothstep(0, (edgeW * 1.8), abs(gamutDist)));
  let base = select(srgb, (srgb * pat), outOfGamut);
  let finalCol = mix(base, vec3f(1, 1, 1), (boundary * 0.55));
  return vec4f(finalCol, 1);
}
