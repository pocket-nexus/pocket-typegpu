struct GlassBgUniforms {
  time: f32,
  aspect: f32,
  bgMode: f32,
  pad0: f32,
};

struct GlassLensUniforms {
  lensPos: vec2f,
  aspect: f32,
  cornerRadius: f32,
  halfSize: vec2f,
  refractStrength: f32,
  chromaStrength: f32,
  tintStrength: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

@group(0) @binding(0) var<uniform> bgU: GlassBgUniforms;

@group(0) @binding(1) var<uniform> lensU: GlassLensUniforms;

@group(0) @binding(2) var bgTex: texture_2d<f32>;

@group(0) @binding(3) var linSamp: sampler;

fn sdCircle(p: vec2f, r: f32) -> f32 {
  return length(p) - r;
}

fn sdRoundedBox2d(p: vec2f, b: vec2f, r: f32) -> f32 {
  let q = abs(p) - b + vec2f(r);
  return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

@fragment
fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
  let asp = lensU.aspect;
  let p = vec2f((((uv.x - lensU.lensPos.x)) * asp), (lensU.lensPos.y - uv.y));
  let hs = lensU.halfSize;
  let rad = lensU.cornerRadius;
  let sdf = sdRoundedBox2d(p, hs, rad);
  let bgSharp = textureSample(bgTex, linSamp, uv).rgb;
  var finalCol = bgSharp;
  if ((sdf <= 0.085)) {
    var bgWithShadow = bgSharp;
    {
      let shadowSdf = sdRoundedBox2d((p - vec2f(0.018, -0.028)), hs, rad);
      let shadowFactor = (1 - smoothstep(-0.015, 0.065, shadowSdf));
      bgWithShadow = (bgSharp * ((1 - (shadowFactor * 0.42))));
      finalCol = bgWithShadow;
    }
    if ((sdf <= 0.005)) {
      var n2 = vec2f(0, 1);
      {
        let eps = 0.003;
        let gx = (sdRoundedBox2d((p + vec2f(eps, 0)), hs, rad) - sdRoundedBox2d((p - vec2f(eps, 0)), hs, rad));
        let gy = (sdRoundedBox2d((p + vec2f(0, eps)), hs, rad) - sdRoundedBox2d((p - vec2f(0, eps)), hs, rad));
        n2 = normalize((vec2f(gx, gy) + vec2f(0.0001, 0.0001)));
      }
      let insideDepth = clamp((-sdf / 0.095), 0, 1);
      let edgeBend = (((1 - insideDepth)) * ((1 - insideDepth)));
      var glassCol = bgSharp;
      {
        let dirUv = vec2f((n2.x / asp), -n2.y);
        let refrUv = clamp((uv - (dirUv * ((lensU.refractStrength * ((0.16 + (0.84 * edgeBend))))))), vec2f(0.002), vec2f(0.998));
        let chromaOff = (dirUv * ((lensU.chromaStrength * ((0.28 + (1.35 * edgeBend))))));
        let cR = textureSample(bgTex, linSamp, clamp((refrUv - chromaOff), vec2f(0.002), vec2f(0.998))).r;
        let cG = textureSample(bgTex, linSamp, refrUv).g;
        let cB = textureSample(bgTex, linSamp, clamp((refrUv + chromaOff), vec2f(0.002), vec2f(0.998))).b;
        glassCol = vec3f(cR, cG, cB);
        let bs = vec2f((0.0045 / asp), 0.0045);
        let frost = (((((textureSample(bgTex, linSamp, clamp((refrUv + vec2f(bs.x, bs.y)), vec2f(0.002), vec2f(0.998))).rgb + textureSample(bgTex, linSamp, clamp((refrUv + vec2f(-bs.x, bs.y)), vec2f(0.002), vec2f(0.998))).rgb) + textureSample(bgTex, linSamp, clamp((refrUv + vec2f(bs.x, -bs.y)), vec2f(0.002), vec2f(0.998))).rgb) + textureSample(bgTex, linSamp, clamp((refrUv + vec2f(-bs.x, -bs.y)), vec2f(0.002), vec2f(0.998))).rgb)) * 0.25);
        glassCol = mix(glassCol, frost, (insideDepth * 0.42));
      }
      glassCol = mix(glassCol, vec3f(0.72, 0.8, 1), lensU.tintStrength);
      {
        let nz = sqrt(max(0.04, (1 - (edgeBend * 0.88))));
        let n3 = normalize(vec3f(((n2.x * edgeBend) * 1.15), ((n2.y * edgeBend) * 1.15), nz));
        let fresnel = pow((1 - clamp(n3.z, 0, 1)), 2.4);
        let specTop = pow(max(dot(n3, normalize(vec3f(-0.55, 0.72, 0.42))), 0), 18);
        let specBot = pow(max(dot(n3, normalize(vec3f(0.55, -0.68, 0.48))), 0), 12);
        let rimOutline = (1 - smoothstep(0, 0.011, abs(sdf)));
        glassCol = (((glassCol + (vec3f(0.92, 0.96, 1) * (((fresnel * 0.46) + (specTop * 0.65))))) + (vec3f(0.52, 0.85, 1) * ((specBot * 0.28)))) + (vec3f(1, 0.99, 1) * ((rimOutline * 0.55))));
      }
      let lensMask = (1 - smoothstep(-0.003, 0.003, sdf));
      finalCol = mix(bgWithShadow, glassCol, lensMask);
    }
  }
  return vec4f(clamp(finalCol, vec3f(0), vec3f(1)), 1);
}
