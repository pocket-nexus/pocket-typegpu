struct BlurSceneUniforms {
  time: f32,
  aspect: f32,
  sceneMode: f32,
  pad: f32,
};

struct BlurPassUniforms {
  texelStep: vec2f,
  splitX: f32,
  radius: f32,
};

@group(0) @binding(0) var<uniform> sceneU: BlurSceneUniforms;

@group(0) @binding(1) var<uniform> blurU: BlurPassUniforms;

@group(0) @binding(2) var srcTex0: texture_2d<f32>;

@group(0) @binding(3) var srcTex1: texture_2d<f32>;

@group(0) @binding(4) var linSamp: sampler;

fn renderNeonScene(p: vec2f, t: f32) -> vec3f {
  var col = vec3f(0.04, 0.05, 0.11);
  {
    let f = abs((fract(((p * 7.5) + vec2f(0.5))) - vec2f(0.5)));
    let gridLine = max((1 - smoothstep(0.018, 0.042, f.x)), (1 - smoothstep(0.018, 0.042, f.y)));
    col = mix(col, vec3f(0.18, 0.28, 0.48), (gridLine * 0.65));
  }
  {
    let ca = cos((t * 0.65));
    let sa = sin((t * 0.65));
    let dDiamond = (abs(((p.x * ca) - (p.y * sa))) + abs(((p.x * sa) + (p.y * ca))));
    let diaRing = (1 - smoothstep(0.012, 0.028, abs((dDiamond - 0.34))));
    let diaInner = (1 - smoothstep(0.008, 0.02, abs((dDiamond - 0.19))));
    col = ((col + (vec3f(0.12, 0.92, 1) * ((diaRing * 1.15)))) + (vec3f(1, 0.85, 0.18) * ((diaInner * 1.05))));
  }
  {
    let o1 = vec2f((cos((t * 0.9)) * 0.44), (sin((t * 0.9)) * 0.24));
    let d1 = length((p - o1));
    let d2 = length((p + o1));
    col = mix(col, vec3f(1, 0.18, 0.58), (1 - smoothstep(0.075, 0.088, d1)));
    col = mix(col, vec3f(0.15, 0.98, 0.52), (1 - smoothstep(0.075, 0.088, d2)));
    let rings = (((1 - smoothstep(0.006, 0.015, abs((d1 - 0.11))))) + ((1 - smoothstep(0.006, 0.015, abs((d2 - 0.11))))));
    col = (col + (vec3f(1, 0.96, 0.98) * ((rings * 0.95))));
  }
  {
    let o3 = vec2f((cos(((t * 0.7) + 1.8)) * 0.56), (sin(((t * 1.1) + 1.2)) * 0.28));
    col = mix(col, vec3f(1, 0.62, 0.1), (1 - smoothstep(0.062, 0.075, length((p - o3)))));
    col = mix(col, vec3f(0.55, 0.38, 1), (1 - smoothstep(0.062, 0.075, length((p + o3)))));
  }
  let stripe = (step(0.86, fract(((((p.x + p.y)) * 9) + (t * 0.25)))) * smoothstep(0.45, 0.72, length(p)));
  col = (col + (vec3f(0.95, 0.32, 0.85) * ((stripe * 0.55))));
  return clamp(col, vec3f(0), vec3f(1));
}

@fragment
fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
  let split = blurU.splitX;
  let distLine = abs((uv.x - split));
  if ((distLine < 0.0018)) {
    return vec4f(0.95, 0.98, 1, 1);
  }
  if ((uv.x < split)) {
    let orig = textureSample(srcTex0, linSamp, uv).rgb;
    return vec4f(orig, 1);
  }
  let step = blurU.texelStep;
  var acc = (textureSample(srcTex1, linSamp, uv).rgb * 0.20236);
  acc = (acc + (textureSample(srcTex1, linSamp, (uv + (step * 1))).rgb * 0.17904));
  acc = (acc + (textureSample(srcTex1, linSamp, (uv - (step * 1))).rgb * 0.17904));
  acc = (acc + (textureSample(srcTex1, linSamp, (uv + (step * 2))).rgb * 0.12401));
  acc = (acc + (textureSample(srcTex1, linSamp, (uv - (step * 2))).rgb * 0.12401));
  acc = (acc + (textureSample(srcTex1, linSamp, (uv + (step * 3))).rgb * 0.06723));
  acc = (acc + (textureSample(srcTex1, linSamp, (uv - (step * 3))).rgb * 0.06723));
  acc = (acc + (textureSample(srcTex1, linSamp, (uv + (step * 4))).rgb * 0.02853));
  acc = (acc + (textureSample(srcTex1, linSamp, (uv - (step * 4))).rgb * 0.02853));
  return vec4f(acc, 1);
}
