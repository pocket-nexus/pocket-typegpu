struct JfaStepUniforms {
  stepUv: f32,
  aspect: f32,
  pad0: f32,
  pad1: f32,
};

struct JfaDisplayUniforms {
  aspect: f32,
  time: f32,
  viewMode: f32,
  texelSize: f32,
};

@group(0) @binding(0) var<uniform> stepU: JfaStepUniforms;

@group(0) @binding(1) var<uniform> dispU: JfaDisplayUniforms;

@group(0) @binding(2) var jfaTex: texture_2d<f32>;

@group(0) @binding(3) var nearSamp: sampler;

fn seedPalette(id: f32) -> vec3f {
  let a = vec3f(0.5, 0.42, 0.64);
  let b = vec3f(0.46, 0.38, 0.36);
  let c = vec3f(1, 1, 0.85);
  let ph = vec3f(0.05, 0.32, 0.58);
  return clamp((a + (b * cos(((((c * id) + ph)) * 6.2831853)))), vec3f(0.08), vec3f(0.98));
}

@fragment
fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
  let s = textureSample(jfaTex, nearSamp, uv);
  let ts = dispU.texelSize;
  let sR = textureSample(jfaTex, nearSamp, (uv + vec2f(ts, 0)));
  let sL = textureSample(jfaTex, nearSamp, (uv - vec2f(ts, 0)));
  let sU = textureSample(jfaTex, nearSamp, (uv + vec2f(0, ts)));
  let sD = textureSample(jfaTex, nearSamp, (uv - vec2f(0, ts)));
  let diffId = (((abs((s.z - sR.z)) + abs((s.z - sL.z))) + abs((s.z - sU.z))) + abs((s.z - sD.z)));
  let isBorder = smoothstep(0.008, 0.022, diffId);
  let diff = (((uv - s.xy)) * vec2f(dispU.aspect, 1));
  let dist = length(diff);
  let fwDist = max(fwidth(dist), 0.002);
  let ringPhase = abs((fract(((dist * 18) - (dispU.time * 0.45))) - 0.5));
  let contour = (1 - smoothstep(0.03, (0.03 + (fwDist * 22)), ringPhase));
  let isHero = (1 - step(0.035, s.z));
  let dotRadius = mix(0.011, 0.018, isHero);
  let dotMask = (1 - smoothstep((dotRadius - 0.003), (dotRadius + 0.003), dist));
  let dotRing = (1 - smoothstep(0.002, 0.005, abs((dist - ((dotRadius + 0.007))))));
  let baseCell = seedPalette(s.z);
  let shadedCell = (baseCell * ((1.12 - clamp((dist * 1.45), 0, 0.45))));
  var col = shadedCell;
  if ((dispU.viewMode < 0.5)) {
    col = mix(shadedCell, ((shadedCell * 1.38) + vec3f(0.1, 0.14, 0.2)), (contour * 0.36));
    col = mix(col, vec3f(0.06, 0.07, 0.14), (isBorder * 0.82));
  } else if ((dispU.viewMode < 1.5)) {
    col = mix((shadedCell * 1.05), vec3f(0.96, 0.94, 1), (isBorder * 0.72));
  } else {
    let t = clamp((dist * 2.4), 0, 1);
    let sdfCol = mix(mix(vec3f(1, 0.88, 0.22), vec3f(0.92, 0.18, 0.56), clamp((t * 2), 0, 1)), vec3f(0.08, 0.12, 0.36), clamp(((t * 2) - 1), 0, 1));
    col = mix(sdfCol, vec3f(0.98, 0.99, 1), (contour * 0.58));
    col = mix(col, vec3f(0.04, 0.95, 1), (isBorder * 0.45));
  }
  let markerCol = mix(vec3f(0.98, 0.98, 1), vec3f(1, 0.86, 0.16), isHero);
  col = mix(col, vec3f(0.05, 0.06, 0.1), (dotRing * 0.75));
  col = mix(col, markerCol, dotMask);
  return vec4f(clamp(col, vec3f(0), vec3f(1)), 1);
}
