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
  let t = sceneU.time;
  let p = vec2f((((uv.x - 0.5)) * sceneU.aspect), (0.5 - uv.y));
  if ((sceneU.sceneMode < 0.5)) {
    return vec4f(renderNeonScene(p, t), 1);
  }
  if ((sceneU.sceneMode < 1.5)) {
    let cg = floor((((p + vec2f((t * 0.08), 0))) * 12));
    let chk = (fract((((cg.x + cg.y)) * 0.5)) * 2);
    var col = mix(vec3f(0.07, 0.09, 0.15), vec3f(0.88, 0.91, 0.96), chk);
    col = mix(col, vec3f(0.98, 0.24, 0.32), (1 - smoothstep(-0.004, 0.004, max((abs((p.x + 0.38)) - 0.17), (abs(p.y) - 0.17)))));
    col = mix(col, vec3f(0.14, 0.78, 0.98), (1 - smoothstep(-0.004, 0.004, max((abs((p.x - 0.38)) - 0.17), (abs(p.y) - 0.17)))));
    col = mix(col, vec3f(1, 0.82, 0.12), (1 - smoothstep(-0.004, 0.004, (length(p) - 0.21))));
    col = mix(col, vec3f(0.05, 0.06, 0.1), (1 - smoothstep(0.005, 0.012, abs((length(p) - 0.27)))));
    return vec4f(col, 1);
  }
  let bx = fract((uv.x + (t * 0.03)));
  var bar = vec3f(0.95, 0.95, 0.95);
  if ((bx < 0.143)) {
    bar = vec3f(0.95, 0.95, 0.95);
  } else if ((bx < 0.286)) {
    bar = vec3f(0.96, 0.86, 0.12);
  } else if ((bx < 0.429)) {
    bar = vec3f(0.1, 0.88, 0.92);
  } else if ((bx < 0.571)) {
    bar = vec3f(0.16, 0.86, 0.28);
  } else if ((bx < 0.714)) {
    bar = vec3f(0.92, 0.18, 0.84);
  } else if ((bx < 0.857)) {
    bar = vec3f(0.95, 0.18, 0.22);
  } else {
    bar = vec3f(0.16, 0.3, 0.96);
  }
  let bull = (1 - smoothstep(0.006, 0.013, abs((fract((length(p) * 8)) - 0.5))));
  let cross = max((1 - smoothstep(0.003, 0.008, abs(p.x))), (1 - smoothstep(0.003, 0.008, abs(p.y))));
  let col = mix((bar * 0.88), vec3f(0.04, 0.05, 0.08), clamp(((bull * 0.75) + (cross * 0.65)), 0, 1));
  return vec4f(col, 1);
}
