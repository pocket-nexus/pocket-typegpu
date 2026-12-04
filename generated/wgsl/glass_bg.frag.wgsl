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
  let t = bgU.time;
  let p = vec2f((((uv.x - 0.5)) * bgU.aspect), (0.5 - uv.y));
  if ((bgU.bgMode < 0.5)) {
    let bandCoord = (((p.x * 0.72) + (p.y * 0.68)) + (sin((t * 0.25)) * 0.06));
    let bandIdx = fract(((bandCoord * 1.45) + 0.5));
    var col = vec3f(0.14, 0.07, 0.22);
    if ((bandIdx < 0.22)) {
      col = vec3f(0.46, 0.12, 0.42);
    } else if ((bandIdx < 0.44)) {
      col = vec3f(0.12, 0.22, 0.46);
    } else if ((bandIdx < 0.66)) {
      col = vec3f(0.92, 0.42, 0.16);
    } else if ((bandIdx < 0.84)) {
      col = vec3f(0.1, 0.58, 0.64);
    } else {
      col = vec3f(0.95, 0.88, 0.76);
    }
    let g = (vec2f((p.x + p.y), (p.x - p.y)) * 7.5);
    let gf = abs((fract((g + vec2f(0.5))) - vec2f(0.5)));
    let grid = max((1 - smoothstep(0.02, 0.045, gf.x)), (1 - smoothstep(0.02, 0.045, gf.y)));
    col = mix(col, vec3f(0.98, 0.96, 1), (grid * 0.38));
    let c1 = vec2f((-0.34 + (cos((t * 0.4)) * 0.05)), (0.12 + (sin((t * 0.5)) * 0.04)));
    let c2 = vec2f((0.32 + (sin((t * 0.35)) * 0.05)), (-0.1 + (cos((t * 0.45)) * 0.04)));
    let c3 = vec2f(0.02, (0.04 + (sin((t * 0.6)) * 0.05)));
    let d1 = length((p - c1));
    let d2 = length((p - c2));
    let d3 = length((p - c3));
    let orb1 = ((vec3f(0.68, 0.1, 0.56) * ((1.25 - (d1 * 2.2)))) + (vec3f(1, 0.85, 0.95) * exp((-length(((p - c1) - vec2f(-0.05, 0.05))) * 18))));
    let orb2 = ((vec3f(0.08, 0.82, 0.92) * ((1.25 - (d2 * 2.2)))) + (vec3f(0.95, 1, 1) * exp((-length(((p - c2) - vec2f(-0.05, 0.05))) * 18))));
    let orb3 = ((vec3f(1, 0.72, 0.12) * ((1.25 - (d3 * 2.4)))) + (vec3f(1, 0.98, 0.85) * exp((-length(((p - c3) - vec2f(-0.04, 0.04))) * 20))));
    col = mix(col, clamp(orb1, vec3f(0), vec3f(1)), (1 - smoothstep(0.165, 0.175, d1)));
    col = mix(col, clamp(orb2, vec3f(0), vec3f(1)), (1 - smoothstep(0.155, 0.165, d2)));
    col = mix(col, clamp(orb3, vec3f(0), vec3f(1)), (1 - smoothstep(0.125, 0.135, d3)));
    let ring = (1 - smoothstep(0.006, 0.014, abs((d3 - 0.18))));
    col = mix(col, vec3f(0.05, 0.04, 0.1), (ring * 0.85));
    return vec4f(clamp(col, vec3f(0), vec3f(1)), 1);
  }
  if ((bgU.bgMode < 1.5)) {
    let cg = floor((((p + vec2f((t * 0.04), 0))) * 10));
    let chk = (fract((((cg.x + cg.y)) * 0.5)) * 2);
    var col = mix(vec3f(0.08, 0.1, 0.18), vec3f(0.92, 0.94, 0.98), chk);
    let dBoxL = sdRoundedBox2d((p - vec2f(-0.42, 0)), vec2f(0.18, 0.24), 0.03);
    let dBoxR = sdRoundedBox2d((p - vec2f(0.42, 0)), vec2f(0.18, 0.24), 0.03);
    let dMid = sdCircle(p, 0.22);
    col = mix(col, vec3f(0.98, 0.22, 0.36), (1 - smoothstep(-0.005, 0.005, dBoxL)));
    col = mix(col, vec3f(0.1, 0.78, 0.98), (1 - smoothstep(-0.005, 0.005, dBoxR)));
    col = mix(col, vec3f(1, 0.8, 0.14), (1 - smoothstep(-0.005, 0.005, dMid)));
    let bull = (1 - smoothstep(0.008, 0.016, abs((fract((length(p) * 9)) - 0.5))));
    col = mix(col, vec3f(0.06, 0.06, 0.12), (bull * 0.65));
    return vec4f(col, 1);
  }
  let ySky = clamp((0.5 - p.y), 0, 1);
  var col = mix(vec3f(0.12, 0.04, 0.28), vec3f(1, 0.34, 0.42), ySky);
  let dSun = length((p - vec2f(0, 0.1)));
  let sunStripe = step(0.22, fract(((p.y * 24) - (t * 0.3))));
  let sunCol = mix(vec3f(1, 0.28, 0.48), vec3f(1, 0.9, 0.24), clamp((((p.y + 0.12)) * 3), 0, 1));
  col = mix(col, sunCol, (((1 - smoothstep(0.22, 0.23, dSun))) * sunStripe));
  if ((p.y < -0.02)) {
    let z = (0.28 / max(0.03, -p.y));
    let gx = (p.x * z);
    let gz = (z + (t * 0.8));
    let fg = abs((fract(((vec2f(gx, gz) * 1.4) + vec2f(0.5))) - vec2f(0.5)));
    let gl = max((1 - smoothstep(0.02, 0.06, fg.x)), (1 - smoothstep(0.02, 0.06, fg.y)));
    let floorC = (vec3f(0.05, 0.03, 0.14) + (vec3f(0.14, 0.92, 1) * ((gl * 0.92))));
    col = mix(vec3f(0.95, 0.24, 0.72), floorC, smoothstep(-0.02, -0.06, p.y));
  }
  return vec4f(clamp(col, vec3f(0), vec3f(1)), 1);
}
