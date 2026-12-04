struct StencilVpUniforms {
  rotMat: mat2x2f,
  scaleAspect: vec2f,
  offset: vec2f,
};

struct StencilFpUniforms {
  time: f32,
  aspect: f32,
  passMode: f32,
  invert: f32,
};

@group(0) @binding(1) var<uniform> fpUniforms: StencilFpUniforms;

@fragment
fn main(@location(0) uv: vec2f, @location(1) screenPos: vec2f) -> @location(0) vec4f {
  let t = fpUniforms.time;
  let mode = fpUniforms.passMode;
  let p = vec2f((screenPos.x * fpUniforms.aspect), (screenPos.y + 0.06));
  let r = length(p);
  var outCol = vec3f(0.35, 0.92, 1);
  if ((mode < 0.5)) {
    let w1 = sin(((((r * 16) - (t * 3.6)) + (sin(((p.x * 5) + t)) * 0.9)) + (cos(((p.y * 5) - t)) * 0.9)));
    let rings = smoothstep(-0.2, 0.35, w1);
    let phase = ((((r * 2.4) + (p.x * 1.4)) - (p.y * 1.1)) - (t * 1.1));
    let rainbow = vec3f((0.55 + (0.45 * cos(phase))), (0.55 + (0.45 * cos((phase + 2.094)))), (0.55 + (0.45 * cos((phase + 4.188)))));
    let uvCol = vec3f(((uv.x * 0.95) + 0.05), ((uv.y * 0.85) + 0.1), (0.95 - (0.5 * uv.x)));
    outCol = (mix((uvCol * 0.45), rainbow, (0.35 + (0.65 * rings))) + vec3f((exp((-r * 2.4)) * 0.32)));
  } else if ((mode < 1.5)) {
    let gp = abs((fract(((p * 4.5) + vec2f(0.5))) - vec2f(0.5)));
    let gridLine = (1 - smoothstep(0.015, 0.045, min(gp.x, gp.y)));
    let diag = (0.5 + (0.5 * sin(((((p.x + p.y)) * 14) - (t * 1.5)))));
    let bg = (vec3f(0.035, 0.055, 0.115) + (vec3f(0.02, 0.04, 0.075) * diag));
    let vign = clamp((1.15 - (r * 0.3)), 0.48, 1);
    outCol = (((bg + (vec3f(0.14, 0.34, 0.56) * ((gridLine * 0.58))))) * vign);
  } else {
    let pulse = (0.8 + (0.2 * sin((t * 4))));
    outCol = (vec3f(0.35, 0.94, 1) * pulse);
  }
  return vec4f(clamp(outCol, vec3f(0), vec3f(1)), 1);
}
