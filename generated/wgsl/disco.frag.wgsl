struct FpUniforms {
  time: f32,
  aspect: f32,
  pattern: f32,
  tileOverlay: f32,
  tileScale: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

@group(0) @binding(0) var<uniform> u: FpUniforms;

fn palette(t: f32) -> vec3f {
  let a = vec3f(0.5, 0.59, 0.85);
  let b = vec3f(0.18, 0.42, 0.4);
  let c = vec3f(0.18, 0.48, 0.41);
  let e = vec3f(0.35, 0.13, 0.32);
  let expr = cos((6.28318 * (((c * t) + e))));
  return (a + (b * expr));
}

fn discoTileMask(uv: vec2f, scale: f32) -> f32 {
  let g = (uv * scale);
  let f = abs((fract(g) - 0.5));
  let fw = max(fwidth(g), vec2f(0.002));
  let gx = smoothstep((0.48 - (fw.x * 1.8)), (0.48 + (fw.x * 0.6)), f.x);
  let gy = smoothstep((0.48 - (fw.y * 1.8)), (0.48 + (fw.y * 0.6)), f.y);
  return max(gx, gy);
}

@fragment
fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
  let v = (((uv - 0.5)) * 2);
  let origUv = vec2f((v.x * u.aspect), v.y);
  let origLen = length(origUv);
  let t = u.time;
  var aspectUv = origUv;
  var acc = vec3f(0, 0, 0);
  switch (u.pattern) {
    case 0: {
      let baseAngle = (t * 0.35);
      let ca = cos(baseAngle);
      let sa = sin(baseAngle);
      for (var iter: f32 = 0; (iter < 4); iter++) {
        let rx = ((aspectUv.x * ca) - (aspectUv.y * sa));
        let ry = ((aspectUv.x * sa) + (aspectUv.y * ca));
        aspectUv = (vec2f(rx, ry) * ((1.12 + (iter * 0.05))));
        aspectUv = (fract((aspectUv * ((1.22 + (0.25 * sin(((t * 0.8) + (iter * 0.4)))))))) - 0.5);
        var rl = (length(aspectUv) * exp((-origLen * 1.45)));
        rl = abs((sin(((rl * 7.5) + (t * 1.1))) / 8));
        let aa = max((fwidth(rl) * 1.5), 0.015);
        rl = smoothstep(0, (0.095 + aa), rl);
        let w = (0.048 / ((rl + 0.015)));
        let col = palette(((origLen + (t * 0.7)) + (iter * 0.06)));
        acc += (col * w);
      }
    }
    case 1: {
      aspectUv = ((vec2f(abs((fract((origUv.x * 1.2)) - 0.5)), abs((fract((origUv.y * 1.2)) - 0.5))) * 2) - 1);
      let mLen = length(aspectUv);
      for (var iter: f32 = 0; (iter < 4); iter++) {
        let ang = ((t * ((0.4 + (iter * 0.12)))) + (iter * 0.9));
        let ca = cos(ang);
        let sa = sin(ang);
        aspectUv = (vec2f(((aspectUv.x * ca) - (aspectUv.y * sa)), ((aspectUv.x * sa) + (aspectUv.y * ca))) * ((1.1 + (iter * 0.07))));
        aspectUv = (fract((aspectUv * ((1.25 + (iter * 0.15))))) - 0.5);
        var rl = (length(aspectUv) * exp((-mLen * 1.25)));
        rl = abs((sin(((rl * ((7.2 + (iter * 0.8)))) + (t * 1.15))) / 8));
        rl = smoothstep(0, 0.105, rl);
        let w = (0.055 / ((rl + 0.015)));
        acc += (palette(((mLen + (t * 0.65)) + (iter * 0.05))) * w);
      }
    }
    default: {
      for (var iter: f32 = 0; (iter < 3); iter++) {
        let radius = (length(aspectUv) + 0.001);
        let ang = ((radius * ((6.5 + (iter * 1.8)))) - (t * ((1.4 + (iter * 0.2)))));
        let ca = cos(ang);
        let sa = sin(ang);
        aspectUv = (vec2f(((aspectUv.x * ca) - (aspectUv.y * sa)), ((aspectUv.x * sa) + (aspectUv.y * ca))) * ((-0.85 - (iter * 0.07))));
        aspectUv = (fract(aspectUv) - 0.5);
        var rl = (length(aspectUv) * exp((-origLen * ((0.45 + (iter * 0.1))))));
        rl = abs((sin(((rl * ((6 + iter))) + t)) / 8));
        rl = smoothstep(0, 0.1, rl);
        let w = (0.072 / ((rl + 0.018)));
        acc += (palette(((origLen + (t * 0.85)) + (iter * 0.08))) * w);
      }
    }
  }
  var color = (acc / ((acc + vec3f(1.35))));
  if ((u.tileOverlay > 0.5)) {
    let gridUv = (origUv * u.tileScale);
    let cellId = floor(gridUv);
    let pulse = (0.65 + (0.35 * sin(((t * 2.6) + dot(cellId, vec2f(1.7, 2.3))))));
    let grout = discoTileMask(origUv, u.tileScale);
    let tileTint = palette((dot(cellId, vec2f(0.11, 0.17)) + (t * 0.25)));
    color = mix(((color * ((0.78 + (0.38 * pulse)))) + ((tileTint * 0.14) * pulse)), vec3f(0.04, 0.03, 0.08), (grout * 0.85));
  }
  return vec4f(saturate(color), 1);
}
