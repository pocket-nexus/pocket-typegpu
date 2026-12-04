struct CloudUniforms {
  time: f32,
  aspect: f32,
  sunElev: f32,
  densityScale: f32,
  camYaw: f32,
  camPitch: f32,
  pad0: f32,
  pad1: f32,
};

@group(0) @binding(0) var<uniform> u: CloudUniforms;

fn cloudField(p: vec3f, t: f32) -> f32 {
  let q = ((p * 0.65) + vec3f(0, 0, (t * 0.55)));
  let w1 = (sin(((q.x * 1.3) + cos((q.z * 1.1)))) * cos(((q.y * 1.6) + sin((q.x * 0.9)))));
  let q2 = ((q * 2.15) + vec3f(1.7, -0.9, (t * 0.35)));
  let w2 = (sin((q2.x + cos(((q2.y * 1.2) + q2.z)))) * 0.5);
  let q3 = ((q * 4.3) - vec3f(0.6, 1.4, (-t * 0.25)));
  let w3 = (cos(((q3.x + (q3.z * 1.3)) + sin(q3.y))) * 0.25);
  let fbm = (((((w1 + w2) + w3)) * 0.42) + 0.52);
  let h = abs((p.y + 0.35));
  let slab = clamp((1 - (h * 0.68)), 0, 1);
  return (max(((fbm * slab) - 0.34), 0) * u.densityScale);
}

@fragment
fn main(@location(0) inUv: vec2f) -> @location(0) vec4f {
  var uv = ((inUv * 2) - 1);
  uv.x *= u.aspect;
  let cy = cos(u.camYaw);
  let sy = sin(u.camYaw);
  let cp = cos(u.camPitch);
  let sp = sin(u.camPitch);
  let r0 = vec3f(uv.x, ((uv.y * cp) - sp), ((uv.y * sp) + cp));
  let rd = normalize(vec3f(((r0.x * cy) + (r0.z * sy)), r0.y, ((-r0.x * sy) + (r0.z * cy))));
  let sunDir = normalize(vec3f(0.42, u.sunElev, 0.82));
  let sunAmt = max(dot(rd, sunDir), 0);
  let horizon = vec3f(0.95, 0.66, 0.45);
  let zenith = vec3f(0.08, 0.24, 0.62);
  var sky = mix(horizon, zenith, pow(clamp(((rd.y * 0.95) + 0.12), 0, 1), 0.55));
  sky += ((vec3f(1, 0.68, 0.32) * pow(sunAmt, 8)) * 0.65);
  sky += ((vec3f(1, 0.96, 0.84) * pow(sunAmt, 96)) * 1.6);
  let ro = vec3f((sin((u.time * 0.35)) * 0.6), (0.55 + (cos((u.time * 0.4)) * 0.12)), 0);
  var sumCol: vec3f = vec3f(0);
  var trans: f32 = 1;
  var dist: f32 = 0.8;
  for (var i: f32 = 0; (i < 26); i += 1) {
    if ((trans < 0.04)) {
      break;
    }
    let p = (ro + (rd * dist));
    let dens = cloudField(p, u.time);
    if ((dens > 0.01)) {
      let shadowDens = cloudField((p + (sunDir * 0.55)), u.time);
      let lit = exp((-shadowDens * 3.4));
      let brightCol = (vec3f(1, 0.94, 0.84) * ((0.85 + (0.65 * pow(sunAmt, 4)))));
      let darkCol = vec3f(0.2, 0.28, 0.48);
      let sampleCol = mix(darkCol, brightCol, clamp(lit, 0, 1));
      let alpha = (1 - exp((-dens * 0.72)));
      sumCol += ((sampleCol * alpha) * trans);
      trans *= (1 - alpha);
    }
    dist += 0.36;
  }
  let finalCol = (sumCol + (sky * trans));
  let mapped = ((finalCol / ((finalCol + vec3f(0.28)))) * 1.18);
  return vec4f(clamp(mapped, vec3f(0), vec3f(1)), 1);
}
