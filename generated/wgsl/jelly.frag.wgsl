struct JellyUniforms {
  aspect: f32,
  sliderX: f32,
  tilt: f32,
  squash: f32,
  jellyColor: vec4f,
  time: f32,
  camYaw: f32,
  camPitch: f32,
  pad0: f32,
};

@group(0) @binding(0) var<uniform> u: JellyUniforms;

fn sdRoundBox(p: vec3f, b: vec3f, r: f32) -> f32 {
  let q = (abs(p) - b);
  return ((length(max(q, vec3f(0))) + min(max(q.x, max(q.y, q.z)), 0)) - r);
}

fn sdCapsuleX(p: vec3f, halfLen: f32, r: f32) -> f32 {
  let cx = clamp(p.x, -halfLen, halfLen);
  return (length(vec3f((p.x - cx), p.y, p.z)) - r);
}

fn sdJelly(p: vec3f) -> f32 {
  let center = (((-1.02 + u.sliderX)) * 0.5);
  let halfW = max((((u.sliderX + 1.02)) * 0.5), 0.16);
  var q = (p - vec3f(center, 0.22, 0));
  let h = clamp((((q.y + 0.22)) * 2), 0, 1);
  q.x -= (((u.tilt * h) * h) * 0.34);
  q.y *= (1 - (u.squash * 0.24));
  q.z *= (1 + (u.squash * 0.16));
  return (sdRoundBox(q, vec3f(halfW, 0.145, 0.21), 0.11) * 0.85);
}

fn sdTrack(p: vec3f) -> f32 {
  let plane = p.y;
  let groove = -sdCapsuleX((p - vec3f(0, 0.06, 0)), 1.05, 0.28);
  return max(plane, groove);
}

fn jellyNormal(p: vec3f) -> vec3f {
  let e = 0.006;
  let c = sdJelly(p);
  return normalize(vec3f((sdJelly((p + vec3f(e, 0, 0))) - c), (sdJelly((p + vec3f(0, e, 0))) - c), (sdJelly((p + vec3f(0, 0, e))) - c)));
}

fn studioFloorColor(p: vec3f, lightDir: vec3f) -> vec3f {
  let grooveD = sdCapsuleX(vec3f(p.x, 0, p.z), 1.05, 0.28);
  let inGroove = (1 - smoothstep(-0.02, 0.02, grooveD));
  let baseFloor = mix(vec3f(0.91, 0.92, 0.95), vec3f(0.76, 0.78, 0.84), inGroove);
  let tickBand = (smoothstep(0.45, 0.41, abs(p.z)) * smoothstep(0.32, 0.35, abs(p.z)));
  let tickLine = smoothstep(0.08, 0.02, abs((fract(((p.x * 2.5) + 0.5)) - 0.5)));
  let ticks = ((tickBand * tickLine) * step(abs(p.x), 1.15));
  let albedo = mix(baseFloor, vec3f(0.55, 0.58, 0.65), (ticks * 0.55));
  let center = (((-1.02 + u.sliderX)) * 0.5);
  let halfW = max((((u.sliderX + 1.02)) * 0.5), 0.16);
  let sp = (p + (lightDir * 0.28));
  let shD = sdCapsuleX(vec3f((sp.x - center), 0, sp.z), halfW, 0.26);
  let shFactor = smoothstep(-0.06, 0.26, shD);
  let tintShadow = mix(((u.jellyColor.xyz * 0.72) + vec3f(0.22)), vec3f(1), shFactor);
  let aoD = sdCapsuleX(vec3f((p.x - center), 0, p.z), halfW, 0.24);
  let ao = mix(0.66, 1, smoothstep(-0.04, 0.24, aoD));
  return ((albedo * tintShadow) * ao);
}

@fragment
fn main(@location(0) inUv: vec2f) -> @location(0) vec4f {
  var uv = ((inUv * 2) - 1);
  uv.x *= u.aspect;
  let ro = vec3f((sin(u.camYaw) * 2.5), (1.85 + (u.camPitch * 0.8)), (cos(u.camYaw) * 2.5));
  let fwd = normalize((vec3f(0, 0.12, 0) - ro));
  let right = normalize(cross(fwd, vec3f(0, 1, 0)));
  let up = cross(right, fwd);
  let rd = normalize((((fwd * 1.65) + (right * uv.x)) + (up * uv.y)));
  let lightDir = normalize(vec3f(-0.45, 0.85, 0.55));
  let bgCol = mix(vec3f(0.84, 0.87, 0.93), vec3f(0.95, 0.96, 0.98), clamp(inUv.y, 0, 1));
  var floorT: f32 = 25;
  if ((rd.y < -0.001)) {
    floorT = min((-ro.y / rd.y), 25);
  }
  var t: f32 = 0;
  var hitJelly: f32 = 0;
  for (var i: f32 = 0; (i < 36); i += 1) {
    let p = (ro + (rd * t));
    let dj = sdJelly(p);
    if ((dj < 0.004)) {
      hitJelly = 1;
      break;
    }
    t += dj;
    if (((t > floorT) || (t > 8))) {
      break;
    }
  }
  var outCol: vec3f = bgCol;
  if ((hitJelly > 0.5)) {
    let p = (ro + (rd * t));
    let n = jellyNormal(p);
    let ndv = max(dot(n, -rd), 0);
    let fresnel = (0.04 + (0.96 * pow((1 - ndv), 4)));
    let refrDir = normalize((rd - (n * 0.28)));
    var refrFloorT: f32 = 2;
    if ((refrDir.y < -0.001)) {
      refrFloorT = clamp((-p.y / refrDir.y), 0.05, 3);
    }
    let behindFloor = studioFloorColor((p + (refrDir * refrFloorT)), lightDir);
    let thickness = clamp((0.45 + (((1 - ndv)) * 0.95)), 0.25, 1.6);
    let absorb = (vec3f(1) - (u.jellyColor.xyz * 0.82));
    let transmittance = exp(((-absorb * thickness) * 2.2));
    let scatter = (u.jellyColor.xyz * ((0.28 + (0.52 * max(dot(n, lightDir), 0)))));
    let bodyCol = ((behindFloor * transmittance) + (scatter * ((1 - (transmittance * 0.55)))));
    let refl = reflect(rd, n);
    let skyRefl = mix(vec3f(0.82, 0.86, 0.95), vec3f(1, 1, 1), smoothstep(0.1, 0.7, refl.y));
    let halfV = normalize((lightDir - rd));
    let spec = (pow(max(dot(n, halfV), 0), 48) * 1.15);
    outCol = clamp((mix(bodyCol, skyRefl, (fresnel * 0.72)) + vec3f(spec)), vec3f(0), vec3f(1));
  } else if ((floorT < 24.5)) {
    let fp = (ro + (rd * floorT));
    let fc = studioFloorColor(fp, lightDir);
    let fog = smoothstep(5, 18, floorT);
    outCol = mix(fc, bgCol, fog);
  }
  return vec4f(outCol, 1);
}
