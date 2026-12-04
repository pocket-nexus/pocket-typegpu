struct PhongUniforms {
  time: f32,
  aspect: f32,
  ambient: f32,
  diffuse: f32,
  specular: f32,
  shininess: f32,
  camYaw: f32,
  camPitch: f32,
  rotTrig: vec4f,
};

@group(0) @binding(0) var<uniform> u: PhongUniforms;

fn sdTorus(p: vec3f, rMajor: f32, rMinor: f32) -> f32 {
  let q = vec2f((length(p.xz) - rMajor), p.y);
  return (length(q) - rMinor);
}

fn rotObj(p: vec3f) -> vec3f {
  let rx = vec3f(p.x, ((p.y * u.rotTrig.x) - (p.z * u.rotTrig.y)), ((p.y * u.rotTrig.y) + (p.z * u.rotTrig.x)));
  return vec3f(((rx.x * u.rotTrig.z) + (rx.z * u.rotTrig.w)), rx.y, ((-rx.x * u.rotTrig.w) + (rx.z * u.rotTrig.z)));
}

fn sceneDist(p: vec3f) -> f32 {
  let lp = (p - vec3f(0, 0.15, 0));
  let dTor = sdTorus(rotObj(lp), 0.92, 0.31);
  let dSph = (length(lp) - 0.44);
  return min(dTor, dSph);
}

fn sceneNormal(p: vec3f) -> vec3f {
  let e = 0.005;
  let c = sceneDist(p);
  return normalize(vec3f((sceneDist((p + vec3f(e, 0, 0))) - c), (sceneDist((p + vec3f(0, e, 0))) - c), (sceneDist((p + vec3f(0, 0, e))) - c)));
}

@fragment
fn main(@location(0) inUv: vec2f) -> @location(0) vec4f {
  var uv = ((inUv * 2) - 1);
  uv.x *= u.aspect;
  let ro = vec3f((sin(u.camYaw) * 3.1), (0.95 + (u.camPitch * 1.1)), (cos(u.camYaw) * 3.1));
  let fwd = normalize((vec3f(0, 0.12, 0) - ro));
  let right = normalize(cross(fwd, vec3f(0, 1, 0)));
  let up = cross(right, fwd);
  let rd = normalize((((fwd * 1.75) + (right * uv.x)) + (up * uv.y)));
  let bg = mix(vec3f(0.05, 0.07, 0.12), vec3f(0.14, 0.19, 0.3), clamp(inUv.y, 0, 1));
  var t: f32 = 0;
  var hit: f32 = 0;
  for (var i: f32 = 0; (i < 40); i += 1) {
    let p = (ro + (rd * t));
    let dS = sceneDist(p);
    if ((dS < 0.004)) {
      hit = 1;
      break;
    }
    t += dS;
    if ((t > 10)) {
      break;
    }
  }
  var outCol: vec3f = bg;
  if ((hit > 0.5)) {
    let p = (ro + (rd * t));
    let n = sceneNormal(p);
    let v = -rd;
    let lp = (p - vec3f(0, 0.15, 0));
    let isSphere = step((length(lp) - 0.45), 0.01);
    let albedo = mix(vec3f(0.24, 0.56, 0.96), vec3f(0.98, 0.54, 0.18), isSphere);
    let l1 = normalize(vec3f((cos((u.time * 0.8)) * 3), 2.6, (sin((u.time * 0.8)) * 3)));
    let l2 = normalize(vec3f(-2.5, 1.4, -2));
    let diff1 = max(dot(n, l1), 0);
    let diff2 = max(dot(n, l2), 0);
    let r1 = reflect(-l1, n);
    let spec1 = pow(max(dot(r1, v), 0), u.shininess);
    let r2 = reflect(-l2, n);
    let spec2 = pow(max(dot(r2, v), 0), (u.shininess * 0.6));
    let ambCol = (albedo * u.ambient);
    let diffCol = ((albedo * (((diff1 * vec3f(1, 0.94, 0.86)) + (diff2 * vec3f(0.35, 0.55, 0.95))))) * u.diffuse);
    let specCol = ((((vec3f(1, 0.97, 0.92) * spec1) + ((vec3f(0.55, 0.78, 1) * spec2) * 0.55))) * u.specular);
    let rim = (pow((1 - max(dot(n, v), 0)), 3) * 0.25);
    outCol = clamp((((ambCol + diffCol) + specCol) + vec3f(rim)), vec3f(0), vec3f(1));
  } else if ((rd.y < -0.001)) {
    let ft = (((-1.15 - ro.y)) / rd.y);
    if (((ft > 0) && (ft < 18))) {
      let fp = (ro + (rd * ft));
      let g = abs((fract((fp.xz * 1.2)) - 0.5));
      let line = smoothstep(0.04, 0, min(g.x, g.y));
      let floorCol = mix(vec3f(0.06, 0.08, 0.14), vec3f(0.22, 0.34, 0.55), (line * 0.6));
      let fog = smoothstep(2.5, 14, ft);
      outCol = mix(floorCol, bg, fog);
    }
  }
  return vec4f(outCol, 1);
}
