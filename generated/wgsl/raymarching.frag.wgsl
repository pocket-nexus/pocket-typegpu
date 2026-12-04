struct Uniforms {
  time: f32,
  aspect: f32,
  camYaw: f32,
  camPitch: f32,
  s1Off: vec4f,
  s2Off: vec4f,
  rotTrig: vec4f,
};

struct Shape {
  color: vec3f,
  dist: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

fn sdBoxFrame3d(p: vec3f, b: vec3f, e: f32) -> f32 {
  let p1 = (abs(p) - b);
  let q = (abs((p1 + e)) - e);
  let p0 = max(p1, vec3f(0));
  let q0 = max(q, vec3f(0));
  let p2 = (p0 * p0);
  let q2 = (q0 * q0);
  let d1 = (sqrt(((p2.x + q2.y) + q2.z)) + min(max(p1.x, max(q.y, q.z)), 0));
  let d2 = (sqrt(((q2.x + p2.y) + q2.z)) + min(max(q.x, max(p1.y, q.z)), 0));
  let d3 = (sqrt(((q2.x + q2.y) + p2.z)) + min(max(q.x, max(q.y, p1.z)), 0));
  return min(min(d1, d2), d3);
}

fn checkerBoard(uv: vec2f) -> f32 {
  let fuv = floor(uv);
  return (abs((fuv.x + fuv.y)) % 2);
}

fn smoothShapeUnion(a: Shape, b: Shape, k: f32) -> Shape {
  let h = (max((k - abs((a.dist - b.dist))), 0) / k);
  let m = (h * h);
  let dist = (min(a.dist, b.dist) - ((m * k) * 0.25));
  let weight = (m + select(0, (1 - m), (a.dist > b.dist)));
  let color = mix(a.color, b.color, weight);
  return Shape(color, dist);
}

fn rotFrame(lp: vec3f) -> vec3f {
  let rx = vec3f(lp.x, ((lp.y * u.rotTrig.x) - (lp.z * u.rotTrig.y)), ((lp.y * u.rotTrig.y) + (lp.z * u.rotTrig.x)));
  return vec3f(((rx.x * u.rotTrig.z) - (rx.y * u.rotTrig.w)), ((rx.x * u.rotTrig.w) + (rx.y * u.rotTrig.z)), rx.z);
}

fn getMorphingDist(p: vec3f) -> f32 {
  let localP = (p - vec3f(0, 2, 6));
  let bound = (length(localP) - 1.95);
  var dm: f32 = bound;
  if ((bound < 0.25)) {
    let d1 = (length((localP - u.s1Off.xyz)) - 0.5);
    let d2 = (length((localP - u.s2Off.xyz)) - 0.3);
    let d3 = sdBoxFrame3d(rotFrame(localP), vec3f(0.7), 0.1);
    let h12 = (max((0.1 - abs((d1 - d2))), 0) * 10);
    let d12 = (min(d1, d2) - ((h12 * h12) * 0.025));
    let h123 = (max((0.2 - abs((d12 - d3))), 0) * 5);
    dm = (min(d12, d3) - ((h123 * h123) * 0.05));
  }
  return min(dm, p.y);
}

fn getSceneShape(p: vec3f) -> Shape {
  let localP = (p - vec3f(0, 2, 6));
  let sp1 = Shape(vec3f(0.4, 0.5, 1), (length((localP - u.s1Off.xyz)) - 0.5));
  let sp2 = Shape(vec3f(1, 0.8, 0.2), (length((localP - u.s2Off.xyz)) - 0.3));
  let bx = Shape(vec3f(1, 0.3, 0.3), sdBoxFrame3d(rotFrame(localP), vec3f(0.7), 0.1));
  let morph = smoothShapeUnion(smoothShapeUnion(sp1, sp2, 0.1), bx, 0.2);
  let flCol = mix(vec3f(1), vec3f(0.2), checkerBoard((p.xz * 2)));
  return Shape(select(morph.color, flCol, (morph.dist > p.y)), min(morph.dist, p.y));
}

@fragment
fn main(@location(0) inUv: vec2f) -> @location(0) vec4f {
  var uv = ((inUv * 2) - 1);
  uv.x *= u.aspect;
  let cp = cos(u.camPitch);
  let sp = sin(u.camPitch);
  let cy = cos(u.camYaw);
  let sy = sin(u.camYaw);
  let r0 = vec3f(uv.x, ((uv.y * cp) - sp), ((uv.y * sp) + cp));
  let rd = normalize(vec3f(((r0.x * cy) + (r0.z * sy)), r0.y, ((-r0.x * sy) + (r0.z * cy))));
  let ro = vec3f(0, 2, 3);
  var dO: f32 = 0;
  for (var i: f32 = 0; (i < 64); i += 1) {
    let p = (ro + (rd * dO));
    let dS = getMorphingDist(p);
    dO += dS;
    if (((dO > 30) || (dS < 0.002))) {
      break;
    }
  }
  dO = min(dO, 30);
  let p = (ro + (rd * dO));
  let hit = getSceneShape(p);
  let fog = pow(min((dO / 30), 1), 0.7);
  let e = 0.01;
  let nx = (getMorphingDist((p + vec3f(e, 0, 0))) - hit.dist);
  let ny = (getMorphingDist((p + vec3f(0, e, 0))) - hit.dist);
  let nz = (getMorphingDist((p + vec3f(0, 0, e))) - hit.dist);
  let n = normalize(vec3f(nx, ny, nz));
  let lightPos = vec3f((cos(u.time) * 3), (6 + (sin(u.time) * 3)), 4);
  let toLight = (lightPos - p);
  let shadowMaxT = length(toLight);
  let l = normalize(toLight);
  let diff = max(dot(n, l), 0);
  var shadow: f32 = 1;
  var st: f32 = 0.1;
  for (var j: f32 = 0; (j < 24); j += 1) {
    if ((st >= shadowMaxT)) {
      break;
    }
    let h = getMorphingDist((p + (l * st)));
    if ((h < 0.002)) {
      shadow = 0;
      break;
    }
    shadow = min(shadow, (((16 * h)) / st));
    st += max(h, 0.02);
  }
  let litColor = (hit.color * ((0.22 + (0.85 * diff))));
  let finalColor = mix((litColor * 0.48), litColor, clamp(shadow, 0, 1));
  return mix(vec4f(finalColor, 1), vec4f(0.7, 0.8, 0.9, 1), fog);
}
