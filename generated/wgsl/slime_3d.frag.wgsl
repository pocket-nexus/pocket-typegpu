struct Agent3D {
  pos: vec3f,
  pad0: f32,
  dir: vec3f,
  pad1: f32,
};

struct Slime3DParams {
  volSize: u32,
  agentCount: u32,
  seed: u32,
  pad0: u32,
  dt: f32,
  moveSpeed: f32,
  sensorAngle: f32,
  sensorDist: f32,
  turnSpeed: f32,
  evapRate: f32,
  depositGain: f32,
  diffuseMix: f32,
};

struct RenderUniforms {
  camPos: vec3f,
  aspect: f32,
  camRight: vec3f,
  densityGain: f32,
  camUp: vec3f,
  palette: f32,
  camFwd: vec3f,
  time: f32,
};

@group(0) @binding(6) var<uniform> u: RenderUniforms;

@group(0) @binding(7) var volTex: texture_3d<f32>;

@group(0) @binding(8) var volSamp: sampler;

struct FragmentIn {
  @location(0) uv: vec2f,
};

fn getPerp3D(dir: vec3f) -> vec3f {
  var axis = vec3f(1, 0, 0);
  let ax = abs(dir.x);
  let ay = abs(dir.y);
  let az = abs(dir.z);
  if (((ay <= ax) && (ay <= az))) {
    axis = vec3f(0, 1, 0);
  } else if (((az <= ax) && (az <= ay))) {
    axis = vec3f(0, 0, 1);
  }
  return normalize(cross(dir, axis));
}

@fragment
fn main(input: FragmentIn) -> @location(0) vec4f {
  let uv = input.uv;
  let ndc = ((uv * 2) - vec2f(1, 1));
  let rd = normalize((((u.camFwd * 1.65) + (u.camRight * ((ndc.x * u.aspect)))) + (u.camUp * ndc.y)));
  let vig = clamp((1 - (dot(ndc, ndc) * 0.3)), 0, 1);
  let bg = (mix(vec3f(0.015, 0.024, 0.055), vec3f(0.045, 0.075, 0.14), uv.y) * ((0.65 + (0.45 * vig))));
  let sgn = ((step(vec3f(0), rd) * 2) - vec3f(1));
  let invRd = vec3f((1 / ((rd.x + (sgn.x * 0.0001)))), (1 / ((rd.y + (sgn.y * 0.0001)))), (1 / ((rd.z + (sgn.z * 0.0001)))));
  let t0 = (((vec3f(-0.5) - u.camPos)) * invRd);
  let t1 = (((vec3f(0.5) - u.camPos)) * invRd);
  let tMinV = min(t0, t1);
  let tMaxV = max(t0, t1);
  let tEnter = max(max(tMinV.x, tMinV.y), max(tMinV.z, 0.001));
  let tExit = min(min(tMaxV.x, tMaxV.y), tMaxV.z);
  var accum = vec3f(0, 0, 0);
  var trans = 1;
  if ((tExit > tEnter)) {
    let hitIn = abs((u.camPos + (rd * tEnter)));
    let e1 = smoothstep(0.465, 0.498, min(max(hitIn.x, hitIn.y), min(max(hitIn.y, hitIn.z), max(hitIn.z, hitIn.x))));
    let frameCol = mix(vec3f(0.18, 0.82, 0.95), vec3f(0.95, 0.35, 0.85), u.palette);
    accum = (accum + (frameCol * ((e1 * 0.24))));
    let steps = 32;
    let stepLen = (((tExit - tEnter)) / steps);
    var t = (tEnter + (stepLen * 0.5));
    for (var sIdx: f32 = 0; (sIdx < 32); sIdx = (sIdx + 1)) {
      let p = (u.camPos + (rd * t));
      let uvw = (p + vec3f(0.5, 0.5, 0.5));
      let sample = textureSample(volTex, volSamp, uvw);
      let dens = (sample.a * u.densityGain);
      if ((dens > 0.02)) {
        let a = (1 - exp(((-dens * stepLen) * 6.5)));
        accum = (accum + (sample.rgb * (((a * trans) * 1.45))));
        trans = (trans * ((1 - a)));
        if ((trans < 0.04)) {
          break;
        }
      }
      t = (t + stepLen);
    }
  }
  var col = (accum + (bg * trans));
  col = (((col / ((col + vec3f(0.82))))) * 1.28);
  return vec4f(clamp(col, vec3f(0), vec3f(1)), 1);
}
