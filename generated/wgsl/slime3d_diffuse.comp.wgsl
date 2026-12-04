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

@group(0) @binding(0) var<uniform> params: Slime3DParams;

@group(0) @binding(3) var<storage, read> volIn: array<f32>;

@group(0) @binding(4) var<storage, read_write> volOut: array<f32>;

@group(0) @binding(5) var<storage, read_write> depositAtomic: array<atomic<u32>>;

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

@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let n = params.volSize;
  let x = gid.x;
  let y = gid.y;
  let z = gid.z;
  if ((((x >= n) || (y >= n)) || (z >= n))) {
    return;
  }
  let idx = (((((z * n) + y)) * n) + x);
  let xm = select(0u, (x - 1u), (x > 0u));
  let xp = select((n - 1u), (x + 1u), ((x + 1u) < n));
  let ym = select(0u, (y - 1u), (y > 0u));
  let yp = select((n - 1u), (y + 1u), ((y + 1u) < n));
  let zm = select(0u, (z - 1u), (z > 0u));
  let zp = select((n - 1u), (z + 1u), ((z + 1u) < n));
  let cur = volIn[idx];
  let nSum = (((((volIn[(((((z * n) + y)) * n) + xm)] + volIn[(((((z * n) + y)) * n) + xp)]) + volIn[(((((z * n) + ym)) * n) + x)]) + volIn[(((((z * n) + yp)) * n) + x)]) + volIn[(((((zm * n) + y)) * n) + x)]) + volIn[(((((zp * n) + y)) * n) + x)]);
  let diffused = mix(cur, (nSum * 0.1666667), params.diffuseMix);
  let dep = atomicExchange(&depositAtomic[idx], 0u);
  let nextVal = clamp(((diffused * params.evapRate) + (f32(dep) * params.depositGain)), 0, 1);
  volOut[idx] = nextVal;
}
