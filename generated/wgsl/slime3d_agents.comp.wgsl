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

@group(0) @binding(1) var<storage, read> agentsIn: array<Agent3D>;

@group(0) @binding(2) var<storage, read_write> agentsOut: array<Agent3D>;

@group(0) @binding(3) var<storage, read> volIn: array<f32>;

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

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if ((i >= params.agentCount)) {
    return;
  }
  let n = params.volSize;
  let fn = f32(n);
  let fm = (fn - 1);
  let ag = agentsIn[i];
  var dir = normalize(ag.dir);
  let perp1 = getPerp3D(dir);
  let perp2 = cross(dir, perp1);
  let sAng = sin(params.sensorAngle);
  let sDist = params.sensorDist;
  var wDir = vec3f(0, 0, 0);
  var wSum: f32 = 0;
  for (var k: u32 = 0u; (k < 6u); k++) {
    let theta = (f32(k) * 1.0471975);
    let cone = ((perp1 * cos(theta)) + (perp2 * sin(theta)));
    let sDir = normalize((dir + (cone * sAng)));
    let sPos = (ag.pos + (sDir * sDist));
    let sx = u32(clamp(floor(sPos.x), 0, fm));
    let sy = u32(clamp(floor(sPos.y), 0, fm));
    let sz = u32(clamp(floor(sPos.z), 0, fm));
    let w = volIn[(((((sz * n) + sy)) * n) + sx)];
    wDir = (wDir + (sDir * w));
    wSum = (wSum + w);
  }
  var h = ((i * 747796405u) + (params.seed * 2891336453u));
  h = (((((h >> 13u)) ^ h)) * 277803737u);
  let rx = ((f32((((h >> 4u)) & 1023u)) * ((2 / 1023))) - 1);
  let ry = ((f32((((h >> 14u)) & 1023u)) * ((2 / 1023))) - 1);
  let rz = ((f32((((h >> 22u)) & 1023u)) * ((2 / 1023))) - 1);
  let randDir = normalize((dir + (vec3f(rx, ry, rz) * 0.45)));
  var targetDir = randDir;
  if ((wSum > 0.015)) {
    targetDir = normalize(wDir);
  }
  dir = normalize((dir + (targetDir * ((params.turnSpeed * params.dt)))));
  var pos = (ag.pos + (dir * ((params.moveSpeed * params.dt))));
  let center = vec3f((fn * 0.5), (fn * 0.5), (fn * 0.5));
  let toC = (pos - center);
  let distC = length(toC);
  let maxR = (fn * 0.44);
  if ((distC > maxR)) {
    pos = (center + (toC * ((maxR / distC))));
    dir = normalize(((normalize((center - pos)) * 0.72) + (randDir * 0.28)));
  }
  agentsOut[i] = Agent3D(pos, 0, dir, 0);
  let vx = u32(clamp(floor(pos.x), 0, (fn - 1)));
  let vy = u32(clamp(floor(pos.y), 0, (fn - 1)));
  let vz = u32(clamp(floor(pos.z), 0, (fn - 1)));
  atomicAdd(&depositAtomic[(((((vz * n) + vy)) * n) + vx)], 1u);
}
