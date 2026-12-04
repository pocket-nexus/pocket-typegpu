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

struct VertexIn {
  @builtin(vertex_index) vid: u32,
};

struct VertexOut {
  @builtin(position) pos: vec4f,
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

@vertex
fn main(input: VertexIn) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  let uvs = array<vec2f, 3>(vec2f(0, 0), vec2f(2, 0), vec2f(0, 2));
  return VertexOut(vec4f(positions[input.vid], 0, 1), uvs[input.vid]);
}
