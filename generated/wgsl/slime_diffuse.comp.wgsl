struct SlimeParams {
  gridSize: u32,
  agentCount: u32,
  moveSpeed: f32,
  sensorAngle: f32,
  sensorDist: f32,
  turnSpeed: f32,
  evaporation: f32,
  seed: u32,
};

struct RenderUniforms {
  aspect: f32,
  paletteMode: f32,
  glowBoost: f32,
  pad0: f32,
};

@group(0) @binding(0) var<uniform> params: SlimeParams;

@group(0) @binding(1) var<storage, read> trailIn: array<u32>;

@group(0) @binding(2) var<storage, read_write> trailOut: array<u32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let size = params.gridSize;
  let x = gid.x;
  let y = gid.y;
  if (((x >= size) || (y >= size))) {
    return;
  }
  let xm = ((((x + size) - 1u)) % size);
  let xp = (((x + 1u)) % size);
  let ym = ((((y + size) - 1u)) % size);
  let yp = (((y + 1u)) % size);
  let s0 = ((trailIn[((ym * size) + xm)] + trailIn[((ym * size) + x)]) + trailIn[((ym * size) + xp)]);
  let s1 = ((trailIn[((y * size) + xm)] + (trailIn[((y * size) + x)] * 2u)) + trailIn[((y * size) + xp)]);
  let s2 = ((trailIn[((yp * size) + xm)] + trailIn[((yp * size) + x)]) + trailIn[((yp * size) + xp)]);
  let blurred = (f32(((s0 + s1) + s2)) * 0.1);
  let decayed = max(((blurred * params.evaporation) - 0.65), 0);
  trailOut[((y * size) + x)] = u32(min(decayed, 255));
}
