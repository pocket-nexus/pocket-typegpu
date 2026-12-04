struct Params {
  separationDistance: f32,
  separationStrength: f32,
  alignmentDistance: f32,
  alignmentStrength: f32,
  cohesionDistance: f32,
  cohesionStrength: f32,
  triangleSize: f32,
  count: f32,
};

struct TriangleData {
  position: vec2f,
  velocity: vec2f,
};

struct RenderUniforms {
  colorPalette: vec4f,
  aspect: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

@group(0) @binding(0) var<uniform> params: Params;

@group(0) @binding(1) var<storage, read> currentPos: array<TriangleData>;

@group(0) @binding(2) var<storage, read_write> nextPos: array<TriangleData>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let index = gid.x;
  let total = arrayLength(currentPos);
  if ((index >= total)) {
    return;
  }
  var selfData = currentPos[index];
  var separation = vec2f(0, 0);
  var alignment = vec2f(0, 0);
  var cohesion = vec2f(0, 0);
  var alignmentCount: u32 = 0u;
  var cohesionCount: u32 = 0u;
  for (var i: u32 = 0u; (i < total); i++) {
    let other = currentPos[i];
    let dist = distance(selfData.position, other.position);
    if ((dist < params.separationDistance)) {
      separation += (selfData.position - other.position);
    }
    if ((dist < params.alignmentDistance)) {
      alignment += other.velocity;
      alignmentCount++;
    }
    if ((dist < params.cohesionDistance)) {
      cohesion += other.position;
      cohesionCount++;
    }
  }
  if ((alignmentCount > 0u)) {
    alignment /= f32(alignmentCount);
  }
  if ((cohesionCount > 0u)) {
    cohesion /= f32(cohesionCount);
    cohesion -= selfData.position;
  }
  let velDelta = (((separation * params.separationStrength) + (alignment * params.alignmentStrength)) + (cohesion * params.cohesionStrength));
  selfData.velocity += velDelta;
  let speed = clamp(length(selfData.velocity), 0.001, 0.012);
  selfData.velocity = (normalize(selfData.velocity) * speed);
  selfData.position += selfData.velocity;
  let domain = (((1 + params.triangleSize)) * 2);
  selfData.position = (((fract(((selfData.position / domain) + 0.5)) - 0.5)) * domain);
  nextPos[index] = selfData;
}
