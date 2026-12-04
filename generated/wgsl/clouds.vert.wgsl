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

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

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

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  let uvs = array<vec2f, 3>(vec2f(0, 0), vec2f(2, 0), vec2f(0, 2));
  return VertexOut(vec4f(positions[vid], 0, 1), uvs[vid]);
}
