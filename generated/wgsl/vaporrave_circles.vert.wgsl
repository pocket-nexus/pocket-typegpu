struct Uniforms {
  floorAngle: f32,
  sphereAngle: f32,
  glowIntensity: f32,
  aspect: f32,
  sphereColor: vec4f,
};

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

fn floorCircles(uv: vec2f, angle: f32) -> vec3f {
  let c = cos(angle);
  let s = sin(angle);
  let centered = vec2f(uv.x, (uv.y - 12));
  let uvRot = vec2f(((centered.x * c) - (centered.y * s)), ((centered.x * s) + (centered.y * c)));
  let uvN = fract((uvRot / 1.2));
  let d2 = (vec2f(0.5, 0.5) - uvN);
  let distO = sqrt(((d2.x * d2.x) + (d2.y * d2.y)));
  return mix(vec3f(0), vec3f(0.92, 0.21, 0.96), exp((-5 * distO)));
}

fn floorGrid(uv: vec2f, angle: f32) -> vec3f {
  let uvN = fract((vec2f(uv.x, (uv.y + angle)) / 1.2));
  let diff = abs((vec2f(0.5, 0.5) - uvN));
  let d2 = (diff * diff);
  let d4 = (d2 * d2);
  let sdf = (pow(max((d4.x + d4.y), 0.0001), 0.25) - 0.5);
  return mix(vec3f(0), vec3f(0.92, 0.21, 0.96), exp((7 * sdf)));
}

fn sphereWaveNoise(p: vec3f, t: f32) -> f32 {
  let q = ((p * 1.15) + vec3f((t * 0.6), (-t * 0.45), (t * 0.35)));
  let n1 = sin(((q.x * 1.9) + cos(((q.y * 2.1) + (q.z * 1.7)))));
  let n2 = cos(((q.y * 2.7) - sin(((q.z * 2.3) + (q.x * 1.5)))));
  return ((((n1 * 0.55) + (n2 * 0.45))) * 0.55);
}

fn getSphereDist(p: vec3f, angle: f32) -> f32 {
  let lp = (p - vec3f(0, 6, 12));
  let cz = cos((-angle * 0.3));
  let sz = sin((-angle * 0.3));
  let rz = vec3f(((lp.x * cz) - (lp.y * sz)), ((lp.x * sz) + (lp.y * cz)), lp.z);
  let cx = cos((-angle * 0.7));
  let sx = sin((-angle * 0.7));
  let rp = vec3f(rz.x, ((rz.y * cx) - (rz.z * sx)), ((rz.y * sx) + (rz.z * cx)));
  let radius = (3 + (sin(angle) * 0.85));
  let rawDist = (length(rp) - radius);
  var n: f32 = 0;
  if ((rawDist < 1.2)) {
    n = sphereWaveNoise(rp, angle);
  }
  return (rawDist + n);
}

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  let uvs = array<vec2f, 3>(vec2f(0, 0), vec2f(2, 0), vec2f(0, 2));
  return VertexOut(vec4f(positions[vid], 0, 1), uvs[vid]);
}
