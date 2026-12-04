struct FpUniforms {
  time: f32,
  aspect: f32,
  pattern: f32,
  tileOverlay: f32,
  tileScale: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

fn palette(t: f32) -> vec3f {
  let a = vec3f(0.5, 0.59, 0.85);
  let b = vec3f(0.18, 0.42, 0.4);
  let c = vec3f(0.18, 0.48, 0.41);
  let e = vec3f(0.35, 0.13, 0.32);
  let expr = cos((6.28318 * (((c * t) + e))));
  return (a + (b * expr));
}

fn discoTileMask(uv: vec2f, scale: f32) -> f32 {
  let g = (uv * scale);
  let f = abs((fract(g) - 0.5));
  let fw = max(fwidth(g), vec2f(0.002));
  let gx = smoothstep((0.48 - (fw.x * 1.8)), (0.48 + (fw.x * 0.6)), f.x);
  let gy = smoothstep((0.48 - (fw.y * 1.8)), (0.48 + (fw.y * 0.6)), f.y);
  return max(gx, gy);
}

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  let uvs = array<vec2f, 3>(vec2f(0, 0), vec2f(2, 0), vec2f(0, 2));
  let p = positions[vid];
  return VertexOut(vec4f(p.x, p.y, 0, 1), uvs[vid]);
}
