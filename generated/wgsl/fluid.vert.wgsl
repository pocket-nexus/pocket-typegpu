struct FluidParams {
  gridSize: u32,
  palette: u32,
  burst: u32,
  stirActive: u32,
  dt: f32,
  time: f32,
  stirX: f32,
  stirY: f32,
  stirVx: f32,
  stirVy: f32,
  dissipation: f32,
  pad0: f32,
};

struct RenderUniforms {
  aspect: f32,
  palette: f32,
  stirX: f32,
  stirY: f32,
};

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

fn clampCoord(v: i32, n: i32) -> u32 {
  return u32(clamp(v, 0i, (n - 1i)));
}

fn jetColor(pal: u32, idx: u32, t: f32) -> vec3f {
  let shift = (0.5 + (0.5 * sin(((t * 0.7) + (f32(idx) * 2.1)))));
  if ((pal == 1u)) {
    if ((idx == 0u)) {
      return mix(vec3f(1, 0.22, 0.04), vec3f(1, 0.72, 0.1), shift);
    }
    if ((idx == 1u)) {
      return mix(vec3f(0.95, 0.08, 0.45), vec3f(1, 0.35, 0.15), shift);
    }
    return vec3f(1, 0.92, 0.35);
  }
  if ((pal == 2u)) {
    if ((idx == 0u)) {
      return mix(vec3f(0.02, 0.78, 0.98), vec3f(0.12, 0.98, 0.65), shift);
    }
    if ((idx == 1u)) {
      return mix(vec3f(0.14, 0.32, 1), vec3f(0.04, 0.88, 0.95), shift);
    }
    return vec3f(0.55, 1, 0.88);
  }
  if ((idx == 0u)) {
    return mix(vec3f(0.08, 0.78, 1), vec3f(0.28, 0.95, 0.72), shift);
  }
  if ((idx == 1u)) {
    return mix(vec3f(1, 0.16, 0.62), vec3f(0.68, 0.22, 1), shift);
  }
  return vec3f(1, 0.82, 0.25);
}

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  let uvs = array<vec2f, 3>(vec2f(0, 0), vec2f(2, 0), vec2f(0, 2));
  return VertexOut(vec4f(positions[vid], 0, 1), uvs[vid]);
}
