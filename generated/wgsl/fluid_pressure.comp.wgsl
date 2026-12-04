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

@group(0) @binding(0) var<uniform> params: FluidParams;

@group(0) @binding(3) var<storage, read> divIn: array<f32>;

@group(0) @binding(5) var<storage, read> presIn: array<f32>;

@group(0) @binding(6) var<storage, read_write> presOut: array<f32>;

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

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let n = params.gridSize;
  let x = gid.x;
  let y = gid.y;
  if (((x >= n) || (y >= n))) {
    return;
  }
  let xm = select(0u, (x - 1u), (x > 0u));
  let xp = select((n - 1u), (x + 1u), ((x + 1u) < n));
  let ym = select(0u, (y - 1u), (y > 0u));
  let yp = select((n - 1u), (y + 1u), ((y + 1u) < n));
  let pL = presIn[((y * n) + xm)];
  let pR = presIn[((y * n) + xp)];
  let pB = presIn[((ym * n) + x)];
  let pT = presIn[((yp * n) + x)];
  let div = divIn[((y * n) + x)];
  presOut[((y * n) + x)] = ((((((pL + pR) + pB) + pT) - div)) * 0.25);
}
