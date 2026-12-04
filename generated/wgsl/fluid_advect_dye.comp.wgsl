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

@group(0) @binding(1) var<storage, read> velIn: array<vec2f>;

@group(0) @binding(7) var<storage, read> dyeIn: array<vec4f>;

@group(0) @binding(8) var<storage, read_write> dyeOut: array<vec4f>;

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
  let idx = ((y * n) + x);
  let fn = f32(n);
  let ni = i32(n);
  let v = velIn[idx];
  let sx = clamp((f32(x) - ((v.x * params.dt) * fn)), 0.5, (fn - 1.5));
  let sy = clamp((f32(y) - ((v.y * params.dt) * fn)), 0.5, (fn - 1.5));
  let x0 = i32(floor(sx));
  let y0 = i32(floor(sy));
  let fx = (sx - f32(x0));
  let fy = (sy - f32(y0));
  let cx0 = clampCoord(x0, ni);
  let cx1 = clampCoord((x0 + 1i), ni);
  let cy0 = clampCoord(y0, ni);
  let cy1 = clampCoord((y0 + 1i), ni);
  let c00 = dyeIn[((cy0 * n) + cx0)];
  let c10 = dyeIn[((cy0 * n) + cx1)];
  let c01 = dyeIn[((cy1 * n) + cx0)];
  let c11 = dyeIn[((cy1 * n) + cx1)];
  var dye = (mix(mix(c00, c10, fx), mix(c01, c11, fx), fy) * params.dissipation);
  let uv = vec2f((((f32(x) + 0.5)) / fn), (((f32(y) + 0.5)) / fn));
  let t = params.time;
  let j1Pos = vec2f((0.22 + (0.06 * sin((t * 1.1)))), (0.5 + (0.22 * cos((t * 0.85)))));
  let j2Pos = vec2f((0.78 - (0.06 * sin((t * 1.1)))), (0.5 - (0.22 * cos((t * 0.85)))));
  let j3Pos = vec2f((0.5 + (0.16 * cos((t * 1.25)))), (0.26 + (0.08 * sin((t * 1.4)))));
  let d1 = distance(uv, j1Pos);
  let d2 = distance(uv, j2Pos);
  let d3 = distance(uv, j3Pos);
  let w1 = (exp(((-d1 * d1) * 420)) * 0.24);
  let w2 = (exp(((-d2 * d2) * 420)) * 0.24);
  let w3 = (exp(((-d3 * d3) * 460)) * 0.22);
  let col1 = jetColor(params.palette, 0u, t);
  let col2 = jetColor(params.palette, 1u, t);
  let col3 = jetColor(params.palette, 2u, t);
  dye = vec4f((((dye.xyz + (col1 * w1)) + (col2 * w2)) + (col3 * w3)), 1);
  if ((params.stirActive != 0u)) {
    let ds = distance(uv, vec2f(params.stirX, params.stirY));
    let ws = (exp(((-ds * ds) * 180)) * 0.65);
    let colS = jetColor(params.palette, 2u, t);
    dye = vec4f((dye.xyz + (colS * ws)), 1);
  }
  if ((params.burst != 0u)) {
    let dc = distance(uv, vec2f(0.5, 0.5));
    let ring = (exp((-abs((dc - 0.18)) * 26)) * 0.75);
    let colB = jetColor(params.palette, 2u, t);
    dye = vec4f((dye.xyz + (colB * ring)), 1);
  }
  dyeOut[idx] = clamp(dye, vec4f(0, 0, 0, 1), vec4f(1, 1, 1, 1));
}
