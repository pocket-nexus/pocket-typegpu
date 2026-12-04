struct FluidParticle {
  pos: vec2f,
  vel: vec2f,
};

struct AtomicFluidParams {
  gridSize: u32,
  particleCount: u32,
  splashBurst: u32,
  palette: u32,
  dt: f32,
  time: f32,
  gravX: f32,
  gravY: f32,
  stirX: f32,
  stirY: f32,
  stirActive: f32,
  pad0: f32,
};

struct RenderUniforms {
  aspect: f32,
  palette: f32,
  time: f32,
  stirX: f32,
  stirY: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

@group(0) @binding(0) var<uniform> params: AtomicFluidParams;

@group(0) @binding(3) var<storage, read_write> atomicGrid: array<atomic<u32>>;

@group(0) @binding(4) var<storage, read> gridIn: array<vec4f>;

@group(0) @binding(5) var<storage, read_write> gridOut: array<vec4f>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let n = params.gridSize;
  let x = gid.x;
  let y = gid.y;
  if (((x >= n) || (y >= n))) {
    return;
  }
  let idx = ((y * n) + x);
  let base = (idx * 3u);
  let cnt = atomicExchange(&atomicGrid[base], 0u);
  let sumVx = atomicExchange(&atomicGrid[(base + 1u)], 0u);
  let sumVy = atomicExchange(&atomicGrid[(base + 2u)], 0u);
  let xm = select(0u, (x - 1u), (x > 0u));
  let xp = select((n - 1u), (x + 1u), ((x + 1u) < n));
  let ym = select(0u, (y - 1u), (y > 0u));
  let yp = select((n - 1u), (y + 1u), ((y + 1u) < n));
  let prev = gridIn[idx];
  let avg = (((((gridIn[((y * n) + xm)] + gridIn[((y * n) + xp)]) + gridIn[((ym * n) + x)]) + gridIn[((yp * n) + x)])) * 0.25);
  let smooth = mix(prev, avg, 0.38);
  var vx = ((((smooth.x - 0.5)) * 2) * 0.95);
  var vy = ((((smooth.y - 0.5)) * 2) * 0.95);
  var dens = (smooth.z * 0.935);
  var energy = (smooth.w * 0.94);
  if ((cnt > 0u)) {
    let fcnt = f32(cnt);
    let pvx = ((((f32(sumVx) / fcnt) - 4096)) / 256);
    let pvy = ((((f32(sumVy) / fcnt) - 4096)) / 256);
    vx = mix(vx, pvx, 0.72);
    vy = mix(vy, pvy, 0.72);
    dens = min(1, ((dens * 0.62) + (fcnt * 0.42)));
    energy = min(1, ((energy * 0.65) + (clamp((length(vec2f(pvx, pvy)) * 0.95), 0, 1) * 0.65)));
  }
  gridOut[idx] = vec4f(clamp(((vx * 0.5) + 0.5), 0, 1), clamp(((vy * 0.5) + 0.5), 0, 1), clamp(dens, 0, 1), clamp(energy, 0, 1));
}
