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

@group(0) @binding(1) var<storage, read> particlesIn: array<FluidParticle>;

@group(0) @binding(3) var<storage, read_write> atomicGrid: array<atomic<u32>>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if ((i >= params.particleCount)) {
    return;
  }
  let n = params.gridSize;
  let fn = f32(n);
  let p = particlesIn[i];
  let gx = u32(clamp(floor((p.pos.x * fn)), 0, (fn - 1)));
  let gy = u32(clamp(floor((p.pos.y * fn)), 0, (fn - 1)));
  let base = ((((gy * n) + gx)) * 3u);
  let qx = u32(clamp(((p.vel.x * 256) + 4096), 0, 8191));
  let qy = u32(clamp(((p.vel.y * 256) + 4096), 0, 8191));
  atomicAdd(&atomicGrid[base], 1u);
  atomicAdd(&atomicGrid[(base + 1u)], qx);
  atomicAdd(&atomicGrid[(base + 2u)], qy);
  let spd = u32(clamp((length(p.vel) * 1000), 0, 65000));
  atomicAdd(&atomicGrid[12288u], 1u);
  atomicMax(&atomicGrid[12289u], spd);
}
