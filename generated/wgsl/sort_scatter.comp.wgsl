struct SortParams {
  count: u32,
  buckets: u32,
  pad0: u32,
  pad1: u32,
};

struct RenderUniforms {
  aspect: f32,
  progress: f32,
  verifiedOk: f32,
  time: f32,
};

@group(0) @binding(0) var<uniform> params: SortParams;

@group(0) @binding(1) var<storage, read> keysIn: array<u32>;

@group(0) @binding(3) var<storage, read_write> offsetsAtomic: array<atomic<u32>>;

@group(0) @binding(4) var<storage, read_write> keysOutAtomic: array<atomic<u32>>;

fn rainbowSpectrum(t: f32) -> vec3f {
  let r = (0.52 + (0.48 * cos((6.28318 * (((t * 0.85) + 0))))));
  let g = (0.52 + (0.48 * cos((6.28318 * (((t * 0.85) + 0.33))))));
  let b = (0.52 + (0.48 * cos((6.28318 * (((t * 0.85) + 0.67))))));
  return vec3f(r, g, b);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if ((i >= params.count)) {
    return;
  }
  let key = (keysIn[i] & 255u);
  let dstIdx = atomicAdd(&offsetsAtomic[key], 1u);
  atomicStore(&keysOutAtomic[dstIdx], key);
}
