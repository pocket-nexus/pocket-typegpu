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

@group(0) @binding(2) var<storage, read_write> histAtomic: array<atomic<u32>>;

@group(0) @binding(3) var<storage, read_write> offsetsAtomic: array<atomic<u32>>;

var<workgroup> wgScan: array<u32, 256>;

struct ComputeIn {
  @builtin(local_invocation_id) lid: vec3u,
};

fn rainbowSpectrum(t: f32) -> vec3f {
  let r = (0.52 + (0.48 * cos((6.28318 * (((t * 0.85) + 0))))));
  let g = (0.52 + (0.48 * cos((6.28318 * (((t * 0.85) + 0.33))))));
  let b = (0.52 + (0.48 * cos((6.28318 * (((t * 0.85) + 0.67))))));
  return vec3f(r, g, b);
}

@compute @workgroup_size(256, 1, 1)
fn main(input: ComputeIn) {
  let tid = input.lid.x;
  let val = atomicExchange(&histAtomic[tid], 0u);
  wgScan[tid] = val;
  workgroupBarrier();
  for (var offset: u32 = 1u; (offset < 256u); offset = (offset * 2u)) {
    var addVal: u32 = 0u;
    if ((tid >= offset)) {
      addVal = wgScan[(tid - offset)];
    }
    workgroupBarrier();
    wgScan[tid] = (wgScan[tid] + addVal);
    workgroupBarrier();
  }
  var excl: u32 = 0u;
  if ((tid > 0u)) {
    excl = wgScan[(tid - 1u)];
  }
  atomicStore(&offsetsAtomic[tid], excl);
}
