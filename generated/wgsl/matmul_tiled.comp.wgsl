struct MatMulParams {
  size: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

struct RenderUniforms {
  aspect: f32,
  matSize: f32,
  time: f32,
  verifiedOk: f32,
};

@group(0) @binding(0) var<uniform> params: MatMulParams;

@group(0) @binding(1) var<storage, read> matA: array<f32>;

@group(0) @binding(2) var<storage, read> matB: array<f32>;

@group(0) @binding(3) var<storage, read_write> matC: array<f32>;

var<workgroup> tileA: array<f32, 64>;

var<workgroup> tileB: array<f32, 64>;

struct ComputeIn {
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(workgroup_id) wid: vec3u,
};

fn tileGrid(p: vec2f, n: f32) -> f32 {
  let f = fract((p * ((n * 0.125))));
  let e = min(min(f.x, (1 - f.x)), min(f.y, (1 - f.y)));
  return (step(e, 0.03) * 0.22);
}

@compute @workgroup_size(8, 8, 1)
fn main(input: ComputeIn) {
  let n = params.size;
  let numTiles = (((n + 7u)) / 8u);
  let row = ((input.wid.y * 8u) + input.lid.y);
  let col = ((input.wid.x * 8u) + input.lid.x);
  let localRow = input.lid.y;
  let localCol = input.lid.x;
  let tileIdx = ((localRow * 8u) + localCol);
  var acc: f32 = 0;
  for (var tileIdxStep: u32 = 0u; (tileIdxStep < numTiles); tileIdxStep++) {
    let aCol = ((tileIdxStep * 8u) + localCol);
    var valA: f32 = 0;
    if (((row < n) && (aCol < n))) {
      valA = matA[((row * n) + aCol)];
    }
    tileA[tileIdx] = valA;
    let bRow = ((tileIdxStep * 8u) + localRow);
    var valB: f32 = 0;
    if (((bRow < n) && (col < n))) {
      valB = matB[((bRow * n) + col)];
    }
    tileB[tileIdx] = valB;
    workgroupBarrier();
    for (var k: u32 = 0u; (k < 8u); k++) {
      acc += (tileA[((localRow * 8u) + k)] * tileB[((k * 8u) + localCol)]);
    }
    workgroupBarrier();
  }
  if (((row < n) && (col < n))) {
    matC[((row * n) + col)] = acc;
  }
}
