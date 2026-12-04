struct GolParams {
  gridSize: u32,
  brushX: f32,
  brushY: f32,
  brushActive: u32,
  brushRadius: f32,
  paused: u32,
  seed: u32,
  initRandom: u32,
};

struct RenderUniforms {
  aspect: f32,
  zoom: f32,
  centerX: f32,
  centerY: f32,
  brushX: f32,
  brushY: f32,
  brushRadius: f32,
  gridSize: f32,
};

@group(0) @binding(0) var<uniform> params: GolParams;

@group(0) @binding(1) var<storage, read> currentGrid: array<u32>;

@group(0) @binding(2) var<storage, read_write> nextGrid: array<u32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let size = params.gridSize;
  let x = gid.x;
  let y = gid.y;
  if (((x >= size) || (y >= size))) {
    return;
  }
  let idx = ((y * size) + x);
  if ((params.initRandom != 0u)) {
    var h: u32 = ((((x * 374761393u)) ^ ((y * 668265263u))) ^ ((params.seed * 2246822519u)));
    h = (((h ^ ((h >> 13u)))) * 1274126177u);
    h = (h ^ ((h >> 16u)));
    let alive = select(0u, 255u, (((h & 7u)) < 2u));
    nextGrid[idx] = alive;
    return;
  }
  let curVal = currentGrid[idx];
  var nextVal: u32 = curVal;
  if ((params.paused == 0u)) {
    let xm = ((((x + size) - 1u)) % size);
    let xp = (((x + 1u)) % size);
    let ym = ((((y + size) - 1u)) % size);
    let yp = (((y + 1u)) % size);
    var neighbors: u32 = 0u;
    if ((currentGrid[((ym * size) + xm)] >= 255u)) {
      neighbors++;
    }
    if ((currentGrid[((ym * size) + x)] >= 255u)) {
      neighbors++;
    }
    if ((currentGrid[((ym * size) + xp)] >= 255u)) {
      neighbors++;
    }
    if ((currentGrid[((y * size) + xm)] >= 255u)) {
      neighbors++;
    }
    if ((currentGrid[((y * size) + xp)] >= 255u)) {
      neighbors++;
    }
    if ((currentGrid[((yp * size) + xm)] >= 255u)) {
      neighbors++;
    }
    if ((currentGrid[((yp * size) + x)] >= 255u)) {
      neighbors++;
    }
    if ((currentGrid[((yp * size) + xp)] >= 255u)) {
      neighbors++;
    }
    let isAlive = (curVal >= 255u);
    if ((((isAlive && (((neighbors == 2u) || (neighbors == 3u))))) || ((!isAlive && (neighbors == 3u))))) {
      nextVal = 255u;
    } else if ((curVal > 18u)) {
      nextVal = (curVal - 18u);
    } else {
      nextVal = 0u;
    }
  }
  if ((params.brushActive != 0u)) {
    let fx = (((f32(x) + 0.5)) / f32(size));
    let fy = (((f32(y) + 0.5)) / f32(size));
    let dx = (fx - params.brushX);
    let dy = (fy - params.brushY);
    if ((((dx * dx) + (dy * dy)) <= (params.brushRadius * params.brushRadius))) {
      let h = ((((x * 1597334677u)) ^ ((y * 3812015801u))) ^ ((params.seed * 279470273u)));
      if ((((h & 3u)) != 0u)) {
        nextVal = 255u;
      }
    }
  }
  nextGrid[idx] = nextVal;
}
