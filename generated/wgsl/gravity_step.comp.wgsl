struct Body {
  pos: vec3f,
  mass: f32,
  vel: vec3f,
  hue: f32,
};

struct StarVert {
  posU: vec4f,
  colV: vec4f,
};

struct GravityParams {
  count: u32,
  paused: u32,
  dt: f32,
  softening: f32,
  camRight: vec3f,
  gConst: f32,
  camUp: vec3f,
  pointScale: f32,
};

struct RenderUniforms {
  mvp: mat4x4f,
};

@group(0) @binding(0) var<uniform> params: GravityParams;

@group(0) @binding(1) var<storage, read> bodiesIn: array<Body>;

@group(0) @binding(2) var<storage, read_write> bodiesOut: array<Body>;

@group(0) @binding(3) var<storage, read_write> vertsOut: array<StarVert>;

fn starColor(hue: f32, isStar: f32) -> vec3f {
  if ((isStar > 0.5)) {
    return vec3f(1, 0.88, 0.58);
  }
  let r = (0.52 + (0.48 * cos((6.28318 * ((hue + 0))))));
  let g = (0.52 + (0.48 * cos((6.28318 * ((hue + 0.28))))));
  let b = (0.58 + (0.42 * cos((6.28318 * ((hue + 0.58))))));
  return vec3f(r, g, b);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  let total = params.count;
  if ((idx >= total)) {
    return;
  }
  let self = bodiesIn[idx];
  var pos = self.pos;
  var vel = self.vel;
  let mass = self.mass;
  let hue = self.hue;
  if ((params.paused == 0u)) {
    var acc = vec3f(0, 0, 0);
    let soft2 = (params.softening * params.softening);
    let gConst = params.gConst;
    for (var j: u32 = 0u; (j < total); j++) {
      if ((j == idx)) {
        continue;
      }
      let other = bodiesIn[j];
      let diff = (other.pos - pos);
      let dist2 = (dot(diff, diff) + soft2);
      let invDist = (1 / sqrt(dist2));
      let invDist3 = ((invDist * invDist) * invDist);
      acc += (diff * (((gConst * other.mass) * invDist3)));
    }
    vel += (acc * params.dt);
    pos += (vel * params.dt);
  }
  bodiesOut[idx] = Body(pos, mass, vel, hue);
  let isStar = select(0, 1, (mass > 15));
  let baseRad = select(((0.14 + min((mass * 0.038), 0.14))), 0.95, (isStar > 0.5));
  let rad = (baseRad * params.pointScale);
  let rVec = (params.camRight * rad);
  let uVec = (params.camUp * rad);
  let col = starColor(hue, isStar);
  let p0 = ((pos - rVec) - uVec);
  let p1 = ((pos + rVec) - uVec);
  let p2 = ((pos + rVec) + uVec);
  let p3 = ((pos - rVec) + uVec);
  let baseV = (idx * 4u);
  vertsOut[(baseV + 0u)] = StarVert(vec4f(p0, -1), vec4f(col, -1));
  vertsOut[(baseV + 1u)] = StarVert(vec4f(p1, 1), vec4f(col, -1));
  vertsOut[(baseV + 2u)] = StarVert(vec4f(p2, 1), vec4f(col, 1));
  vertsOut[(baseV + 3u)] = StarVert(vec4f(p3, -1), vec4f(col, 1));
}
