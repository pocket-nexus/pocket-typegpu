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

@group(0) @binding(4) var<uniform> u: RenderUniforms;

@group(0) @binding(5) var texA: texture_2d<f32>;

@group(0) @binding(6) var texB: texture_2d<f32>;

@group(0) @binding(7) var texC: texture_2d<f32>;

@group(0) @binding(8) var samp: sampler;

fn tileGrid(p: vec2f, n: f32) -> f32 {
  let f = fract((p * ((n * 0.125))));
  let e = min(min(f.x, (1 - f.x)), min(f.y, (1 - f.y)));
  return (step(e, 0.03) * 0.22);
}

@fragment
fn main(@location(0) inUv: vec2f) -> @location(0) vec4f {
  let p = vec2f(((((inUv.x - 0.5)) * 2) * u.aspect), (((inUv.y - 0.5)) * 2));
  var col = vec3f(0.035, 0.055, 0.115);
  let half = 0.44;
  let cy = -0.08;
  let invSize = (1 / ((half * 2)));
  let dA = (abs((p - vec2f(-1.08, cy))) - vec2f(half, half));
  if (((dA.x <= 0.025) && (dA.y <= 0.025))) {
    if (((dA.x <= 0) && (dA.y <= 0))) {
      let uvA = (((p - vec2f((-1.08 - half), (cy - half)))) * invSize);
      col = (textureSample(texA, samp, uvA).xyz + (vec3f(0.22, 0.52, 0.78) * tileGrid(uvA, u.matSize)));
    } else {
      col = vec3f(0.22, 0.74, 0.97);
    }
  }
  let dB = (abs((p - vec2f(0, cy))) - vec2f(half, half));
  if (((dB.x <= 0.025) && (dB.y <= 0.025))) {
    if (((dB.x <= 0) && (dB.y <= 0))) {
      let uvB = (((p - vec2f(-half, (cy - half)))) * invSize);
      col = (textureSample(texB, samp, uvB).xyz + (vec3f(0.55, 0.38, 0.92) * tileGrid(uvB, u.matSize)));
    } else {
      col = vec3f(0.66, 0.45, 0.98);
    }
  }
  let dC = (abs((p - vec2f(1.08, cy))) - vec2f(half, half));
  if (((dC.x <= 0.028) && (dC.y <= 0.028))) {
    if (((dC.x <= 0) && (dC.y <= 0))) {
      let uvC = (((p - vec2f((1.08 - half), (cy - half)))) * invSize);
      col = (textureSample(texC, samp, uvC).xyz + (vec3f(0.2, 0.88, 0.55) * tileGrid(uvC, u.matSize)));
    } else {
      col = mix(vec3f(0.98, 0.25, 0.32), vec3f(0.22, 0.94, 0.52), u.verifiedOk);
    }
  }
  let qx = (p - vec2f(-0.54, cy));
  if (((abs(qx.x) < 0.075) && (abs(qx.y) < 0.075))) {
    if ((min(abs((qx.x - qx.y)), abs((qx.x + qx.y))) < 0.018)) {
      col = vec3f(0.92, 0.96, 1);
    }
  }
  let qe = (p - vec2f(0.54, cy));
  if (((abs(qe.x) < 0.075) && (abs((abs(qe.y) - 0.032)) < 0.014))) {
    col = vec3f(0.28, 0.96, 0.62);
  }
  return vec4f(col, 1);
}
