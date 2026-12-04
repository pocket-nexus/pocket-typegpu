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

@group(0) @binding(5) var<uniform> u: RenderUniforms;

@group(0) @binding(6) var barsTex: texture_2d<f32>;

@group(0) @binding(7) var barsSamp: sampler;

struct FragmentIn {
  @location(0) inUv: vec2f,
};

fn rainbowSpectrum(t: f32) -> vec3f {
  let r = (0.52 + (0.48 * cos((6.28318 * (((t * 0.85) + 0))))));
  let g = (0.52 + (0.48 * cos((6.28318 * (((t * 0.85) + 0.33))))));
  let b = (0.52 + (0.48 * cos((6.28318 * (((t * 0.85) + 0.67))))));
  return vec3f(r, g, b);
}

@fragment
fn main(input: FragmentIn) -> @location(0) vec4f {
  let uv = input.inUv;
  var col = mix(vec3f(0.025, 0.038, 0.075), vec3f(0.055, 0.078, 0.145), uv.y);
  let marginX = 0.055;
  let chartBottom = 0.18;
  let chartTop = 0.84;
  if (((((uv.x >= marginX) && (uv.x <= (1 - marginX))) && (uv.y >= chartBottom)) && (uv.y <= chartTop))) {
    let cx = (((uv.x - marginX)) / ((1 - (2 * marginX))));
    let cy = (((uv.y - chartBottom)) / ((chartTop - chartBottom)));
    let gridY = abs((fract((cy * 4)) - 0.5));
    let gLine = (1 - smoothstep(0.485, 0.5, gridY));
    col = (col + (vec3f(0.08, 0.14, 0.24) * gLine));
    let rawVal = textureSample(barsTex, barsSamp, vec2f(cx, 0.25)).x;
    let sortedVal = textureSample(barsTex, barsSamp, vec2f(cx, 0.75)).x;
    let sweep = smoothstep((cx - 0.04), (cx + 0.01), u.progress);
    let barVal = mix(rawVal, sortedVal, sweep);
    let h = (0.04 + (barVal * 0.94));
    if ((cy <= h)) {
      let grad = (0.62 + (0.48 * ((cy / max(h, 0.05)))));
      let spec = rainbowSpectrum(barVal);
      let barFrac = abs((fract((cx * 256)) - 0.5));
      let sep = (1 - (smoothstep(0.38, 0.5, barFrac) * 0.22));
      col = ((spec * grad) * sep);
      let cap = smoothstep((h - 0.022), h, cy);
      col = (col + (vec3f(0.45, 0.52, 0.6) * cap));
    }
    if (((u.progress > 0.01) && (u.progress < 0.99))) {
      let beam = exp((-abs((cx - u.progress)) * 90));
      col = (col + (vec3f(0.55, 0.95, 1) * ((beam * 0.85))));
    }
    let borderX = min(cx, (1 - cx));
    let borderY = min(cy, (1 - cy));
    if (((borderX < 0.004) || (borderY < 0.006))) {
      let bCol = mix(vec3f(0.95, 0.3, 0.35), vec3f(0.22, 0.92, 0.58), u.verifiedOk);
      col = mix(col, bCol, 0.75);
    }
  } else if (((((uv.x >= marginX) && (uv.x <= (1 - marginX))) && (uv.y < chartBottom)) && (uv.y >= 0.08))) {
    let cx = (((uv.x - marginX)) / ((1 - (2 * marginX))));
    let ry = (((chartBottom - uv.y)) / 0.1);
    let rawVal = textureSample(barsTex, barsSamp, vec2f(cx, 0.25)).x;
    let sortedVal = textureSample(barsTex, barsSamp, vec2f(cx, 0.75)).x;
    let sweep = smoothstep((cx - 0.04), (cx + 0.01), u.progress);
    let barVal = mix(rawVal, sortedVal, sweep);
    col = (col + (rainbowSpectrum(barVal) * (((((1 - ry)) * ((1 - ry))) * 0.24))));
  }
  return vec4f(clamp(col, vec3f(0), vec3f(1)), 1);
}
