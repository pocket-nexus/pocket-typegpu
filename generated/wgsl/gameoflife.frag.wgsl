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

@group(0) @binding(3) var<uniform> u: RenderUniforms;

@group(0) @binding(4) var stateTex: texture_2d<f32>;

@group(0) @binding(5) var stateSamp: sampler;

@fragment
fn main(@location(0) inUv: vec2f) -> @location(0) vec4f {
  let centered = (((inUv - vec2f(0.5, 0.5))) * vec2f(u.aspect, 1));
  let uv = ((centered / u.zoom) + vec2f(u.centerX, u.centerY));
  let inBounds = (((step(0, uv.x) * step(uv.x, 1)) * step(0, uv.y)) * step(uv.y, 1));
  let cell = textureSample(stateTex, stateSamp, clamp(uv, vec2f(0), vec2f(0.999)));
  let cellFrac = fract((uv * u.gridSize));
  let border = (step(0.07, cellFrac.x) * step(0.07, cellFrac.y));
  let bg = vec3f(0.04, 0.06, 0.11);
  let trail = vec3f(0.14, 0.42, 0.85);
  let alive = vec3f(0.45, 0.96, 1);
  let isLive = step(0.95, cell.x);
  let cTrail = mix(bg, trail, (cell.x * 0.9));
  let cellCol = (mix(cTrail, alive, isLive) * mix(0.75, 1, border));
  let dBrush = distance(uv, vec2f(u.brushX, u.brushY));
  let ring = smoothstep(0.008, 0.002, abs((dBrush - u.brushRadius)));
  let frameCol = mix(vec3f(0.02, 0.03, 0.06), cellCol, inBounds);
  let finalCol = mix(frameCol, vec3f(1, 0.85, 0.25), (ring * 0.85));
  return vec4f(finalCol, 1);
}
