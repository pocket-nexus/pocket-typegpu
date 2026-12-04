struct SlimeParams {
  gridSize: u32,
  agentCount: u32,
  moveSpeed: f32,
  sensorAngle: f32,
  sensorDist: f32,
  turnSpeed: f32,
  evaporation: f32,
  seed: u32,
};

struct RenderUniforms {
  aspect: f32,
  paletteMode: f32,
  glowBoost: f32,
  pad0: f32,
};

@group(0) @binding(3) var<uniform> u: RenderUniforms;

@group(0) @binding(4) var trailTex: texture_2d<f32>;

@group(0) @binding(5) var trailSamp: sampler;

@fragment
fn main(@location(0) inUv: vec2f) -> @location(0) vec4f {
  let centered = (((inUv - vec2f(0.5, 0.5))) * vec2f(u.aspect, 1));
  let uv = (centered + vec2f(0.5, 0.5));
  let inBounds = (((step(0, uv.x) * step(uv.x, 1)) * step(0, uv.y)) * step(uv.y, 1));
  let sampleVal = textureSample(trailTex, trailSamp, clamp(uv, vec2f(0), vec2f(0.999))).x;
  let v = clamp(pow(max((sampleVal * u.glowBoost), 0.0001), 0.78), 0, 1);
  let p0 = mix(mix(vec3f(0.01, 0.03, 0.07), vec3f(0.04, 0.62, 0.85), clamp((v * 1.6), 0, 1)), vec3f(0.98, 0.96, 0.72), smoothstep(0.52, 0.96, v));
  let p1 = mix(mix(vec3f(0.03, 0.01, 0.06), vec3f(0.75, 0.12, 0.92), clamp((v * 1.6), 0, 1)), vec3f(1, 0.78, 0.95), smoothstep(0.52, 0.96, v));
  let p2 = mix(mix(vec3f(0.01, 0.04, 0.02), vec3f(0.18, 0.85, 0.36), clamp((v * 1.6), 0, 1)), vec3f(0.92, 1, 0.62), smoothstep(0.52, 0.96, v));
  let c01 = mix(p0, p1, step(0.5, u.paletteMode));
  let col = mix(c01, p2, step(1.5, u.paletteMode));
  let outCol = mix(vec3f(0.01, 0.015, 0.03), col, inBounds);
  return vec4f(outCol, 1);
}
