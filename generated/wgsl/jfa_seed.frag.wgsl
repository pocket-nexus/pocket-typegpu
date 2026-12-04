struct JfaStepUniforms {
  stepUv: f32,
  aspect: f32,
  pad0: f32,
  pad1: f32,
};

struct JfaDisplayUniforms {
  aspect: f32,
  time: f32,
  viewMode: f32,
  texelSize: f32,
};

@group(0) @binding(0) var<uniform> stepU: JfaStepUniforms;

@group(0) @binding(1) var<uniform> dispU: JfaDisplayUniforms;

@group(0) @binding(2) var jfaTex: texture_2d<f32>;

@group(0) @binding(3) var nearSamp: sampler;

fn seedPalette(id: f32) -> vec3f {
  let a = vec3f(0.5, 0.42, 0.64);
  let b = vec3f(0.46, 0.38, 0.36);
  let c = vec3f(1, 1, 0.85);
  let ph = vec3f(0.05, 0.32, 0.58);
  return clamp((a + (b * cos(((((c * id) + ph)) * 6.2831853)))), vec3f(0.08), vec3f(0.98));
}

@fragment
fn main(@location(0) seedInfo: vec3f) -> @location(0) vec4f {
  return vec4f(seedInfo.x, seedInfo.y, seedInfo.z, 1);
}
