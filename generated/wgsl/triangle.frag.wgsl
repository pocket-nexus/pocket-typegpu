struct Uniforms {
  aspect: f32,
  time: f32,
  spin: f32,
  scale: f32,
};

const purple = vec4f(0.769, 0.392, 1, 1);

const blue = vec4f(0.114, 0.447, 0.941, 1);

fn getGradientColor(ratio: f32) -> vec4f {
  return mix(purple, blue, ratio);
}

@fragment
fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
  return getGradientColor((((uv.x + uv.y)) * 0.5));
}
