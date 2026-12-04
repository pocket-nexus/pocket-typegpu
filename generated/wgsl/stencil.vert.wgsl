struct StencilVpUniforms {
  rotMat: mat2x2f,
  scaleAspect: vec2f,
  offset: vec2f,
};

struct StencilFpUniforms {
  time: f32,
  aspect: f32,
  passMode: f32,
  invert: f32,
};

@group(0) @binding(0) var<uniform> vpUniforms: StencilVpUniforms;

struct VertexOut {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
  @location(1) screenPos: vec2f,
};

@vertex
fn main(@location(0) pos: vec2f, @location(1) uv: vec2f) -> VertexOut {
  let rotated = (vpUniforms.rotMat * pos);
  let clip = vec2f(((rotated.x * vpUniforms.scaleAspect.x) + vpUniforms.offset.x), ((rotated.y * vpUniforms.scaleAspect.y) + vpUniforms.offset.y));
  return VertexOut(vec4f(clip.x, clip.y, 0, 1), uv, clip);
}
