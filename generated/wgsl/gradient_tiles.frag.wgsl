struct FpUniforms {
  span: vec2f,
  aspect: f32,
  time: f32,
  paletteMode: f32,
  showGrout: f32,
  pad0: f32,
  pad1: f32,
};

@group(0) @binding(0) var<uniform> u: FpUniforms;

@fragment
fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
  let spanX = max(u.span.x, 1);
  let spanY = max(u.span.y, 1);
  let gx = (uv.x * spanX);
  let gy = (uv.y * spanY);
  let red = (floor(gx) / spanX);
  let green = (floor(gy) / spanY);
  let wave = (0.5 + (0.14 * sin(((u.time * 1.4) + (((red + green)) * 3.14159)))));
  var col = vec3f(red, green, 0.5);
  switch (u.paletteMode) {
    case 0: {
      col = vec3f(red, green, 0.5);
    }
    case 1: {
      let cA = mix(vec3f(0.11, 0.06, 0.28), vec3f(0.96, 0.24, 0.45), red);
      let cB = mix(vec3f(0.06, 0.45, 0.72), vec3f(1, 0.78, 0.2), red);
      col = mix(cA, cB, green);
    }
    default: {
      col = vec3f(mix(0.08, 0.95, red), mix(0.18, 0.92, green), wave);
    }
  }
  if ((u.showGrout > 0.5)) {
    let cell = fract(vec2f(gx, gy));
    let edgeDist = min(min(cell.x, (1 - cell.x)), min(cell.y, (1 - cell.y)));
    let fw = max(max(fwidth(gx), fwidth(gy)), 0.002);
    let border = smoothstep((fw * 0.6), (fw * 2.2), edgeDist);
    let innerGlow = (0.94 + (0.08 * ((1 - cell.y))));
    col = mix((col * 0.22), (col * innerGlow), border);
  }
  return vec4f(col, 1);
}
