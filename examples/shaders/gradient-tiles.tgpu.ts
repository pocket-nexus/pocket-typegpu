// Official TypeGPU Example: simple/gradient-tiles (written in native 'use gpu' TS)
// Showcases quantized std.floor tiling, switch palette selection, and fwidth crisp grout lines.
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const FpUniforms = d.struct({
  span: d.vec2f,
  aspect: d.f32,
  time: d.f32,
  paletteMode: d.f32,
  showGrout: d.f32,
  pad0: d.f32,
  pad1: d.f32,
});

const u = tgpu.uniform(FpUniforms, 'fragment');

export const mainVertex = tgpu.vertexFn({
  in: { vid: d.builtin.vertexIndex },
  out: { pos: d.builtin.position, uv: d.vec2f },
})(({ vid }) => {
  'use gpu';
  const positions = [
    d.vec2f(-1.0, -1.0),
    d.vec2f(3.0, -1.0),
    d.vec2f(-1.0, 3.0),
  ];
  const uvs = [
    d.vec2f(0.0, 0.0),
    d.vec2f(2.0, 0.0),
    d.vec2f(0.0, 2.0),
  ];
  const p = positions[vid];
  return {
    pos: d.vec4f(p.x, p.y, 0.0, 1.0),
    uv: uvs[vid],
  };
});

export const mainFragment = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})(({ uv }) => {
  'use gpu';
  const spanX = std.max(u.$.span.x, 1.0);
  const spanY = std.max(u.$.span.y, 1.0);

  const gx = uv.x * spanX;
  const gy = uv.y * spanY;

  const red = std.floor(gx) / spanX;
  const green = std.floor(gy) / spanY;
  const wave = 0.5 + 0.14 * std.sin(u.$.time * 1.4 + (red + green) * 3.14159);

  let col = d.vec3f(red, green, 0.5);
  switch (u.$.paletteMode) {
    case 0.0: {
      // Official TypeGPU gradient-tiles classic RGB formula
      col = d.vec3f(red, green, 0.5);
      break;
    }
    case 1.0: {
      // Sunset mosaic
      const cA = std.mix(d.vec3f(0.11, 0.06, 0.28), d.vec3f(0.96, 0.24, 0.45), red);
      const cB = std.mix(d.vec3f(0.06, 0.45, 0.72), d.vec3f(1.0, 0.78, 0.2), red);
      col = std.mix(cA, cB, green);
      break;
    }
    default: {
      // Animated cyber iridescent tiles
      col = d.vec3f(
        std.mix(0.08, 0.95, red),
        std.mix(0.18, 0.92, green),
        wave,
      );
      break;
    }
  }

  // Optional crisp anti-aliased tile borders via NV40 hardware DDX/DDY fwidth
  if (u.$.showGrout > 0.5) {
    const cell = std.fract(d.vec2f(gx, gy));
    const edgeDist = std.min(std.min(cell.x, 1.0 - cell.x), std.min(cell.y, 1.0 - cell.y));
    const fw = std.max(std.max(std.fwidth(gx), std.fwidth(gy)), 0.002);
    const border = std.smoothstep(fw * 0.6, fw * 2.2, edgeDist);
    // Subtle inner tile highlight
    const innerGlow = 0.94 + 0.08 * (1.0 - cell.y);
    col = std.mix(col * 0.22, col * innerGlow, border);
  }

  return d.vec4f(col, 1.0);
});
