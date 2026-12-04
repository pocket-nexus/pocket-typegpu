/**
 * Official TypeGPU Example Port: simple/stencil
 * Source: TypeGPU/apps/typegpu-docs/src/examples/simple/stencil/index.ts
 *
 * Uses real PS3 RSX hardware Z24S8 stencil buffer masking:
 *   Pass 1: Write rotating mask geometry into stencil buffer (colorWrite=false, passOp='replace', ref=1)
 *   Pass 2: Draw vibrant animated geometric ring spectrum tested against stencil (func='equal' or 'not-equal')
 *   Pass 3: Draw complementary architectural grid outside the stencil cutout
 *   Pass 4: Draw crisp neon outline around mask using RSX line-list topology
 */
import { d, std, tgpu } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

export const StencilVpUniforms = d.struct({
  rotMat: d.mat2x2f,
  scaleAspect: d.vec2f,
  offset: d.vec2f,
});

export const StencilFpUniforms = d.struct({
  time: d.f32,
  aspect: d.f32,
  passMode: d.f32, // 0 = inside mask (vibrant rings), 1 = outside mask (dark blueprint), 2 = outline
  invert: d.f32,
});

const vpUniforms = tgpu.uniform(StencilVpUniforms, 'vertex');
const fpUniforms = tgpu.uniform(StencilFpUniforms, 'fragment');

export const stencilVertex = tgpu.vertexFn({
  in: {
    pos: d.vec2f,
    uv: d.vec2f,
  },
  out: {
    position: d.builtin.position,
    uv: d.vec2f,
    screenPos: d.vec2f,
  },
})(({ pos, uv }) => {
  'use gpu';
  const rotated = std.mul(vpUniforms.$.rotMat, pos);
  const clip = d.vec2f(
    rotated.x * vpUniforms.$.scaleAspect.x + vpUniforms.$.offset.x,
    rotated.y * vpUniforms.$.scaleAspect.y + vpUniforms.$.offset.y,
  );
  return {
    position: d.vec4f(clip.x, clip.y, 0.0, 1.0),
    uv,
    screenPos: clip,
  };
});

export const stencilFragment = tgpu.fragmentFn({
  in: {
    uv: d.vec2f,
    screenPos: d.vec2f,
  },
  out: d.vec4f,
})(({ uv, screenPos }) => {
  'use gpu';
  const t = fpUniforms.$.time;
  const mode = fpUniforms.$.passMode;
  const p = d.vec2f(screenPos.x * fpUniforms.$.aspect, screenPos.y + 0.06);
  const r = std.length(p);

  let outCol = d.vec3f(0.35, 0.92, 1.0);
  if (mode < 0.5) {
    // INSIDE STENCIL MASK: seamless concentric plasma rings + smooth rainbow gradient (zero atan2 seam!)
    const w1 = std.sin(r * 16.0 - t * 3.6 + std.sin(p.x * 5.0 + t) * 0.9 + std.cos(p.y * 5.0 - t) * 0.9);
    const rings = std.smoothstep(-0.2, 0.35, w1);
    const phase = r * 2.4 + p.x * 1.4 - p.y * 1.1 - t * 1.1;
    const rainbow = d.vec3f(
      0.55 + 0.45 * std.cos(phase),
      0.55 + 0.45 * std.cos(phase + 2.094),
      0.55 + 0.45 * std.cos(phase + 4.188),
    );
    const uvCol = d.vec3f(uv.x * 0.95 + 0.05, uv.y * 0.85 + 0.1, 0.95 - 0.5 * uv.x);
    outCol = std.mix(uvCol * 0.45, rainbow, 0.35 + 0.65 * rings) + d.vec3f(std.exp(-r * 2.4) * 0.32);
  } else if (mode < 1.5) {
    // OUTSIDE STENCIL MASK: sleek deep-navy architectural grid & subtle diagonal stripes
    const gp = std.abs(std.fract(p * 4.5 + d.vec2f(0.5)) - d.vec2f(0.5));
    const gridLine = 1.0 - std.smoothstep(0.015, 0.045, std.min(gp.x, gp.y));
    const diag = 0.5 + 0.5 * std.sin((p.x + p.y) * 14.0 - t * 1.5);
    const bg = d.vec3f(0.035, 0.055, 0.115) + d.vec3f(0.02, 0.04, 0.075) * diag;
    const vign = std.clamp(1.15 - r * 0.3, 0.48, 1.0);
    outCol = (bg + d.vec3f(0.14, 0.34, 0.56) * (gridLine * 0.58)) * vign;
  } else {
    // PASS 4: Crisp glowing cyan stencil boundary outline
    const pulse = 0.8 + 0.2 * std.sin(t * 4.0);
    outCol = d.vec3f(0.35, 0.94, 1.0) * pulse;
  }

  return d.vec4f(std.clamp(outCol, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
});
