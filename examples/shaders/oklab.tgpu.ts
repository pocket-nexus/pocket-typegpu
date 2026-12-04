// Official TypeGPU Example: simple/oklab (written in native 'use gpu' TS)
// Uses built-in `@typegpu/color` Oklab math (`oklabToRgb`, `rgbToOklab`, `oklabToLinearRgb`)
// to compare perceptually uniform Oklab gradients vs sRGB gradients side-by-side with
// the official Oklab Lightness x Chroma hue gamut slice!
import { oklabToLinearRgb, oklabToRgb, rgbToOklab } from '@typegpu/color';
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const FpUniforms = d.struct({
  hue: d.f32,
  aspect: d.f32,
  patternMode: d.f32,
  time: d.f32,
  colA: d.vec4f,
  colB: d.vec4f,
});

const u = tgpu.uniform(FpUniforms, 'fragment');

function patternOutOfGamut(uv: d.v2f, mode: number): number {
  'use gpu';
  if (mode < 0.5) {
    // Checkerboard pattern (official simple/oklab)
    const suv = std.floor(uv * 24.0);
    const s = suv.x + suv.y;
    return s - 2.0 * std.floor(s * 0.5);
  }
  if (mode < 1.5) {
    // Crisp fwidth diagonal hatching lines
    const dval = (uv.x + uv.y) * 18.0;
    const f = std.abs(std.fract(dval) - 0.5);
    const w = std.max(std.fwidth(dval), 0.002);
    return std.smoothstep(w * 0.6, w * 1.8, f);
  }
  return 1.0;
}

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
  // Left 56% of screen: Split-screen Oklab (top) vs sRGB (bottom) perceptual gradient comparison
  // Right 44% of screen: Official Oklab Lightness x Chroma Gamut Slice at current Hue
  const splitX = 0.56;
  const fwX = std.max(std.fwidth(uv.x), 0.0015);
  const fwY = std.max(std.fwidth(uv.y), 0.0015);

  // Crisp vertical divider between comparison panel and gamut slice
  if (std.abs(uv.x - splitX) < fwX * 1.8) {
    return d.vec4f(0.92, 0.95, 1.0, 1.0);
  }

  if (uv.x < splitX) {
    const t = std.saturate(uv.x / splitX);

    // Crisp horizontal divider between Top (Oklab) and Bottom (sRGB)
    if (std.abs(uv.y - 0.5) < fwY * 1.8) {
      return d.vec4f(0.95, 0.97, 1.0, 1.0);
    }

    const cA = u.$.colA.xyz;
    const cB = u.$.colB.xyz;

    if (uv.y > 0.5) {
      // TOP HALF: Perceptually uniform Oklab interpolation
      const labA = rgbToOklab(cA);
      const labB = rgbToOklab(cB);
      const labMix = std.mix(labA, labB, t);
      const rgb = oklabToRgb(labMix);

      // Subtle quantized step strip near the divider to reveal smooth lightness steps
      if (uv.y < 0.58) {
        const q = std.floor(t * 12.0) / 11.0;
        return d.vec4f(oklabToRgb(std.mix(labA, labB, q)), 1.0);
      }
      return d.vec4f(rgb, 1.0);
    }

    // BOTTOM HALF: Naive sRGB linear interpolation (notice muddy desaturated midpoint!)
    if (uv.y > 0.42) {
      const q = std.floor(t * 12.0) / 11.0;
      return d.vec4f(std.mix(cA, cB, q), 1.0);
    }
    return d.vec4f(std.mix(cA, cB, t), 1.0);
  }

  // RIGHT PANEL: Official TypeGPU Oklab (Lightness vs Chroma) Hue Slice
  const localU = (uv.x - splitX) / (1.0 - splitX);
  const localV = std.saturate(uv.y);
  const chroma = localU * 0.34;
  const lightness = localV;

  const yzDir = d.vec2f(std.cos(u.$.hue), std.sin(u.$.hue));
  const lab = d.vec3f(lightness, yzDir.x * chroma, yzDir.y * chroma);
  const linRgb = oklabToLinearRgb(lab);

  const outLo = std.any(std.lt(linRgb, d.vec3f(0.0)));
  const outHi = std.any(std.gt(linRgb, d.vec3f(1.0)));
  const outOfGamut = outLo || outHi;

  const srgb = oklabToRgb(lab);
  const pat = patternOutOfGamut(d.vec2f(localU, localV), u.$.patternMode) * 0.16 + 0.84;

  // Highlight gamut boundary contour cleanly
  const minC = std.min(linRgb.x, std.min(linRgb.y, linRgb.z));
  const maxC = std.max(linRgb.x, std.max(linRgb.y, linRgb.z));
  const gamutDist = std.min(minC, 1.0 - maxC);
  const edgeW = std.max(std.fwidth(gamutDist), 0.004);
  const boundary = 1.0 - std.smoothstep(0.0, edgeW * 1.8, std.abs(gamutDist));

  const base = std.select(srgb, srgb * pat, outOfGamut);
  const finalCol = std.mix(base, d.vec3f(1.0, 1.0, 1.0), boundary * 0.55);
  return d.vec4f(finalCol, 1.0);
});
