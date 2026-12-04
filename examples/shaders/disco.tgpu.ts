// Official TypeGPU Example: rendering/disco (written in native 'use gpu' TS)
// Combines official TypeGPU iterative neon kaleidoscope bloom patterns with
// `tgpu.unroll`, `switch` pattern dispatch, and NV40 hardware `fwidth` anti-aliased disco tiles!
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const FpUniforms = d.struct({
  time: d.f32,
  aspect: d.f32,
  pattern: d.f32,
  tileOverlay: d.f32,
  tileScale: d.f32,
  pad0: d.f32,
  pad1: d.f32,
  pad2: d.f32,
});

const u = tgpu.uniform(FpUniforms, 'fragment');

// Official TypeGPU disco cosine color palette
const palette = (t: number): d.v3f => {
  'use gpu';
  const a = d.vec3f(0.5, 0.59, 0.85);
  const b = d.vec3f(0.18, 0.42, 0.4);
  const c = d.vec3f(0.18, 0.48, 0.41);
  const e = d.vec3f(0.35, 0.13, 0.32);
  const expr = std.cos(6.28318 * (c * t + e));
  return a + b * expr;
};

const discoTileMask = (uv: d.v2f, scale: number): number => {
  'use gpu';
  const g = uv * scale;
  const f = std.abs(std.fract(g) - 0.5);
  const fw = std.max(std.fwidth(g), d.vec2f(0.002));
  const gx = std.smoothstep(0.48 - fw.x * 1.8, 0.48 + fw.x * 0.6, f.x);
  const gy = std.smoothstep(0.48 - fw.y * 1.8, 0.48 + fw.y * 0.6, f.y);
  return std.max(gx, gy);
};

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
  const v = (uv - 0.5) * 2.0;
  const origUv = d.vec2f(v.x * u.$.aspect, v.y);
  const origLen = std.length(origUv);
  const t = u.$.time;

  let aspectUv = origUv;
  let acc = d.vec3f(0.0, 0.0, 0.0);

  switch (u.$.pattern) {
    case 0.0: {
      // Official Disco Variation 1 & 3: pulsing fractal bloom rings
      const baseAngle = t * 0.35;
      const ca = std.cos(baseAngle);
      const sa = std.sin(baseAngle);
      for (let iter = 0.0; iter < 4.0; iter++) {
        const rx = aspectUv.x * ca - aspectUv.y * sa;
        const ry = aspectUv.x * sa + aspectUv.y * ca;
        aspectUv = d.vec2f(rx, ry) * (1.12 + iter * 0.05);
        aspectUv = std.fract(aspectUv * (1.22 + 0.25 * std.sin(t * 0.8 + iter * 0.4))) - 0.5;
        let rl = std.length(aspectUv) * std.exp(-origLen * 1.45);
        rl = std.abs(std.sin(rl * 7.5 + t * 1.1) / 8.0);
        const aa = std.max(std.fwidth(rl) * 1.5, 0.015);
        rl = std.smoothstep(0.0, 0.095 + aa, rl);
        const w = 0.048 / (rl + 0.015);
        const col = palette(origLen + t * 0.7 + iter * 0.06);
        acc += col * w;
      }
      break;
    }
    case 1.0: {
      // Official Disco Variation 4: diagonal mirror kaleidoscope
      aspectUv = d.vec2f(
        std.abs(std.fract(origUv.x * 1.2) - 0.5),
        std.abs(std.fract(origUv.y * 1.2) - 0.5),
      ) * 2.0 - 1.0;
      const mLen = std.length(aspectUv);
      for (let iter = 0.0; iter < 4.0; iter++) {
        const ang = t * (0.4 + iter * 0.12) + iter * 0.9;
        const ca = std.cos(ang);
        const sa = std.sin(ang);
        aspectUv = d.vec2f(aspectUv.x * ca - aspectUv.y * sa, aspectUv.x * sa + aspectUv.y * ca) * (1.1 + iter * 0.07);
        aspectUv = std.fract(aspectUv * (1.25 + iter * 0.15)) - 0.5;
        let rl = std.length(aspectUv) * std.exp(-mLen * 1.25);
        rl = std.abs(std.sin(rl * (7.2 + iter * 0.8) + t * 1.15) / 8.0);
        rl = std.smoothstep(0.0, 0.105, rl);
        const w = 0.055 / (rl + 0.015);
        acc += palette(mLen + t * 0.65 + iter * 0.05) * w;
      }
      break;
    }
    default: {
      // Official Disco Variation 5: vortex swirl distortion
      for (let iter = 0.0; iter < 3.0; iter++) {
        const radius = std.length(aspectUv) + 0.001;
        const ang = radius * (6.5 + iter * 1.8) - t * (1.4 + iter * 0.2);
        const ca = std.cos(ang);
        const sa = std.sin(ang);
        aspectUv = d.vec2f(aspectUv.x * ca - aspectUv.y * sa, aspectUv.x * sa + aspectUv.y * ca) * (-0.85 - iter * 0.07);
        aspectUv = std.fract(aspectUv) - 0.5;
        let rl = std.length(aspectUv) * std.exp(-origLen * (0.45 + iter * 0.1));
        rl = std.abs(std.sin(rl * (6.0 + iter) + t) / 8.0);
        rl = std.smoothstep(0.0, 0.1, rl);
        const w = 0.072 / (rl + 0.018);
        acc += palette(origLen + t * 0.85 + iter * 0.08) * w;
      }
      break;
    }
  }

  // Soft filmic tone curve so neon disco peaks glow richly without harsh clipping
  let color = acc / (acc + d.vec3f(1.35));

  // Hardware fwidth crisp anti-aliased disco dance-floor tile grid & cell pulse
  if (u.$.tileOverlay > 0.5) {
    const gridUv = origUv * u.$.tileScale;
    const cellId = std.floor(gridUv);
    const pulse = 0.65 + 0.35 * std.sin(t * 2.6 + std.dot(cellId, d.vec2f(1.7, 2.3)));
    const grout = discoTileMask(origUv, u.$.tileScale);
    const tileTint = palette(std.dot(cellId, d.vec2f(0.11, 0.17)) + t * 0.25);
    color = std.mix(color * (0.78 + 0.38 * pulse) + tileTint * 0.14 * pulse, d.vec3f(0.04, 0.03, 0.08), grout * 0.85);
  }

  return d.vec4f(std.saturate(color), 1.0);
});
