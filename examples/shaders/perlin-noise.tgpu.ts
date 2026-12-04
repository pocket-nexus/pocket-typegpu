// Official TypeGPU Example: rendering/perlin-noise (written in native 'use gpu' TS)
// Uses compile-time `tgpu.unroll(3, ...)` multi-octave animated gradient Perlin noise
// plus official TypeGPU exponential & tanh sharpening modes.
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const FpUniforms = d.struct({
  time: d.f32,
  aspect: d.f32,
  gridSize: d.f32,
  sharpness: d.f32,
  sharpenMode: d.f32,
  paletteMode: d.f32,
  pad0: d.f32,
  pad1: d.f32,
});

const u = tgpu.uniform(FpUniforms, 'fragment');

const OCTAVES = 3;

function hash22(p: d.v2f): d.v2f {
  'use gpu';
  const h = d.vec2f(
    std.dot(p, d.vec2f(127.1, 311.7)),
    std.dot(p, d.vec2f(269.5, 183.3)),
  );
  return std.fract(std.sin(h) * 43758.5453) * 6.2831853;
}

function gradDot(cell: d.v2f, frac: d.v2f, off: d.v2f, phase: number): number {
  'use gpu';
  const angle = hash22(cell + off).x + phase;
  const g = d.vec2f(std.cos(angle), std.sin(angle));
  return std.dot(g, frac - off);
}

function perlin2dAnim(p: d.v2f, phase: number): number {
  'use gpu';
  const i = std.floor(p);
  const f = std.fract(p);
  // Quintic Perlin fade: f^3 * (f * (6f - 15) + 10)
  const w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

  const n00 = gradDot(i, f, d.vec2f(0.0, 0.0), phase);
  const n10 = gradDot(i, f, d.vec2f(1.0, 0.0), phase);
  const n01 = gradDot(i, f, d.vec2f(0.0, 1.0), phase);
  const n11 = gradDot(i, f, d.vec2f(1.0, 1.0), phase);

  const nx0 = std.mix(n00, n10, w.x);
  const nx1 = std.mix(n01, n11, w.x);
  return std.mix(nx0, nx1, w.y) * 1.4142;
}

const exponentialSharpen = tgpu.fn([d.f32, d.f32], d.f32)((n, sharpness) => {
  'use gpu';
  return std.sign(n) * std.pow(std.max(std.abs(n), 0.0001), 1.0 - sharpness);
});

const tanhSharpen = tgpu.fn([d.f32, d.f32], d.f32)((n, sharpness) => {
  'use gpu';
  return std.tanh(n * (1.0 + sharpness * 10.0));
});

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
  const suv = d.vec2f(uv.x * u.$.aspect, uv.y) * u.$.gridSize;

  let total = 0.0;
  let amp = 0.62;
  let freq = 1.0;
  let norm = 0.0;

  // Compile-time unrolled 3-octave animated Perlin FBM
  tgpu.unroll(OCTAVES, (oct) => {
    total += perlin2dAnim(suv * freq + d.vec2f(oct * 3.7, oct * 1.9), u.$.time * (1.0 + oct * 0.45)) * amp;
    norm += amp;
    freq *= 2.02;
    amp *= 0.48;
  });

  const n = total / norm;

  // Apply official TypeGPU exponential vs tanh sharpening
  let sharp = 0.0;
  if (u.$.sharpenMode < 0.5) {
    sharp = exponentialSharpen(n, u.$.sharpness);
  } else {
    sharp = tanhSharpen(n, u.$.sharpness);
  }

  const n01 = std.saturate(sharp * 0.5 + 0.5);

  // Subtle topographic iso-contour lines using hardware fwidth
  const contour = std.abs(std.fract(n01 * 8.0) - 0.5);
  const cw = std.max(std.fwidth(n01 * 8.0), 0.002);
  const line = 1.0 - std.smoothstep(0.0, cw * 1.4, contour);

  let dark = d.vec3f(0.0, 0.2, 1.0);
  let light = d.vec3f(1.0, 0.3, 0.5);
  if (u.$.paletteMode > 0.5 && u.$.paletteMode < 1.5) {
    dark = d.vec3f(0.02, 0.14, 0.24);
    light = d.vec3f(0.18, 0.96, 0.72);
  } else if (u.$.paletteMode >= 1.5) {
    dark = d.vec3f(0.1, 0.04, 0.22);
    light = d.vec3f(1.0, 0.72, 0.16);
  }

  const col = std.mix(dark, light, n01) + d.vec3f(0.12, 0.14, 0.18) * line;
  return d.vec4f(col, 1.0);
});
