/**
 * Official TypeGPU Example Port: algorithms/jump-flood-voronoi
 * Source: TypeGPU/apps/typegpu-docs/src/examples/algorithms/jump-flood-voronoi/index.ts
 *
 * Real 8-Pass GPU Jump Flood Algorithm (JFA) Voronoi & Signed Distance Field on PS3 RSX:
 *   - Pass 0 (`jfa_seed` -> RTT_A 256x256): Rasterizes 28 animated seed quads in one draw call,
 *     encoding exact (seedX, seedY, seedId, valid=1.0) into RGBA8.
 *   - Passes 1..8 (`jfa_step`, ping-pong RTT_A <-> RTT_B): Runs 8 hardware RSX RTT passes with
 *     step sizes 128, 64, 32, 16, 8, 4, 2, 1, executing the classic 3x3 JFA closest-seed search.
 *   - Final Pass (`jfa_display`, native 1080p): Renders vivid TypeGPU Voronoi cells with crisp
 *     anti-aliased borders, seed markers, and animated Euclidean SDF iso-distance contour rings!
 */
import { d, std, tgpu } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

export const JfaStepUniforms = d.struct({
  stepUv: d.f32,
  aspect: d.f32,
  pad0: d.f32,
  pad1: d.f32,
});

export const JfaDisplayUniforms = d.struct({
  aspect: d.f32,
  time: d.f32,
  viewMode: d.f32, // 0=Voronoi+Contours, 1=Pure Voronoi, 2=Distance Field
  texelSize: d.f32,
});

const stepU = tgpu.uniform(JfaStepUniforms, 'fragment');
const dispU = tgpu.uniform(JfaDisplayUniforms, 'fragment');
const jfaTex = tgpu.texture2d();
const nearSamp = tgpu.sampler();

// ---------------- Pass 0: Rasterize Animated Seed Points -> RTT_A (256x256) ----------------

export const jfaSeedVert = tgpu.vertexFn({
  in: {
    pos: d.vec2f,
    seedInfo: d.vec3f, // (seedX, seedY, seedId)
  },
  out: {
    position: d.builtin.position,
    seedInfo: d.vec3f,
  },
})(({ pos, seedInfo }) => {
  'use gpu';
  return {
    position: d.vec4f(pos.x, pos.y, 0.0, 1.0),
    seedInfo,
  };
});

export const jfaSeedFrag = tgpu.fragmentFn({
  in: {
    seedInfo: d.vec3f,
  },
  out: d.vec4f,
})(({ seedInfo }) => {
  'use gpu';
  return d.vec4f(seedInfo.x, seedInfo.y, seedInfo.z, 1.0);
});

// ---------------- Shared Fullscreen Triangle Vertex Shader ----------------

export const fullscreenVert = tgpu.vertexFn({
  in: { vid: d.builtin.vertexIndex },
  out: { position: d.builtin.position, uv: d.vec2f },
})(({ vid }) => {
  'use gpu';
  const positions = [d.vec2f(-1.0, -1.0), d.vec2f(3.0, -1.0), d.vec2f(-1.0, 3.0)];
  const uvs = [d.vec2f(0.0, 1.0), d.vec2f(2.0, 1.0), d.vec2f(0.0, -1.0)];
  return {
    position: d.vec4f(positions[vid], 0.0, 1.0),
    uv: uvs[vid],
  };
});

// ---------------- Passes 1..8: 3x3 Jump Flood Step (128 -> 64 -> ... -> 1) ----------------

export const jfaStepFrag = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})(({ uv }) => {
  'use gpu';
  const step = stepU.$.stepUv;
  const asp = d.vec2f(stepU.$.aspect, 1.0);

  let best = d.vec4f(0.0, 0.0, 0.0, 0.0);
  let bestD2 = 1000.0;

  // Classic 3x3 JFA neighbor search (hardware CLAMP_TO_EDGE handles borders cleanly)
  tgpu.unroll(3, (iy) => {
    tgpu.unroll(3, (ix) => {
      const q = uv + d.vec2f((ix - 1.0) * step, (iy - 1.0) * step);
      const s = std.textureSample(jfaTex, nearSamp, q);
      if (s.a > 0.5) {
        const diff = (uv - s.xy) * asp;
        const d2 = std.dot(diff, diff);
        if (d2 < bestD2) {
          bestD2 = d2;
          best = s;
        }
      }
    });
  });

  return best;
});

// ---------------- Final Pass: 1080p Voronoi Mosaic + SDF Distance Contours ----------------

function seedPalette(id: number): d.v3f {
  'use gpu';
  // Vibrant TypeGPU violet/indigo/cyan/magenta/amber cosine palette
  const a = d.vec3f(0.50, 0.42, 0.64);
  const b = d.vec3f(0.46, 0.38, 0.36);
  const c = d.vec3f(1.0, 1.0, 0.85);
  const ph = d.vec3f(0.05, 0.32, 0.58);
  return std.clamp(a + b * std.cos((c * id + ph) * 6.2831853), d.vec3f(0.08), d.vec3f(0.98));
}

export const jfaDisplayFrag = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})(({ uv }) => {
  'use gpu';
  const s = std.textureSample(jfaTex, nearSamp, uv);
  const ts = dispU.$.texelSize;
  const sR = std.textureSample(jfaTex, nearSamp, uv + d.vec2f(ts, 0.0));
  const sL = std.textureSample(jfaTex, nearSamp, uv - d.vec2f(ts, 0.0));
  const sU = std.textureSample(jfaTex, nearSamp, uv + d.vec2f(0.0, ts));
  const sD = std.textureSample(jfaTex, nearSamp, uv - d.vec2f(0.0, ts));

  // Crisp Voronoi cell edge detection across nearest JFA neighbors
  const diffId =
    std.abs(s.z - sR.z) +
    std.abs(s.z - sL.z) +
    std.abs(s.z - sU.z) +
    std.abs(s.z - sD.z);
  const isBorder = std.smoothstep(0.008, 0.022, diffId);

  // Exact aspect-corrected Euclidean distance to closest seed
  const diff = (uv - s.xy) * d.vec2f(dispU.$.aspect, 1.0);
  const dist = std.length(diff);
  const fwDist = std.max(std.fwidth(dist), 0.002);

  // Animated SDF iso-distance contour rings with hardware fwidth anti-aliasing
  const ringPhase = std.abs(std.fract(dist * 18.0 - dispU.$.time * 0.45) - 0.5);
  const contour = 1.0 - std.smoothstep(0.03, 0.03 + fwDist * 22.0, ringPhase);

  // Seed dot marker (hero seed #0 has seedId < 0.03 and glows gold)
  const isHero = 1.0 - std.step(0.035, s.z);
  const dotRadius = std.mix(0.011, 0.018, isHero);
  const dotMask = 1.0 - std.smoothstep(dotRadius - 0.003, dotRadius + 0.003, dist);
  const dotRing = 1.0 - std.smoothstep(0.002, 0.005, std.abs(dist - (dotRadius + 0.007)));

  const baseCell = seedPalette(s.z);
  const shadedCell = baseCell * (1.12 - std.clamp(dist * 1.45, 0.0, 0.45));

  let col = shadedCell;
  if (dispU.$.viewMode < 0.5) {
    // Mode 0: Voronoi + Animated SDF Contours
    col = std.mix(shadedCell, shadedCell * 1.38 + d.vec3f(0.10, 0.14, 0.20), contour * 0.36);
    col = std.mix(col, d.vec3f(0.06, 0.07, 0.14), isBorder * 0.82);
  } else if (dispU.$.viewMode < 1.5) {
    // Mode 1: Pure Crisp Voronoi Mosaic
    col = std.mix(shadedCell * 1.05, d.vec3f(0.96, 0.94, 1.0), isBorder * 0.72);
  } else {
    // Mode 2: Euclidean Signed Distance Field (SDF) Heatmap + Iso-Contours
    const t = std.clamp(dist * 2.4, 0.0, 1.0);
    const sdfCol = std.mix(
      std.mix(d.vec3f(1.0, 0.88, 0.22), d.vec3f(0.92, 0.18, 0.56), std.clamp(t * 2.0, 0.0, 1.0)),
      d.vec3f(0.08, 0.12, 0.36),
      std.clamp(t * 2.0 - 1.0, 0.0, 1.0),
    );
    col = std.mix(sdfCol, d.vec3f(0.98, 0.99, 1.0), contour * 0.58);
    col = std.mix(col, d.vec3f(0.04, 0.95, 1.0), isBorder * 0.45);
  }

  const markerCol = std.mix(d.vec3f(0.98, 0.98, 1.0), d.vec3f(1.0, 0.86, 0.16), isHero);
  col = std.mix(col, d.vec3f(0.05, 0.06, 0.10), dotRing * 0.75);
  col = std.mix(col, markerCol, dotMask);
  return d.vec4f(std.clamp(col, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
});
