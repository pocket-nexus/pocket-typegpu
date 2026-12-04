/**
 * Official TypeGPU Example Port: image-processing/blur
 * Source: TypeGPU/apps/typegpu-docs/src/examples/image-processing/blur/index.ts
 *
 * Real 3-Pass Separable Offscreen RTT Gaussian Blur on PlayStation 3 RSX:
 *   - Pass 1 (`blur_scene`): Renders a high-contrast animated procedural scene into RTT_A (960x540).
 *   - Pass 2 (`blur_horiz`): 9-tap horizontal Gaussian blur reading RTT_A -> RTT_B (960x540).
 *   - Pass 3 (`blur_composite`): Split-screen comparison at native 1080p:
 *       Left  = crisp Original (RTT_A, uTex0)
 *       Right = 9-tap vertical Gaussian blur of RTT_B (uTex1) = full 81-tap separable blur!
 */
import { d, std, tgpu } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

export const BlurSceneUniforms = d.struct({
  time: d.f32,
  aspect: d.f32,
  sceneMode: d.f32,
  pad: d.f32,
});

export const BlurPassUniforms = d.struct({
  texelStep: d.vec2f,
  splitX: d.f32,
  radius: d.f32,
});

const sceneU = tgpu.uniform(BlurSceneUniforms, 'fragment');
const blurU = tgpu.uniform(BlurPassUniforms, 'fragment');
const srcTex0 = tgpu.texture2d();
const srcTex1 = tgpu.texture2d();
const linSamp = tgpu.sampler();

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

// ---------------- Pass 1: Vibrant High-Contrast Source Scene -> RTT_A ----------------

function renderNeonScene(p: d.v2f, t: number): d.v3f {
  'use gpu';
  let col = d.vec3f(0.04, 0.05, 0.11);
  {
    const f = std.abs(std.fract(p * 7.5 + d.vec2f(0.5)) - d.vec2f(0.5));
    const gridLine = std.max(
      1.0 - std.smoothstep(0.018, 0.042, f.x),
      1.0 - std.smoothstep(0.018, 0.042, f.y),
    );
    col = std.mix(col, d.vec3f(0.18, 0.28, 0.48), gridLine * 0.65);
  }
  {
    const ca = std.cos(t * 0.65);
    const sa = std.sin(t * 0.65);
    const dDiamond = std.abs(p.x * ca - p.y * sa) + std.abs(p.x * sa + p.y * ca);
    const diaRing = 1.0 - std.smoothstep(0.012, 0.028, std.abs(dDiamond - 0.34));
    const diaInner = 1.0 - std.smoothstep(0.008, 0.020, std.abs(dDiamond - 0.19));
    col = col + d.vec3f(0.12, 0.92, 1.0) * (diaRing * 1.15) + d.vec3f(1.0, 0.85, 0.18) * (diaInner * 1.05);
  }
  {
    const o1 = d.vec2f(std.cos(t * 0.9) * 0.44, std.sin(t * 0.9) * 0.24);
    const d1 = std.length(p - o1);
    const d2 = std.length(p + o1);
    col = std.mix(col, d.vec3f(1.0, 0.18, 0.58), 1.0 - std.smoothstep(0.075, 0.088, d1));
    col = std.mix(col, d.vec3f(0.15, 0.98, 0.52), 1.0 - std.smoothstep(0.075, 0.088, d2));
    const rings =
      (1.0 - std.smoothstep(0.006, 0.015, std.abs(d1 - 0.11))) +
      (1.0 - std.smoothstep(0.006, 0.015, std.abs(d2 - 0.11)));
    col = col + d.vec3f(1.0, 0.96, 0.98) * (rings * 0.95);
  }
  {
    const o3 = d.vec2f(std.cos(t * 0.7 + 1.8) * 0.56, std.sin(t * 1.1 + 1.2) * 0.28);
    col = std.mix(col, d.vec3f(1.0, 0.62, 0.10), 1.0 - std.smoothstep(0.062, 0.075, std.length(p - o3)));
    col = std.mix(col, d.vec3f(0.55, 0.38, 1.0), 1.0 - std.smoothstep(0.062, 0.075, std.length(p + o3)));
  }
  const stripe = std.step(0.86, std.fract((p.x + p.y) * 9.0 + t * 0.25)) * std.smoothstep(0.45, 0.72, std.length(p));
  col = col + d.vec3f(0.95, 0.32, 0.85) * (stripe * 0.55);
  return std.clamp(col, d.vec3f(0.0), d.vec3f(1.0));
}

export const sceneFrag = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})(({ uv }) => {
  'use gpu';
  const t = sceneU.$.time;
  const p = d.vec2f((uv.x - 0.5) * sceneU.$.aspect, 0.5 - uv.y);

  // Scene 0: Neon Geometric
  if (sceneU.$.sceneMode < 0.5) {
    return d.vec4f(renderNeonScene(p, t), 1.0);
  }

  // Scene 1: High-Frequency Checkerboard + Sharp Colored Geometric Primitives
  if (sceneU.$.sceneMode < 1.5) {
    const cg = std.floor((p + d.vec2f(t * 0.08, 0.0)) * 12.0);
    const chk = std.fract((cg.x + cg.y) * 0.5) * 2.0;
    let col = std.mix(d.vec3f(0.07, 0.09, 0.15), d.vec3f(0.88, 0.91, 0.96), chk);
    col = std.mix(col, d.vec3f(0.98, 0.24, 0.32), 1.0 - std.smoothstep(-0.004, 0.004, std.max(std.abs(p.x + 0.38) - 0.17, std.abs(p.y) - 0.17)));
    col = std.mix(col, d.vec3f(0.14, 0.78, 0.98), 1.0 - std.smoothstep(-0.004, 0.004, std.max(std.abs(p.x - 0.38) - 0.17, std.abs(p.y) - 0.17)));
    col = std.mix(col, d.vec3f(1.0, 0.82, 0.12), 1.0 - std.smoothstep(-0.004, 0.004, std.length(p) - 0.21));
    col = std.mix(col, d.vec3f(0.05, 0.06, 0.10), 1.0 - std.smoothstep(0.005, 0.012, std.abs(std.length(p) - 0.27)));
    return d.vec4f(col, 1.0);
  }

  // Scene 2: Vivid SMPTE-Style Color Bars + Sharp Reticles
  const bx = std.fract(uv.x + t * 0.03);
  let bar = d.vec3f(0.95, 0.95, 0.95);
  if (bx < 0.143) {
    bar = d.vec3f(0.95, 0.95, 0.95);
  } else if (bx < 0.286) {
    bar = d.vec3f(0.96, 0.86, 0.12);
  } else if (bx < 0.429) {
    bar = d.vec3f(0.10, 0.88, 0.92);
  } else if (bx < 0.571) {
    bar = d.vec3f(0.16, 0.86, 0.28);
  } else if (bx < 0.714) {
    bar = d.vec3f(0.92, 0.18, 0.84);
  } else if (bx < 0.857) {
    bar = d.vec3f(0.95, 0.18, 0.22);
  } else {
    bar = d.vec3f(0.16, 0.30, 0.96);
  }
  const bull = 1.0 - std.smoothstep(0.006, 0.013, std.abs(std.fract(std.length(p) * 8.0) - 0.5));
  const cross = std.max(
    1.0 - std.smoothstep(0.003, 0.008, std.abs(p.x)),
    1.0 - std.smoothstep(0.003, 0.008, std.abs(p.y)),
  );
  const col = std.mix(bar * 0.88, d.vec3f(0.04, 0.05, 0.08), std.clamp(bull * 0.75 + cross * 0.65, 0.0, 1.0));
  return d.vec4f(col, 1.0);
});

// ---------------- Pass 2: 9-Tap Horizontal Separable Gaussian Blur (RTT_A -> RTT_B) ----------------

export const blurHorizFrag = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})(({ uv }) => {
  'use gpu';
  const step = blurU.$.texelStep;
  let acc = std.textureSample(srcTex0, linSamp, uv).rgb * 0.20236;
  acc = acc + std.textureSample(srcTex0, linSamp, uv + step * 1.0).rgb * 0.17904;
  acc = acc + std.textureSample(srcTex0, linSamp, uv - step * 1.0).rgb * 0.17904;
  acc = acc + std.textureSample(srcTex0, linSamp, uv + step * 2.0).rgb * 0.12401;
  acc = acc + std.textureSample(srcTex0, linSamp, uv - step * 2.0).rgb * 0.12401;
  acc = acc + std.textureSample(srcTex0, linSamp, uv + step * 3.0).rgb * 0.06723;
  acc = acc + std.textureSample(srcTex0, linSamp, uv - step * 3.0).rgb * 0.06723;
  acc = acc + std.textureSample(srcTex0, linSamp, uv + step * 4.0).rgb * 0.02853;
  acc = acc + std.textureSample(srcTex0, linSamp, uv - step * 4.0).rgb * 0.02853;
  return d.vec4f(acc, 1.0);
});

// ---------------- Pass 3: 9-Tap Vertical Gaussian + Split-Screen Original|Blur Composite ----------------

export const blurCompositeFrag = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})(({ uv }) => {
  'use gpu';
  const split = blurU.$.splitX;
  const distLine = std.abs(uv.x - split);

  // Crisp bright split-screen divider bar
  if (distLine < 0.0018) {
    return d.vec4f(0.95, 0.98, 1.0, 1.0);
  }

  // Left half: Original crisp scene from RTT_A (uTex0)
  if (uv.x < split) {
    const orig = std.textureSample(srcTex0, linSamp, uv).rgb;
    return d.vec4f(orig, 1.0);
  }

  // Right half: 9-tap vertical Gaussian blur of RTT_B (uTex1) = full 9x9 separable blur!
  const step = blurU.$.texelStep;
  let acc = std.textureSample(srcTex1, linSamp, uv).rgb * 0.20236;
  acc = acc + std.textureSample(srcTex1, linSamp, uv + step * 1.0).rgb * 0.17904;
  acc = acc + std.textureSample(srcTex1, linSamp, uv - step * 1.0).rgb * 0.17904;
  acc = acc + std.textureSample(srcTex1, linSamp, uv + step * 2.0).rgb * 0.12401;
  acc = acc + std.textureSample(srcTex1, linSamp, uv - step * 2.0).rgb * 0.12401;
  acc = acc + std.textureSample(srcTex1, linSamp, uv + step * 3.0).rgb * 0.06723;
  acc = acc + std.textureSample(srcTex1, linSamp, uv - step * 3.0).rgb * 0.06723;
  acc = acc + std.textureSample(srcTex1, linSamp, uv + step * 4.0).rgb * 0.02853;
  acc = acc + std.textureSample(srcTex1, linSamp, uv - step * 4.0).rgb * 0.02853;
  return d.vec4f(acc, 1.0);
});
