/**
 * Official TypeGPU Example Port: rendering/radiance-cascades
 * Source: TypeGPU/apps/typegpu-docs/src/examples/rendering/radiance-cascades/index.ts
 *
 * Real Multi-Cascade 2D Global Illumination (Radiance Cascades) on PlayStation 3 RSX:
 *   - Pass 1 (`rc_scene` -> RTT_SCENE 256x256): Renders colorful emissive lights (warm gold sun,
 *     magenta neon bar, cyan orb, interactive glowing cursor orb) and dark occluder walls/pillars
 *     (RGB = emission, A = opacity/occluder).
 *   - Pass 2 (`rc_cascade_hi` -> RTT_C1 128x128): Coarse far-field cascade packed as a 4x4 grid of
 *     16 angular bins (32x32 spatial probes each), marching outer intervals [t1..t2] through
 *     RTT_SCENE to capture distant emitters & occlusion.
 *   - Pass 3 (`rc_cascade_lo` -> RTT_C0 192x192): Near-field cascade marching inner intervals
 *     [0..t1] across all 16 angular bins and bilinearly merging RTT_C1 far-field radiance for rays
 *     that do not hit a near occluder — yielding smooth penumbra-accurate 2D Global Illumination!
 *   - Pass 4 (`rc_display`, native 1080p): Composites crisp 1080p emitters + dark occluders +
 *     merged GI light field with ACES filmic tone mapping and Full-GI vs Direct-Only toggle.
 */
import { sdBox2d, sdDisk } from '@typegpu/sdf';
import { d, std, tgpu } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

export const RcUniforms = d.struct({
  cursorPos: d.vec2f,
  aspect: d.f32,
  time: d.f32,
  layoutMode: d.f32, // 0=Prismatic Gallery, 1=Double-Slit Prism, 2=Orbital Temple
  giMode: d.f32,     // 0=Full Radiance Cascades GI, 1=Direct-Only comparison
  pad0: d.f32,
  pad1: d.f32,
});

const rcU = tgpu.uniform(RcUniforms, 'fragment');
const sceneTex = tgpu.texture2d();
const cascadeTex = tgpu.texture2d();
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

/** Evaluates scene emitters & occluders: returns vec4(emission.rgb, signedDist). */
function evalScene(uv: d.v2f): d.v4f {
  'use gpu';
  const asp = d.vec2f(rcU.$.aspect, 1.0);
  const p = (uv - d.vec2f(0.5, 0.5)) * asp;
  const cur = (rcU.$.cursorPos - d.vec2f(0.5, 0.5)) * asp;
  const t = rcU.$.time;

  let minD = 10.0;
  let col = d.vec3f(0.0, 0.0, 0.0);

  // Interactive glowing cursor orb (present in all 3 layouts)
  {
    const dCur = sdDisk(p - cur, 0.044);
    if (dCur < minD) {
      minD = dCur;
      col = d.vec3f(0.35, 1.0, 0.82) * 1.15;
    }
  }

  if (rcU.$.layoutMode < 0.5) {
    // Layout 0: Prismatic Gallery (warm gold sun, magenta neon bar, cyan orb, dark pillars)
    const sunPos = d.vec2f(-0.48 + std.sin(t * 0.45) * 0.05, -0.22 + std.cos(t * 0.6) * 0.04);
    const dSun = sdDisk(p - sunPos, 0.072);
    if (dSun < minD) { minD = dSun; col = d.vec3f(1.0, 0.72, 0.16) * 1.2; }

    const barPos = d.vec2f(0.54, -0.14 + std.sin(t * 0.5) * 0.05);
    const dBar = sdBox2d(p - barPos, d.vec2f(0.026, 0.19));
    if (dBar < minD) { minD = dBar; col = d.vec3f(1.0, 0.12, 0.62) * 1.25; }

    const cyanPos = d.vec2f(-0.44, 0.28);
    const dCyan = sdDisk(p - cyanPos, 0.062);
    if (dCyan < minD) { minD = dCyan; col = d.vec3f(0.10, 0.86, 1.0) * 1.18; }

    // Dark occluder walls & central circular pillar
    const dWall1 = sdBox2d(p - d.vec2f(-0.18, -0.05), d.vec2f(0.032, 0.21));
    if (dWall1 < minD) { minD = dWall1; col = d.vec3f(0.0, 0.0, 0.0); }

    const dWall2 = sdBox2d(p - d.vec2f(0.24, 0.18), d.vec2f(0.19, 0.030));
    if (dWall2 < minD) { minD = dWall2; col = d.vec3f(0.0, 0.0, 0.0); }

    const dPillar = sdDisk(p - d.vec2f(0.14, -0.14), 0.075);
    if (dPillar < minD) { minD = dPillar; col = d.vec3f(0.0, 0.0, 0.0); }
  } else if (rcU.$.layoutMode < 1.5) {
    // Layout 1: Double-Slit Prism Chamber (RGB beams casting crisp colored penumbras)
    const dR = sdDisk(p - d.vec2f(-0.56, -0.24), 0.064);
    if (dR < minD) { minD = dR; col = d.vec3f(1.0, 0.20, 0.12) * 1.25; }

    const dG = sdDisk(p - d.vec2f(-0.56, 0.0), 0.064);
    if (dG < minD) { minD = dG; col = d.vec3f(0.16, 1.0, 0.36) * 1.2; }

    const dB = sdDisk(p - d.vec2f(-0.56, 0.24), 0.064);
    if (dB < minD) { minD = dB; col = d.vec3f(0.18, 0.56, 1.0) * 1.25; }

    // Slit wall segments
    const dS1 = sdBox2d(p - d.vec2f(-0.14, -0.32), d.vec2f(0.026, 0.14));
    if (dS1 < minD) { minD = dS1; col = d.vec3f(0.0, 0.0, 0.0); }

    const dS2 = sdBox2d(p - d.vec2f(-0.14, 0.0), d.vec2f(0.026, 0.085));
    if (dS2 < minD) { minD = dS2; col = d.vec3f(0.0, 0.0, 0.0); }

    const dS3 = sdBox2d(p - d.vec2f(-0.14, 0.32), d.vec2f(0.026, 0.14));
    if (dS3 < minD) { minD = dS3; col = d.vec3f(0.0, 0.0, 0.0); }

    const dMid = sdDisk(p - d.vec2f(0.28, std.sin(t * 0.7) * 0.12), 0.088);
    if (dMid < minD) { minD = dMid; col = d.vec3f(0.0, 0.0, 0.0); }
  } else {
    // Layout 2: Orbital Temple (blazing center sun + 4 orbiting pillars + neon corners)
    const dCenter = sdDisk(p, 0.072);
    if (dCenter < minD) { minD = dCenter; col = d.vec3f(1.0, 0.80, 0.28) * 1.25; }

    const dTL = sdBox2d(p - d.vec2f(-0.62, -0.28), d.vec2f(0.032, 0.11));
    if (dTL < minD) { minD = dTL; col = d.vec3f(0.12, 0.88, 1.0) * 1.15; }

    const dBR = sdBox2d(p - d.vec2f(0.62, 0.28), d.vec2f(0.032, 0.11));
    if (dBR < minD) { minD = dBR; col = d.vec3f(1.0, 0.16, 0.72) * 1.15; }

    const a0 = t * 0.45;
    const ca = std.cos(a0);
    const sa = std.sin(a0);
    const o1 = d.vec2f(ca * 0.24, sa * 0.24);
    const o2 = d.vec2f(-sa * 0.24, ca * 0.24);

    const dP1 = sdDisk(p - o1, 0.048);
    if (dP1 < minD) { minD = dP1; col = d.vec3f(0.0, 0.0, 0.0); }
    const dP2 = sdDisk(p + o1, 0.048);
    if (dP2 < minD) { minD = dP2; col = d.vec3f(0.0, 0.0, 0.0); }
    const dP3 = sdDisk(p - o2, 0.048);
    if (dP3 < minD) { minD = dP3; col = d.vec3f(0.0, 0.0, 0.0); }
    const dP4 = sdDisk(p + o2, 0.048);
    if (dP4 < minD) { minD = dP4; col = d.vec3f(0.0, 0.0, 0.0); }
  }

  return d.vec4f(col.x, col.y, col.z, minD);
}

// ---------------- Pass 1: Scene Emitters & Occluders -> RTT_SCENE (256x256) ----------------

export const rcSceneFrag = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})(({ uv }) => {
  'use gpu';
  const hit = evalScene(uv);
  const solid = 1.0 - std.smoothstep(-0.004, 0.004, hit.w);
  const rgb = std.clamp(hit.xyz * solid, d.vec3f(0.0), d.vec3f(1.0));
  return d.vec4f(rgb.x, rgb.y, rgb.z, solid);
});

// ---------------- Pass 2: Far-Field Cascade C1 -> RTT_C1 (128x128, 4x4 Angular Tiles) ----------------

function marchFarRay(probeUv: d.v2f, angle: number, invAspect: number): d.v4f {
  'use gpu';
  const dir = d.vec2f(std.cos(angle) * invAspect, std.sin(angle));
  let rgb = d.vec3f(0.0, 0.0, 0.0);
  let trans = 1.0;
  let dist = 0.115;

  for (let s = 0; s < 14; s++) {
    const q = probeUv + dir * dist;
    if (q.x < 0.0 || q.x > 1.0 || q.y < 0.0 || q.y > 1.0) {
      break;
    }
    const tex = std.textureSample(sceneTex, linSamp, q);
    if (tex.a > 0.35) {
      rgb = tex.rgb;
      trans = 0.0;
      break;
    }
    dist += 0.044;
  }
  return d.vec4f(rgb.x, rgb.y, rgb.z, trans);
}

export const rcCascadeHiFrag = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})(({ uv }) => {
  'use gpu';
  // 4x4 angular tile atlas (16 angular bins x 32x32 spatial probes)
  const tile = std.floor(uv * 4.0);
  const binIdx = tile.y * 4.0 + tile.x;
  const probeUv = std.fract(uv * 4.0);
  const invAsp = 1.0 / rcU.$.aspect;
  const binSpan = 6.2831853 / 16.0;

  // 2 angular sub-rays per far-field bin for smooth soft-shadow penumbras
  const r0 = marchFarRay(probeUv, (binIdx + 0.25) * binSpan, invAsp);
  const r1 = marchFarRay(probeUv, (binIdx + 0.75) * binSpan, invAsp);
  const avg = (r0 + r1) * 0.5;
  return d.vec4f(std.clamp(avg.xyz, d.vec3f(0.0), d.vec3f(1.0)), avg.w);
});

// ---------------- Pass 3: Near-Field Cascade C0 + Bilinear Merge -> RTT_C0 (192x192) ----------------

export const rcCascadeLoFrag = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})(({ uv }) => {
  'use gpu';
  const invAsp = 1.0 / rcU.$.aspect;
  const binSpan = 6.2831853 / 16.0;
  const probePx = std.clamp(uv * 32.0, d.vec2f(0.5, 0.5), d.vec2f(31.5, 31.5));

  let totalRgb = d.vec3f(0.0, 0.0, 0.0);

  for (let b = 0; b < 16; b++) {
    const bf = d.f32(b);
    const by = std.floor(bf * 0.25);
    const bx = bf - by * 4.0;
    const ang = (bf + 0.5) * binSpan;
    const dir = d.vec2f(std.cos(ang) * invAsp, std.sin(ang));

    let rayRgb = d.vec3f(0.0, 0.0, 0.0);
    let trans = 1.0;

    // 6-step unrolled near-field march [0.012..0.118] in RTT_SCENE
    tgpu.unroll(6, (k) => {
      if (trans > 0.5) {
        const tStep = 0.012 + k * 0.021;
        const q = uv + dir * tStep;
        if (q.x >= 0.0 && q.x <= 1.0 && q.y >= 0.0 && q.y <= 1.0) {
          const s = std.textureSample(sceneTex, linSamp, q);
          if (s.a > 0.35) {
            rayRgb = s.rgb;
            trans = 0.0;
          }
        }
      }
    });

    // Bilinearly merge far-field Cascade C1 radiance for unoccluded rays!
    if (trans > 0.5 && rcU.$.giMode < 0.5) {
      const c1Uv = (d.vec2f(bx, by) * 32.0 + probePx) * (1.0 / 128.0);
      const farRad = std.textureSample(cascadeTex, linSamp, c1Uv);
      rayRgb = rayRgb + farRad.rgb * trans;
    }

    totalRgb = totalRgb + rayRgb;
  }

  const irr = totalRgb * (2.6 / 16.0);
  return d.vec4f(std.clamp(irr, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
});

// ---------------- Pass 4: Crisp 1080p ACES Filmic Composite ----------------

function acesFilm(x: d.v3f): d.v3f {
  'use gpu';
  const num = x * (x * 2.51 + d.vec3f(0.03));
  const den = x * (x * 2.43 + d.vec3f(0.59)) + d.vec3f(0.14);
  return std.clamp(num / den, d.vec3f(0.0), d.vec3f(1.0));
}

export const rcDisplayFrag = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})(({ uv }) => {
  'use gpu';
  // Smooth 5-tap micro-filter of RTT_C0 (128x128) irradiance field for velvety penumbras at 1080p
  const px = d.vec2f(1.0 / 128.0, 1.0 / 128.0);
  const c0 = std.textureSample(cascadeTex, linSamp, uv).rgb;
  const c1 = std.textureSample(cascadeTex, linSamp, uv + d.vec2f(px.x, 0.0)).rgb;
  const c2 = std.textureSample(cascadeTex, linSamp, uv - d.vec2f(px.x, 0.0)).rgb;
  const c3 = std.textureSample(cascadeTex, linSamp, uv + d.vec2f(0.0, px.y)).rgb;
  const c4 = std.textureSample(cascadeTex, linSamp, uv - d.vec2f(0.0, px.y)).rgb;
  const gi = (c0 * 2.0 + c1 + c2 + c3 + c4) * (1.0 / 6.0);

  // Subtle architectural floor grid illuminated by the GI light field
  const gp = (uv - d.vec2f(0.5)) * d.vec2f(rcU.$.aspect, 1.0) * 12.0;
  const gf = std.abs(std.fract(gp + d.vec2f(0.5)) - d.vec2f(0.5));
  const grid = std.max(
    1.0 - std.smoothstep(0.012, 0.035, gf.x),
    1.0 - std.smoothstep(0.012, 0.035, gf.y),
  );
  const floorBg = d.vec3f(0.025, 0.03, 0.05) + gi * (1.65 + grid * 0.25);

  // Sample crisp 320x320 RTT_SCENE emitters & dark occluders (fast 1080p composite!)
  const sc = std.textureSample(sceneTex, linSamp, uv);
  const shapeAlpha = std.smoothstep(0.25, 0.72, sc.a);
  const isEmitter = std.step(0.05, sc.x + sc.y + sc.z);
  const occluderCol = d.vec3f(0.07, 0.085, 0.12) + gi * 0.16;
  const emitterCol = sc.xyz * 1.45 + d.vec3f(0.18, 0.18, 0.18);
  const surfCol = std.mix(occluderCol, emitterCol, isEmitter);

  const combined = std.mix(floorBg, surfCol, shapeAlpha);
  const mapped = acesFilm(combined * 1.15);
  return d.vec4f(mapped, 1.0);
});
