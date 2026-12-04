/**
 * Official TypeGPU Example Port: simple/liquid-glass
 * Source: TypeGPU/apps/typegpu-docs/src/examples/simple/liquid-glass/index.ts
 *
 * Real 2-Pass Offscreen RTT Refractive Chromatic Liquid Glass on PlayStation 3 RSX:
 *   - Pass 1 (`glass_bg` -> RTT_BG 1280x720): Renders a rich, high-contrast colorful animated
 *     backdrop (bold geometric shapes, color bands, crisp diagonal grids & glowing orbs) so
 *     lens refraction & RGB chromatic dispersion are unmistakably vivid.
 *   - Pass 2 (`glass_lens`, native 1080p): Renders a sleek floating SDF Liquid Glass lens
 *     (Pill / Liquid Droplet / Rounded Box) over RTT_BG with analytical SDF gradient normal
 *     Snell refraction, 3-channel RGB chromatic aberration dispersion, frosted inner softening,
 *     bright Fresnel glass rim specular, and soft contact drop shadow!
 */
import { sdCircle, sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, tgpu } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

export const GlassBgUniforms = d.struct({
  time: d.f32,
  aspect: d.f32,
  bgMode: d.f32, // 0=Plum & Botanical Orbs, 1=Prismatic Checker, 2=Vapor Horizon Grid
  pad0: d.f32,
});

export const GlassLensUniforms = d.struct({
  lensPos: d.vec2f,
  aspect: d.f32,
  cornerRadius: d.f32,
  halfSize: d.vec2f,
  refractStrength: d.f32,
  chromaStrength: d.f32,
  tintStrength: d.f32,
  pad0: d.f32,
  pad1: d.f32,
  pad2: d.f32,
});

const bgU = tgpu.uniform(GlassBgUniforms, 'fragment');
const lensU = tgpu.uniform(GlassLensUniforms, 'fragment');
const bgTex = tgpu.texture2d();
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

// ---------------- Pass 1: High-Contrast Colorful Backdrop -> RTT_BG (1280x720) ----------------

export const glassBgFrag = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})(({ uv }) => {
  'use gpu';
  const t = bgU.$.time;
  const p = d.vec2f((uv.x - 0.5) * bgU.$.aspect, 0.5 - uv.y);

  // Backdrop 0: Rich Plum, Amber, Teal & Ivory Geometric Gallery (dramatic refraction target)
  if (bgU.$.bgMode < 0.5) {
    // Diagonal graphic color bands
    const bandCoord = p.x * 0.72 + p.y * 0.68 + std.sin(t * 0.25) * 0.06;
    const bandIdx = std.fract(bandCoord * 1.45 + 0.5);
    let col = d.vec3f(0.14, 0.07, 0.22);
    if (bandIdx < 0.22) {
      col = d.vec3f(0.46, 0.12, 0.42); // rich plum
    } else if (bandIdx < 0.44) {
      col = d.vec3f(0.12, 0.22, 0.46); // deep indigo
    } else if (bandIdx < 0.66) {
      col = d.vec3f(0.92, 0.42, 0.16); // warm coral amber
    } else if (bandIdx < 0.84) {
      col = d.vec3f(0.10, 0.58, 0.64); // vivid teal
    } else {
      col = d.vec3f(0.95, 0.88, 0.76); // warm ivory stripe
    }

    // Crisp fine diagonal architectural grid lines (makes refraction bend pop!)
    const g = d.vec2f(p.x + p.y, p.x - p.y) * 7.5;
    const gf = std.abs(std.fract(g + d.vec2f(0.5)) - d.vec2f(0.5));
    const grid = std.max(
      1.0 - std.smoothstep(0.02, 0.045, gf.x),
      1.0 - std.smoothstep(0.02, 0.045, gf.y),
    );
    col = std.mix(col, d.vec3f(0.98, 0.96, 1.0), grid * 0.38);

    // Glossy plum & botanical spheres with highlights
    const c1 = d.vec2f(-0.34 + std.cos(t * 0.4) * 0.05, 0.12 + std.sin(t * 0.5) * 0.04);
    const c2 = d.vec2f(0.32 + std.sin(t * 0.35) * 0.05, -0.10 + std.cos(t * 0.45) * 0.04);
    const c3 = d.vec2f(0.02, 0.04 + std.sin(t * 0.6) * 0.05);

    const d1 = std.length(p - c1);
    const d2 = std.length(p - c2);
    const d3 = std.length(p - c3);

    const orb1 = d.vec3f(0.68, 0.10, 0.56) * (1.25 - d1 * 2.2) + d.vec3f(1.0, 0.85, 0.95) * std.exp(-std.length(p - c1 - d.vec2f(-0.05, 0.05)) * 18.0);
    const orb2 = d.vec3f(0.08, 0.82, 0.92) * (1.25 - d2 * 2.2) + d.vec3f(0.95, 1.0, 1.0) * std.exp(-std.length(p - c2 - d.vec2f(-0.05, 0.05)) * 18.0);
    const orb3 = d.vec3f(1.0, 0.72, 0.12) * (1.25 - d3 * 2.4) + d.vec3f(1.0, 0.98, 0.85) * std.exp(-std.length(p - c3 - d.vec2f(-0.04, 0.04)) * 20.0);

    col = std.mix(col, std.clamp(orb1, d.vec3f(0.0), d.vec3f(1.0)), 1.0 - std.smoothstep(0.165, 0.175, d1));
    col = std.mix(col, std.clamp(orb2, d.vec3f(0.0), d.vec3f(1.0)), 1.0 - std.smoothstep(0.155, 0.165, d2));
    col = std.mix(col, std.clamp(orb3, d.vec3f(0.0), d.vec3f(1.0)), 1.0 - std.smoothstep(0.125, 0.135, d3));

    // Crisp concentric rings around orbs
    const ring = 1.0 - std.smoothstep(0.006, 0.014, std.abs(d3 - 0.18));
    col = std.mix(col, d.vec3f(0.05, 0.04, 0.10), ring * 0.85);
    return d.vec4f(std.clamp(col, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
  }

  // Backdrop 1: High-Contrast Prismatic Checker & Vivid Geometric Shapes
  if (bgU.$.bgMode < 1.5) {
    const cg = std.floor((p + d.vec2f(t * 0.04, 0.0)) * 10.0);
    const chk = std.fract((cg.x + cg.y) * 0.5) * 2.0;
    let col = std.mix(d.vec3f(0.08, 0.10, 0.18), d.vec3f(0.92, 0.94, 0.98), chk);

    const dBoxL = sdRoundedBox2d(p - d.vec2f(-0.42, 0.0), d.vec2f(0.18, 0.24), 0.03);
    const dBoxR = sdRoundedBox2d(p - d.vec2f(0.42, 0.0), d.vec2f(0.18, 0.24), 0.03);
    const dMid = sdCircle(p, 0.22);
    col = std.mix(col, d.vec3f(0.98, 0.22, 0.36), 1.0 - std.smoothstep(-0.005, 0.005, dBoxL));
    col = std.mix(col, d.vec3f(0.10, 0.78, 0.98), 1.0 - std.smoothstep(-0.005, 0.005, dBoxR));
    col = std.mix(col, d.vec3f(1.0, 0.80, 0.14), 1.0 - std.smoothstep(-0.005, 0.005, dMid));
    const bull = 1.0 - std.smoothstep(0.008, 0.016, std.abs(std.fract(std.length(p) * 9.0) - 0.5));
    col = std.mix(col, d.vec3f(0.06, 0.06, 0.12), bull * 0.65);
    return d.vec4f(col, 1.0);
  }

  // Backdrop 2: Sunset Vapor Horizon + Crisp Chromatic Color Bars
  const ySky = std.clamp(0.5 - p.y, 0.0, 1.0);
  let col = std.mix(d.vec3f(0.12, 0.04, 0.28), d.vec3f(1.0, 0.34, 0.42), ySky);
  const dSun = std.length(p - d.vec2f(0.0, 0.10));
  const sunStripe = std.step(0.22, std.fract(p.y * 24.0 - t * 0.3));
  const sunCol = std.mix(d.vec3f(1.0, 0.28, 0.48), d.vec3f(1.0, 0.90, 0.24), std.clamp((p.y + 0.12) * 3.0, 0.0, 1.0));
  col = std.mix(col, sunCol, (1.0 - std.smoothstep(0.22, 0.23, dSun)) * sunStripe);
  if (p.y < -0.02) {
    const z = 0.28 / std.max(0.03, -p.y);
    const gx = p.x * z;
    const gz = z + t * 0.8;
    const fg = std.abs(std.fract(d.vec2f(gx, gz) * 1.4 + d.vec2f(0.5)) - d.vec2f(0.5));
    const gl = std.max(1.0 - std.smoothstep(0.02, 0.06, fg.x), 1.0 - std.smoothstep(0.02, 0.06, fg.y));
    const floorC = d.vec3f(0.05, 0.03, 0.14) + d.vec3f(0.14, 0.92, 1.0) * (gl * 0.92);
    col = std.mix(d.vec3f(0.95, 0.24, 0.72), floorC, std.smoothstep(-0.02, -0.06, p.y));
  }
  return d.vec4f(std.clamp(col, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
});

// ---------------- Pass 2: Floating SDF Chromatic Liquid Glass Lens (1080p) ----------------

export const glassLensFrag = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})(({ uv }) => {
  'use gpu';
  const asp = lensU.$.aspect;
  const p = d.vec2f((uv.x - lensU.$.lensPos.x) * asp, lensU.$.lensPos.y - uv.y);
  const hs = lensU.$.halfSize;
  const rad = lensU.$.cornerRadius;

  // Unified branchless SDF: Pill, Droplet Sphere, and Rounded Box are all sdRoundedBox2d(p, hs, rad)!
  const sdf = sdRoundedBox2d(p, hs, rad);
  const bgSharp = std.textureSample(bgTex, linSamp, uv).rgb;
  let finalCol = bgSharp;

  // Single depth-1 hardware NV40 IF branch skips ~82% of 1080p pixels outside lens + shadow!
  if (sdf <= 0.085) {
    let bgWithShadow = bgSharp;
    {
      const shadowSdf = sdRoundedBox2d(p - d.vec2f(0.018, -0.028), hs, rad);
      const shadowFactor = 1.0 - std.smoothstep(-0.015, 0.065, shadowSdf);
      bgWithShadow = bgSharp * (1.0 - shadowFactor * 0.42);
      finalCol = bgWithShadow;
    }

    if (sdf <= 0.005) {
      let n2 = d.vec2f(0.0, 1.0);
      {
        const eps = 0.003;
        const gx = sdRoundedBox2d(p + d.vec2f(eps, 0.0), hs, rad) - sdRoundedBox2d(p - d.vec2f(eps, 0.0), hs, rad);
        const gy = sdRoundedBox2d(p + d.vec2f(0.0, eps), hs, rad) - sdRoundedBox2d(p - d.vec2f(0.0, eps), hs, rad);
        n2 = std.normalize(d.vec2f(gx, gy) + d.vec2f(0.0001, 0.0001));
      }

      const insideDepth = std.clamp(-sdf / 0.095, 0.0, 1.0);
      const edgeBend = (1.0 - insideDepth) * (1.0 - insideDepth);

      let glassCol = bgSharp;
      {
        const dirUv = d.vec2f(n2.x / asp, -n2.y);
        const refrUv = std.clamp(
          uv - dirUv * (lensU.$.refractStrength * (0.16 + 0.84 * edgeBend)),
          d.vec2f(0.002),
          d.vec2f(0.998),
        );
        const chromaOff = dirUv * (lensU.$.chromaStrength * (0.28 + 1.35 * edgeBend));
        const cR = std.textureSample(bgTex, linSamp, std.clamp(refrUv - chromaOff, d.vec2f(0.002), d.vec2f(0.998))).r;
        const cG = std.textureSample(bgTex, linSamp, refrUv).g;
        const cB = std.textureSample(bgTex, linSamp, std.clamp(refrUv + chromaOff, d.vec2f(0.002), d.vec2f(0.998))).b;
        glassCol = d.vec3f(cR, cG, cB);

        // Subtle 4-tap frosted inner softening inside the flat core
        const bs = d.vec2f(0.0045 / asp, 0.0045);
        const frost =
          (std.textureSample(bgTex, linSamp, std.clamp(refrUv + d.vec2f(bs.x, bs.y), d.vec2f(0.002), d.vec2f(0.998))).rgb +
            std.textureSample(bgTex, linSamp, std.clamp(refrUv + d.vec2f(-bs.x, bs.y), d.vec2f(0.002), d.vec2f(0.998))).rgb +
            std.textureSample(bgTex, linSamp, std.clamp(refrUv + d.vec2f(bs.x, -bs.y), d.vec2f(0.002), d.vec2f(0.998))).rgb +
            std.textureSample(bgTex, linSamp, std.clamp(refrUv + d.vec2f(-bs.x, -bs.y), d.vec2f(0.002), d.vec2f(0.998))).rgb) *
          0.25;
        glassCol = std.mix(glassCol, frost, insideDepth * 0.42);
      }

      // Subtle translucent violet-cyan liquid glass tint + 3D Fresnel rim highlights
      glassCol = std.mix(glassCol, d.vec3f(0.72, 0.80, 1.0), lensU.$.tintStrength);
      {
        const nz = std.sqrt(std.max(0.04, 1.0 - edgeBend * 0.88));
        const n3 = std.normalize(d.vec3f(n2.x * edgeBend * 1.15, n2.y * edgeBend * 1.15, nz));
        const fresnel = std.pow(1.0 - std.clamp(n3.z, 0.0, 1.0), 2.4);
        const specTop = std.pow(std.max(std.dot(n3, std.normalize(d.vec3f(-0.55, 0.72, 0.42))), 0.0), 18.0);
        const specBot = std.pow(std.max(std.dot(n3, std.normalize(d.vec3f(0.55, -0.68, 0.48))), 0.0), 12.0);
        const rimOutline = 1.0 - std.smoothstep(0.0, 0.011, std.abs(sdf));
        glassCol =
          glassCol +
          d.vec3f(0.92, 0.96, 1.0) * (fresnel * 0.46 + specTop * 0.65) +
          d.vec3f(0.52, 0.85, 1.0) * (specBot * 0.28) +
          d.vec3f(1.0, 0.99, 1.0) * (rimOutline * 0.55);
      }

      const lensMask = 1.0 - std.smoothstep(-0.003, 0.003, sdf);
      finalCol = std.mix(bgWithShadow, glassCol, lensMask);
    }
  }

  return d.vec4f(std.clamp(finalCol, d.vec3f(0.0), d.vec3f(1.0)), 1.0);
});
