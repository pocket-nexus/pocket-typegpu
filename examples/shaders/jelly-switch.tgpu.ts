// Official TypeGPU Flagship: rendering/jelly-switch (written in native 'use gpu' TS)
// Single-pass 3D SDF translucent jelly toggle switch with recessed stadium rail housing,
// damped spring squash/wiggle physics, Snell refraction + Beer-Lambert absorption,
// dual-lobe Fresnel specular, multi-step soft penumbra shadows, 3-step SDF AO, and studio floor bounce.
// Assembled natively via pocket-typegpu's 4096-instruction RSX NV40 FP2.0 assembler (>1024i).
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const SwitchUniforms = d.struct({
  aspect: d.f32,
  progress: d.f32,
  squashX: d.f32,
  squashZ: d.f32,
  wiggleX: d.f32,
  camYaw: d.f32,
  camPitch: d.f32,
  time: d.f32,
  jellyColor: d.vec4f,
});

const u = tgpu.uniform(SwitchUniforms, 'fragment');

function sdRoundBox2D(p: d.v2f, b: d.v2f, r: number): number {
  'use gpu';
  const q = std.abs(p) - b + d.vec2f(r, r);
  return std.length(std.max(q, d.vec2f(0.0, 0.0))) + std.min(std.max(q.x, q.y), 0.0) - r;
}

function sdRoundBox3D(p: d.v3f, b: d.v3f, r: number): number {
  'use gpu';
  const q = std.abs(p) - b;
  return std.length(std.max(q, d.vec3f(0.0))) + std.min(std.max(q.x, std.max(q.y, q.z)), 0.0) - r;
}

function sdStadiumGroove(xz: d.v2f): number {
  'use gpu';
  return sdRoundBox2D(xz, d.vec2f(0.76, 0.35), 0.35);
}

function sdHousing(p: d.v3f): number {
  'use gpu';
  // Recessed groove floor at y = -0.13 + upper studio deck at y = +0.085 with rounded stadium cutout + bevelled rim
  const groove2d = sdStadiumGroove(d.vec2f(p.x, p.z));
  let v = d.vec2f(-groove2d, std.abs(p.y + 0.03) - 0.09);
  let res = std.min(
    p.y + 0.13,
    std.length(std.max(v, d.vec2f(0.0, 0.0))) + std.min(std.max(v.x, v.y), 0.0) - 0.025,
  );
  // Subtle raised satin stadium bezel around the cutout
  v = d.vec2f(
    std.max(sdRoundBox2D(d.vec2f(p.x, p.z), d.vec2f(0.92, 0.49), 0.49), -groove2d + 0.015),
    std.abs(p.y - 0.072) - 0.018,
  );
  res = std.min(
    res,
    std.length(std.max(v, d.vec2f(0.0, 0.0))) + std.min(std.max(v.x, v.y), 0.0) - 0.022,
  );
  return res;
}

function sdJelly(p: d.v3f): number {
  'use gpu';
  // Spring-driven jelly toggle capsule sliding along X rail [-0.37 .. +0.37] with squash, stretch & bend
  const railX = (u.$.progress - 0.5) * 0.74 - u.$.squashX * (u.$.progress - 0.5) * 0.14;
  let q =
    (p - d.vec3f(railX, 0.22, 0.0)) *
    d.vec3f(1.0 - u.$.squashX * 0.45, 1.0 + u.$.squashX * 0.22, 1.0 - u.$.squashZ * 0.35);

  let c = std.cos(u.$.wiggleX);
  let s = std.sin(u.$.wiggleX);
  q = d.vec3f(q.x * c - q.y * s, q.x * s + q.y * c, q.z);

  c = std.cos(0.62 * q.x);
  s = std.sin(0.62 * q.x);
  q = d.vec3f(q.x * c - q.y * s, q.x * s + q.y * c, q.z);

  return sdRoundBox3D(q, d.vec3f(0.24, 0.175, 0.215), 0.125) * 0.85;
}

function housingNormal(p: d.v3f): d.v3f {
  'use gpu';
  if (std.abs(p.x) > 1.04 || std.abs(p.z) > 0.60) {
    return d.vec3f(0.0, 1.0, 0.0);
  }
  const c = sdHousing(p);
  return std.normalize(
    d.vec3f(
      sdHousing(p + d.vec3f(0.004, 0.0, 0.0)) - c,
      sdHousing(p + d.vec3f(0.0, 0.004, 0.0)) - c,
      sdHousing(p + d.vec3f(0.0, 0.0, 0.004)) - c,
    ),
  );
}

function jellyNormal(p: d.v3f): d.v3f {
  'use gpu';
  const c = sdJelly(p);
  return std.normalize(
    d.vec3f(
      sdJelly(p + d.vec3f(0.004, 0.0, 0.0)) - c,
      sdJelly(p + d.vec3f(0.0, 0.004, 0.0)) - c,
      sdJelly(p + d.vec3f(0.0, 0.0, 0.004)) - c,
    ),
  );
}

function computeAO(p: d.v3f, n: d.v3f): number {
  'use gpu';
  // 3-step SDF ambient occlusion against housing + jelly
  let occ: number = 0.0;
  let w: number = 1.0;
  for (let i: number = 1.0; i <= 3.0; i += 1.0) {
    const h = i * 0.052;
    const sp = p + n * h;
    occ += std.max(0.0, h - std.min(sdHousing(sp), sdJelly(sp))) * w;
    w *= 0.52;
  }
  return std.clamp(1.0 - occ * 4.2, 0.24, 1.0);
}

function softShadowJelly(ro: d.v3f, rd: d.v3f): number {
  'use gpu';
  // Multi-step soft penumbra shadow cast by translucent jelly onto track & floor
  let res: number = 1.0;
  let st: number = 0.035;
  for (let i: number = 0.0; i < 6.0; i += 1.0) {
    const h = sdJelly(ro + rd * st);
    res = std.min(res, std.clamp((6.0 * h) / st, 0.0, 1.0));
    st += std.clamp(h, 0.05, 0.25);
    if (st > 1.7) {
      break;
    }
  }
  return std.clamp(res, 0.0, 1.0);
}

function shadeStudioBase(p: d.v3f, n: d.v3f, viewDir: d.v3f, sh: number, ao: number): d.v3f {
  'use gpu';
  const lightDir = std.normalize(d.vec3f(-0.42, 0.86, 0.54));
  const inGroove = 1.0 - std.smoothstep(-0.02, 0.03, sdStadiumGroove(d.vec2f(p.x, p.z)));
  const onRim =
    (1.0 - std.smoothstep(-0.02, 0.02, sdRoundBox2D(d.vec2f(p.x, p.z), d.vec2f(0.92, 0.49), 0.49))) *
    (1.0 - inGroove);

  // Clean studio matte ceramic deck, crisp satin bezel rim, recessed darker groove
  let albedo = std.mix(d.vec3f(0.89, 0.91, 0.95), d.vec3f(0.96, 0.97, 0.99), onRim);
  albedo = std.mix(
    albedo,
    std.mix(d.vec3f(0.60, 0.64, 0.72), u.$.jellyColor.xyz * 0.48 + d.vec3f(0.28), u.$.progress * 0.42),
    inGroove,
  );

  // Crisp ON (circle) & OFF (bar) symbols recessed in the track bed
  let mark = std.abs(std.length(d.vec2f(p.x - 0.46, p.z)) - 0.075) - 0.015;
  albedo = std.mix(albedo, d.vec3f(0.97, 0.99, 1.0), (1.0 - std.smoothstep(-0.008, 0.012, mark)) * inGroove * 0.58);
  mark = sdRoundBox2D(d.vec2f(p.x + 0.46, p.z), d.vec2f(0.016, 0.075), 0.008);
  albedo = std.mix(albedo, d.vec3f(0.36, 0.40, 0.48), (1.0 - std.smoothstep(-0.008, 0.012, mark)) * inGroove * 0.65);

  // Diffuse + caustic tinted soft shadow + AO + recessed groove wall depth shade
  const causticTint = std.mix(u.$.jellyColor.xyz * 0.72 + d.vec3f(0.20), d.vec3f(1.0, 1.0, 1.0), sh);
  let lit =
    albedo *
    (d.vec3f(0.34, 0.36, 0.41) +
      d.vec3f(0.74, 0.73, 0.71) * std.max(std.dot(n, lightDir), 0.0) * causticTint +
      d.vec3f(std.max(std.dot(n, std.normalize(d.vec3f(0.65, 0.55, -0.52))), 0.0) * 0.24)) *
    ao *
    std.mix(1.0, std.clamp(0.64 + (p.y + 0.13) * 2.2, 0.50, 1.0), inGroove);

  // Subtle studio floor reflection
  const floorRefl = std.mix(
    d.vec3f(0.80, 0.84, 0.92),
    d.vec3f(0.98, 0.99, 1.0),
    std.smoothstep(-0.1, 0.7, std.reflect(-viewDir, n).y),
  );
  lit = std.mix(
    lit,
    floorRefl,
    (0.04 + 0.22 * std.pow(1.0 - std.max(std.dot(n, viewDir), 0.0), 4.0)) * (0.32 - inGroove * 0.22),
  );

  // Vivid colored bounce glow radiating from the translucent jelly onto the groove & deck
  const toJelly = p - d.vec3f((u.$.progress - 0.5) * 0.74, 0.15, 0.0);
  const sqDist = std.dot(toJelly, toJelly);
  const glowPower = 0.28 + u.$.progress * 1.05;
  lit +=
    u.$.jellyColor.xyz *
    ((glowPower / (sqDist * 8.5 + 0.48)) * 0.42 + (glowPower / (sqDist * 16.0 + 0.45)) * std.abs(n.z) * 0.38);

  // Satin rim specular
  lit += d.vec3f(
    std.pow(std.max(std.dot(n, std.normalize(lightDir + viewDir)), 0.0), 36.0) * (0.18 + onRim * 0.34) * sh,
  );
  return lit;
}

function getRayDir(ro: d.v3f, inUv: d.v2f): d.v3f {
  'use gpu';
  let uv = inUv * 2.0 - 1.0;
  uv.x *= u.$.aspect;
  const fwd = std.normalize(d.vec3f(0.0, 0.08, 0.0) - ro);
  const right = std.normalize(std.cross(fwd, d.vec3f(0.0, 1.0, 0.0)));
  const up = std.cross(right, fwd);
  return std.normalize(fwd * 1.85 + right * uv.x + up * uv.y);
}

function shadeJellyHit(p: d.v3f, rd: d.v3f): d.v3f {
  'use gpu';
  const n = jellyNormal(p);
  const cosi = std.clamp(std.dot(-rd, n), 0.0, 1.0);

  // Exact Snell's law refraction (IOR = 1.42)
  const k = std.max(1.0 - 0.4959 * (1.0 - cosi * cosi), 0.0);
  const refrDir = std.normalize(rd * 0.7042 + n * (0.7042 * cosi - std.sqrt(k)));

  // Secondary raymarch through jelly interior to recessed stadium groove behind it
  let rt: number = 0.04;
  for (let j: number = 0.0; j < 8.0; j += 1.0) {
    const rh = sdHousing(p + refrDir * rt);
    if (rh < 0.006) {
      break;
    }
    rt += std.max(rh, 0.03);
    if (rt > 2.2) {
      break;
    }
  }
  const backP = p + refrDir * rt;
  const envBehind = shadeStudioBase(backP, housingNormal(backP), -refrDir, 0.62, 0.82);

  // Rich Beer-Lambert volumetric absorption + forward Mie scatter + ON glow
  const lightDir = std.normalize(d.vec3f(-0.42, 0.86, 0.54));
  const activeGlow = std.mix(0.28, 1.0, u.$.progress);
  const transmittance = std.exp(
    -(d.vec3f(1.0, 1.0, 1.0) - u.$.jellyColor.xyz * 0.90) *
      (1.8 + activeGlow * 3.0) *
      std.clamp(rt * 1.15 + (1.0 - cosi) * 0.45, 0.18, 1.45),
  );
  const sss =
    u.$.jellyColor.xyz *
    (0.18 +
      0.52 * std.max(std.dot(n, lightDir), 0.0) +
      0.95 * std.pow(std.max(std.dot(lightDir, refrDir), 0.0), 2.5)) *
    (0.42 + activeGlow * 0.82);
  let col =
    envBehind * transmittance +
    sss * (1.0 - transmittance * 0.55) +
    u.$.jellyColor.xyz * std.smoothstep(-0.02, 0.36, p.y) * u.$.progress * 0.24;

  // Dual-lobe Schlick Fresnel + studio softbox reflection + crisp dual specular
  const refl = std.reflect(rd, n);
  const skyRefl = std.mix(
    d.vec3f(0.74, 0.79, 0.89),
    d.vec3f(1.0, 1.0, 1.0),
    std.clamp(
      std.smoothstep(0.42, 0.86, refl.y) * std.smoothstep(-0.45, 0.38, refl.z) +
        std.smoothstep(0.15, 0.65, -refl.x) * std.smoothstep(0.0, 0.55, refl.y) * 0.65,
      0.0,
      1.0,
    ),
  );
  const rimFresnel = std.pow(1.0 - cosi, 2.4) * 0.34;
  const fresnel = 0.0301 + 0.9699 * std.pow(1.0 - cosi, 5.0);
  col = std.mix(col, skyRefl, std.clamp(fresnel * 0.88 + rimFresnel * 0.35, 0.0, 0.94));

  const ndh = std.max(std.dot(n, std.normalize(lightDir - rd)), 0.0);
  col += d.vec3f(std.pow(ndh, 80.0) * 1.45 + std.pow(ndh, 16.0) * 0.20);
  col += std.mix(d.vec3f(0.95, 0.97, 1.0), u.$.jellyColor.xyz * 1.2, u.$.progress * 0.5) * rimFresnel * 0.20;
  return col;
}

export const mainVertex = tgpu.vertexFn({
  in: { vid: d.builtin.vertexIndex },
  out: { pos: d.builtin.position, uv: d.vec2f },
})(({ vid }) => {
  'use gpu';
  const positions = [d.vec2f(-1.0, -1.0), d.vec2f(3.0, -1.0), d.vec2f(-1.0, 3.0)];
  const uvs = [d.vec2f(0.0, 0.0), d.vec2f(2.0, 0.0), d.vec2f(0.0, 2.0)];
  return { pos: d.vec4f(positions[vid], 0.0, 1.0), uv: uvs[vid] };
});

function checkNearSwitch(ro: d.v3f, rd: d.v3f): number {
  'use gpu';
  const pDeck = ro + rd * ((0.085 - ro.y) / rd.y);
  if (std.abs(pDeck.x) < 1.15 && std.abs(pDeck.z) < 0.72) {
    return 1.0;
  }
  const pTop = ro + rd * std.max((0.52 - ro.y) / rd.y, 0.0);
  if (std.abs(pTop.x) < 1.05 && std.abs(pTop.z) < 0.65) {
    return 1.0;
  }
  return 0.0;
}

export const mainFragment = tgpu.fragmentFn({
  in: { inUv: d.vec2f },
  out: d.vec4f,
})(({ inUv }) => {
  'use gpu';
  const ro = d.vec3f(
    std.sin(u.$.camYaw) * 2.15,
    1.62 + u.$.camPitch * 0.72,
    std.cos(u.$.camYaw) * 2.15,
  );
  const rd = getRayDir(ro, inUv);
  const bgCol = std.mix(d.vec3f(0.84, 0.87, 0.93), d.vec3f(0.95, 0.96, 0.99), std.clamp(inUv.y, 0.0, 1.0));

  let outCol: d.v3f = bgCol;

  if (rd.y < -0.001) {
    if (checkNearSwitch(ro, rd) > 0.5) {
      const maxDist = std.min((-0.14 - ro.y) / rd.y + 0.15, 8.0);
      let t: number = std.max((0.52 - ro.y) / rd.y, 0.0);
      let hitKind: number = 0.0;
      for (let i: number = 0.0; i < 28.0; i += 1.0) {
        const p = ro + rd * t;
        const dh = sdHousing(p);
        const dj = sdJelly(p);
        const dMin = std.min(dh, dj);
        if (dMin < 0.003) {
          hitKind = dj < dh ? 2.0 : 1.0;
          break;
        }
        t += dMin;
        if (t > maxDist) {
          break;
        }
      }

      if (hitKind > 1.5) {
        outCol = shadeJellyHit(ro + rd * t, rd);
      } else if (hitKind > 0.5) {
        const p = ro + rd * t;
        const n = housingNormal(p);
        const sh = softShadowJelly(p + n * 0.01, std.normalize(d.vec3f(-0.42, 0.86, 0.54)));
        const ao = computeAO(p, n);
        outCol = std.mix(shadeStudioBase(p, n, -rd, sh, ao), bgCol, std.smoothstep(4.2, 11.5, t));
      }
    } else {
      const tDeck = (0.085 - ro.y) / rd.y;
      if (tDeck > 0.0 && tDeck < 12.0) {
        const pDeck = ro + rd * tDeck;
        outCol = std.mix(
          shadeStudioBase(pDeck, d.vec3f(0.0, 1.0, 0.0), -rd, 1.0, 1.0),
          bgCol,
          std.smoothstep(4.2, 11.5, tDeck),
        );
      }
    }
  }

  outCol = std.clamp(outCol / (outCol * 0.32 + d.vec3f(0.74, 0.74, 0.74)), d.vec3f(0.0), d.vec3f(1.0));
  return d.vec4f(outCol, 1.0);
});
