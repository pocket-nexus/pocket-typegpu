// Official TypeGPU Example: rendering/jelly-slider (written in native 'use gpu' TS)
// Interactive soft-body spring-physics translucent jelly slider with Beer-Lambert absorption,
// Schlick Fresnel glass specular, recessed studio track & soft ground shadow.
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const JellyUniforms = d.struct({
  aspect: d.f32,
  sliderX: d.f32,
  tilt: d.f32,
  squash: d.f32,
  jellyColor: d.vec4f,
  time: d.f32,
  camYaw: d.f32,
  camPitch: d.f32,
  pad0: d.f32,
});

const u = tgpu.uniform(JellyUniforms, 'fragment');

function sdRoundBox(p: d.v3f, b: d.v3f, r: number): number {
  'use gpu';
  const q = std.abs(p) - b;
  return std.length(std.max(q, d.vec3f(0.0))) + std.min(std.max(q.x, std.max(q.y, q.z)), 0.0) - r;
}

function sdCapsuleX(p: d.v3f, halfLen: number, r: number): number {
  'use gpu';
  const cx = std.clamp(p.x, -halfLen, halfLen);
  return std.length(d.vec3f(p.x - cx, p.y, p.z)) - r;
}

function sdJelly(p: d.v3f): number {
  'use gpu';
  const center = (-1.02 + u.$.sliderX) * 0.5;
  const halfW = std.max((u.$.sliderX + 1.02) * 0.5, 0.16);
  let q = p - d.vec3f(center, 0.22, 0.0);
  const h = std.clamp((q.y + 0.22) * 2.0, 0.0, 1.0);
  q.x -= u.$.tilt * h * h * 0.34;
  q.y *= 1.0 - u.$.squash * 0.24;
  q.z *= 1.0 + u.$.squash * 0.16;
  return sdRoundBox(q, d.vec3f(halfW, 0.145, 0.21), 0.11) * 0.85;
}

function sdTrack(p: d.v3f): number {
  'use gpu';
  // Studio ground plane with recessed rounded capsule groove
  const plane = p.y;
  const groove = -sdCapsuleX(p - d.vec3f(0.0, 0.06, 0.0), 1.05, 0.28);
  return std.max(plane, groove);
}

function jellyNormal(p: d.v3f): d.v3f {
  'use gpu';
  const e = 0.006;
  const c = sdJelly(p);
  return std.normalize(
    d.vec3f(
      sdJelly(p + d.vec3f(e, 0.0, 0.0)) - c,
      sdJelly(p + d.vec3f(0.0, e, 0.0)) - c,
      sdJelly(p + d.vec3f(0.0, 0.0, e)) - c,
    ),
  );
}

function studioFloorColor(p: d.v3f, lightDir: d.v3f): d.v3f {
  'use gpu';
  // Clean studio matte surface + recessed track tint + colored caustic shadow under jelly
  const grooveD = sdCapsuleX(d.vec3f(p.x, 0.0, p.z), 1.05, 0.28);
  const inGroove = 1.0 - std.smoothstep(-0.02, 0.02, grooveD);
  const baseFloor = std.mix(d.vec3f(0.91, 0.92, 0.95), d.vec3f(0.76, 0.78, 0.84), inGroove);

  // Subtle tick marks along the slider track
  const tickBand = std.smoothstep(0.45, 0.41, std.abs(p.z)) * std.smoothstep(0.32, 0.35, std.abs(p.z));
  const tickLine = std.smoothstep(0.08, 0.02, std.abs(std.fract(p.x * 2.5 + 0.5) - 0.5));
  const ticks = tickBand * tickLine * std.step(std.abs(p.x), 1.15);
  const albedo = std.mix(baseFloor, d.vec3f(0.55, 0.58, 0.65), ticks * 0.55);

  // Fast analytical tinted caustic shadow & AO under the jelly bar [-1.02 .. sliderX]
  const center = (-1.02 + u.$.sliderX) * 0.5;
  const halfW = std.max((u.$.sliderX + 1.02) * 0.5, 0.16);
  const sp = p + lightDir * 0.28;
  const shD = sdCapsuleX(d.vec3f(sp.x - center, 0.0, sp.z), halfW, 0.26);
  const shFactor = std.smoothstep(-0.06, 0.26, shD);
  const tintShadow = std.mix(u.$.jellyColor.xyz * 0.72 + d.vec3f(0.22), d.vec3f(1.0), shFactor);
  const aoD = sdCapsuleX(d.vec3f(p.x - center, 0.0, p.z), halfW, 0.24);
  const ao = std.mix(0.66, 1.0, std.smoothstep(-0.04, 0.24, aoD));
  return albedo * tintShadow * ao;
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

export const mainFragment = tgpu.fragmentFn({
  in: { inUv: d.vec2f },
  out: d.vec4f,
})(({ inUv }) => {
  'use gpu';
  let uv = inUv * 2.0 - 1.0;
  uv.x *= u.$.aspect;

  // Elevated 3/4 studio product camera
  const ro = d.vec3f(std.sin(u.$.camYaw) * 2.5, 1.85 + u.$.camPitch * 0.8, std.cos(u.$.camYaw) * 2.5);
  const fwd = std.normalize(d.vec3f(0.0, 0.12, 0.0) - ro);
  const right = std.normalize(std.cross(fwd, d.vec3f(0.0, 1.0, 0.0)));
  const up = std.cross(right, fwd);
  const rd = std.normalize(fwd * 1.65 + right * uv.x + up * uv.y);

  const lightDir = std.normalize(d.vec3f(-0.45, 0.85, 0.55));
  const bgCol = std.mix(d.vec3f(0.84, 0.87, 0.93), d.vec3f(0.95, 0.96, 0.98), std.clamp(inUv.y, 0.0, 1.0));

  // Analytical floor intersection
  let floorT: number = 25.0;
  if (rd.y < -0.001) {
    floorT = std.min(-ro.y / rd.y, 25.0);
  }

  // Fast bounding-box / sphere check before marching jelly SDF
  let t: number = 0.0;
  let hitJelly: number = 0.0;
  for (let i: number = 0.0; i < 36.0; i += 1.0) {
    const p = ro + rd * t;
    const dj = sdJelly(p);
    if (dj < 0.004) {
      hitJelly = 1.0;
      break;
    }
    t += dj;
    if (t > floorT || t > 8.0) {
      break;
    }
  }

  let outCol: d.v3f = bgCol;
  if (hitJelly > 0.5) {
    const p = ro + rd * t;
    const n = jellyNormal(p);
    const ndv = std.max(std.dot(n, -rd), 0.0);
    const fresnel = 0.04 + 0.96 * std.pow(1.0 - ndv, 4.0);

    // Refracted ray hits the studio floor behind the jelly
    const refrDir = std.normalize(rd - n * 0.28);
    let refrFloorT: number = 2.0;
    if (refrDir.y < -0.001) {
      refrFloorT = std.clamp(-p.y / refrDir.y, 0.05, 3.0);
    }
    const behindFloor = studioFloorColor(p + refrDir * refrFloorT, lightDir);

    // Beer-Lambert volumetric color absorption through jelly thickness
    const thickness = std.clamp(0.45 + (1.0 - ndv) * 0.95, 0.25, 1.6);
    const absorb = d.vec3f(1.0) - u.$.jellyColor.xyz * 0.82;
    const transmittance = std.exp(-absorb * thickness * 2.2);
    const scatter = u.$.jellyColor.xyz * (0.28 + 0.52 * std.max(std.dot(n, lightDir), 0.0));
    const bodyCol = behindFloor * transmittance + scatter * (1.0 - transmittance * 0.55);

    // Studio softbox reflection + sharp specular highlight
    const refl = std.reflect(rd, n);
    const skyRefl = std.mix(d.vec3f(0.82, 0.86, 0.95), d.vec3f(1.0, 1.0, 1.0), std.smoothstep(0.1, 0.7, refl.y));
    const halfV = std.normalize(lightDir - rd);
    const spec = std.pow(std.max(std.dot(n, halfV), 0.0), 48.0) * 1.15;

    outCol = std.clamp(std.mix(bodyCol, skyRefl, fresnel * 0.72) + d.vec3f(spec), d.vec3f(0.0), d.vec3f(1.0));
  } else if (floorT < 24.5) {
    const fp = ro + rd * floorT;
    const fc = studioFloorColor(fp, lightDir);
    const fog = std.smoothstep(5.0, 18.0, floorT);
    outCol = std.mix(fc, bgCol, fog);
  }

  return d.vec4f(outCol, 1.0);
});
