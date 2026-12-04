// Official TypeGPU Example: rendering/caustics (written in native 'use gpu' TS)
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const VpUniforms = d.struct({
  aspect: d.f32,
  pad0: d.f32,
  pad1: d.f32,
  pad2: d.f32,
});

const FpUniforms = d.struct({
  time: d.f32,
  tileDensity: d.f32,
  godRayStrength: d.f32,
  fullScreen: d.f32,
});

const uvParams = tgpu.uniform(VpUniforms, 'vertex');
const u = tgpu.uniform(FpUniforms, 'fragment');

function hash31(p: d.v3f): number {
  'use gpu';
  return std.fract(std.sin(std.dot(p, d.vec3f(127.1, 311.7, 74.7))) * 43758.5453) * 2.0 - 1.0;
}

function perlin3d(p: d.v3f): number {
  'use gpu';
  const i = std.floor(p);
  const f = std.fract(p);
  const w = f * f * (3.0 - 2.0 * f);

  const n000 = hash31(i + d.vec3f(0.0, 0.0, 0.0));
  const n100 = hash31(i + d.vec3f(1.0, 0.0, 0.0));
  const n010 = hash31(i + d.vec3f(0.0, 1.0, 0.0));
  const n110 = hash31(i + d.vec3f(1.0, 1.0, 0.0));
  const n001 = hash31(i + d.vec3f(0.0, 0.0, 1.0));
  const n101 = hash31(i + d.vec3f(1.0, 0.0, 1.0));
  const n011 = hash31(i + d.vec3f(0.0, 1.0, 1.0));
  const n111 = hash31(i + d.vec3f(1.0, 1.0, 1.0));

  const nx00 = std.mix(n000, n100, w.x);
  const nx10 = std.mix(n010, n110, w.x);
  const nx01 = std.mix(n001, n101, w.x);
  const nx11 = std.mix(n011, n111, w.x);
  const nxy0 = std.mix(nx00, nx10, w.y);
  const nxy1 = std.mix(nx01, nx11, w.y);
  return std.mix(nxy0, nxy1, w.z);
}

function tilePattern(uv: d.v2f): number {
  'use gpu';
  const tiledUv = std.fract(uv);
  const proximity = std.abs(tiledUv * 2.0 - 1.0);
  const maxProximity = std.max(proximity.x, proximity.y);
  return std.saturate(std.pow(std.max(1.0 - maxProximity, 0.0001), 0.6) * 5.0);
}

function causticsLayer(uv: d.v2f, t: number, profile: d.v3f): d.v3f {
  'use gpu';
  const distortion = perlin3d(d.vec3f(uv * 0.5, t * 0.2));
  const uv2 = uv + d.vec2f(distortion, distortion);
  const n = std.abs(perlin3d(d.vec3f(uv2 * 5.0, t)));
  return std.pow(d.vec3f(std.max(1.0 - n, 0.0001)), profile);
}

function rotateXY(angle: number): d.m2x2f {
  'use gpu';
  return d.mat2x2f(
    d.vec2f(std.cos(angle), std.sin(angle)),
    d.vec2f(-std.sin(angle), std.cos(angle)),
  );
}

export const mainVertex = tgpu.vertexFn({
  in: { vid: d.builtin.vertexIndex },
  out: { pos: d.builtin.position, uv: d.vec2f },
})(({ vid }) => {
  'use gpu';
  const positions = [
    d.vec2f(0.0, 0.86),
    d.vec2f(-0.86, -0.82),
    d.vec2f(0.86, -0.82),
  ];
  const uvs = [
    d.vec2f(0.5, 1.0),
    d.vec2f(0.0, 0.0),
    d.vec2f(1.0, 0.0),
  ];
  const p = positions[vid];
  return {
    pos: d.vec4f(p.x / uvParams.$.aspect, p.y, 0.0, 1.0),
    uv: uvs[vid],
  };
});

export const mainFragment = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})(({ uv }) => {
  'use gpu';
  const angle = 0.2;
  const fogColor = d.vec3f(0.05, 0.2, 0.7);
  const ambientColor = d.vec3f(0.2, 0.5, 1.0);

  const skewMat = d.mat2x2f(
    d.vec2f(std.cos(angle), std.sin(angle)),
    d.vec2f(-std.sin(angle) * 10.0 + uv.x * 3.0, std.cos(angle) * 5.0),
  );
  const skewedUv = skewMat * uv;
  const tile = tilePattern(skewedUv * u.$.tileDensity);
  const albedo = std.mix(d.vec3f(0.1), d.vec3f(1.0), tile);

  const y15 = uv.y * 1.5;
  const cuv = d.vec2f(
    uv.x * (y15 * y15 * y15 + 0.1) * 5.0,
    std.pow((y15 + 0.1) * 1.5, 3.0),
  );
  const c1 = causticsLayer(cuv, u.$.time * 0.2, d.vec3f(4.0, 4.0, 1.0)) * d.vec3f(0.4, 0.65, 1.0);
  const c2 = causticsLayer(cuv * 2.0, u.$.time * 0.4, d.vec3f(16.0, 1.0, 4.0)) * d.vec3f(0.18, 0.3, 0.5);

  const blendCoord = d.vec3f(uv * d.vec2f(5.0, 10.0), u.$.time * 0.2 + 5.0);
  const blend = std.saturate(perlin3d(blendCoord) + 0.3);

  const noFogColor = albedo * std.mix(ambientColor, c1 + c2, blend);
  const fog = std.min(std.sqrt(std.max(uv.y, 0.0)) * 1.2, 1.0);

  const godRayUv = (rotateXY(-0.3) * uv) * d.vec2f(15.0, 3.0);
  const godRayFactor = uv.y * u.$.godRayStrength;
  const gr1 = (perlin3d(d.vec3f(godRayUv, u.$.time * 0.5)) + 1.0) * d.vec3f(0.18, 0.3, 0.5) * godRayFactor;
  const gr2 = (perlin3d(d.vec3f(godRayUv * 2.0, u.$.time * 0.3)) + 1.0) * d.vec3f(0.18, 0.3, 0.5) * godRayFactor * 0.4;

  return d.vec4f(std.mix(noFogColor, fogColor, fog) + gr1 + gr2, 1.0);
});
