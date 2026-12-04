// Official TypeGPU Example: simple/triangle (written in native 'use gpu' TS)
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const Uniforms = d.struct({
  aspect: d.f32,
  time: d.f32,
  spin: d.f32,
  scale: d.f32,
});

const u = tgpu.uniform(Uniforms, 'vertex');

const purple = d.vec4f(0.769, 0.392, 1.0, 1.0);
const blue = d.vec4f(0.114, 0.447, 0.941, 1.0);

function getGradientColor(ratio: number): d.v4f {
  'use gpu';
  return std.mix(purple, blue, ratio);
}

export const mainVertex = tgpu.vertexFn({
  in: { vid: d.builtin.vertexIndex },
  out: { pos: d.builtin.position, uv: d.vec2f },
})(({ vid }) => {
  'use gpu';
  const positions = [
    d.vec2f(0.0, 0.58),
    d.vec2f(-0.55, -0.45),
    d.vec2f(0.55, -0.45),
  ];
  const uvs = [
    d.vec2f(0.5, 1.0),
    d.vec2f(0.0, 0.0),
    d.vec2f(1.0, 0.0),
  ];
  const p0 = positions[vid] * u.$.scale;
  const ang = u.$.time * u.$.spin;
  const c = std.cos(ang);
  const s = std.sin(ang);
  const rot = d.vec2f(p0.x * c - p0.y * s, p0.x * s + p0.y * c);
  return {
    pos: d.vec4f(rot.x / u.$.aspect, rot.y, 0.0, 1.0),
    uv: uvs[vid],
  };
});

export const mainFragment = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})(({ uv }) => {
  'use gpu';
  return getGradientColor((uv.x + uv.y) * 0.5);
});
