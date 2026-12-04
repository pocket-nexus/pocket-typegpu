// Official TypeGPU Example: rendering/xor-dev-centrifuge-2 (written in native 'use gpu' TS)
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const Params = d.struct({
  time: d.f32,
  aspectRatio: d.f32,
  cameraPos: d.vec2f,
  tunnelDepth: d.f32,
  bigStrips: d.f32,
  smallStrips: d.f32,
  dollyZoom: d.f32,
  color: d.vec3f,
});

const params = tgpu.uniform(Params, 'fragment');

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
  return {
    pos: d.vec4f(positions[vid], 0.0, 1.0),
    uv: positions[vid],
  };
});

export const mainFragment = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})(({ uv }) => {
  'use gpu';
  const ratio = d.vec2f(params.$.aspectRatio, 1.0);
  const dir = std.normalize(d.vec3f(uv * ratio, -1.0));

  let z: number = 0.0;
  let acc: d.v3f = d.vec3f(0.0, 0.0, 0.0);

  for (let i: number = 0.0; i < params.$.tunnelDepth; i += 1.0) {
    let p = dir * z;
    p.x += params.$.cameraPos.x;
    p.y += params.$.cameraPos.y;

    const coords = d.vec3f(
      std.atan2(p.y, p.x) * params.$.bigStrips + params.$.time,
      p.z * params.$.dollyZoom - 5.0 * params.$.time,
      std.length(p.xy) - 11.0,
    );

    const coords2 = std.cos(coords + std.cos(coords * params.$.smallStrips)) - 1.0;
    const dd = std.length(d.vec4f(coords.z, coords2)) * 0.5 - 0.1;
    const safeDd = std.max(std.abs(dd), 0.002);

    acc += (1.2 - std.cos(params.$.color * p.z)) / safeDd;
    z += dd;
  }

  acc = std.tanh(acc * 0.005);
  return d.vec4f(acc, 1.0);
});
