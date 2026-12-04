struct Params {
  time: f32,
  aspectRatio: f32,
  cameraPos: vec2f,
  tunnelDepth: f32,
  bigStrips: f32,
  smallStrips: f32,
  dollyZoom: f32,
  color: vec3f,
};

@group(0) @binding(0) var<uniform> params: Params;

@fragment
fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
  let ratio = vec2f(params.aspectRatio, 1);
  let dir = normalize(vec3f((uv * ratio), -1));
  var z: f32 = 0;
  var acc: vec3f = vec3f(0, 0, 0);
  for (var i: f32 = 0; (i < params.tunnelDepth); i += 1) {
    var p = (dir * z);
    p.x += params.cameraPos.x;
    p.y += params.cameraPos.y;
    let coords = vec3f(((atan2(p.y, p.x) * params.bigStrips) + params.time), ((p.z * params.dollyZoom) - (5 * params.time)), (length(p.xy) - 11));
    let coords2 = (cos((coords + cos((coords * params.smallStrips)))) - 1);
    let dd = ((length(vec4f(coords.z, coords2)) * 0.5) - 0.1);
    let safeDd = max(abs(dd), 0.002);
    acc += (((1.2 - cos((params.color * p.z)))) / safeDd);
    z += dd;
  }
  acc = tanh((acc * 0.005));
  return vec4f(acc, 1);
}
