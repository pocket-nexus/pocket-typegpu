struct JellyUniforms {
  aspect: f32,
  sliderX: f32,
  tilt: f32,
  squash: f32,
  jellyColor: vec4f,
  time: f32,
  camYaw: f32,
  camPitch: f32,
  pad0: f32,
};

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

fn sdRoundBox(p: vec3f, b: vec3f, r: f32) -> f32 {
  let q = (abs(p) - b);
  return ((length(max(q, vec3f(0))) + min(max(q.x, max(q.y, q.z)), 0)) - r);
}

fn sdCapsuleX(p: vec3f, halfLen: f32, r: f32) -> f32 {
  let cx = clamp(p.x, -halfLen, halfLen);
  return (length(vec3f((p.x - cx), p.y, p.z)) - r);
}

fn sdJelly(p: vec3f) -> f32 {
  let center = (((-1.02 + u.sliderX)) * 0.5);
  let halfW = max((((u.sliderX + 1.02)) * 0.5), 0.16);
  var q = (p - vec3f(center, 0.22, 0));
  let h = clamp((((q.y + 0.22)) * 2), 0, 1);
  q.x -= (((u.tilt * h) * h) * 0.34);
  q.y *= (1 - (u.squash * 0.24));
  q.z *= (1 + (u.squash * 0.16));
  return (sdRoundBox(q, vec3f(halfW, 0.145, 0.21), 0.11) * 0.85);
}

fn sdTrack(p: vec3f) -> f32 {
  let plane = p.y;
  let groove = -sdCapsuleX((p - vec3f(0, 0.06, 0)), 1.05, 0.28);
  return max(plane, groove);
}

fn jellyNormal(p: vec3f) -> vec3f {
  let e = 0.006;
  let c = sdJelly(p);
  return normalize(vec3f((sdJelly((p + vec3f(e, 0, 0))) - c), (sdJelly((p + vec3f(0, e, 0))) - c), (sdJelly((p + vec3f(0, 0, e))) - c)));
}

fn studioFloorColor(p: vec3f, lightDir: vec3f) -> vec3f {
  let grooveD = sdCapsuleX(vec3f(p.x, 0, p.z), 1.05, 0.28);
  let inGroove = (1 - smoothstep(-0.02, 0.02, grooveD));
  let baseFloor = mix(vec3f(0.91, 0.92, 0.95), vec3f(0.76, 0.78, 0.84), inGroove);
  let tickBand = (smoothstep(0.45, 0.41, abs(p.z)) * smoothstep(0.32, 0.35, abs(p.z)));
  let tickLine = smoothstep(0.08, 0.02, abs((fract(((p.x * 2.5) + 0.5)) - 0.5)));
  let ticks = ((tickBand * tickLine) * step(abs(p.x), 1.15));
  let albedo = mix(baseFloor, vec3f(0.55, 0.58, 0.65), (ticks * 0.55));
  let center = (((-1.02 + u.sliderX)) * 0.5);
  let halfW = max((((u.sliderX + 1.02)) * 0.5), 0.16);
  let sp = (p + (lightDir * 0.28));
  let shD = sdCapsuleX(vec3f((sp.x - center), 0, sp.z), halfW, 0.26);
  let shFactor = smoothstep(-0.06, 0.26, shD);
  let tintShadow = mix(((u.jellyColor.xyz * 0.72) + vec3f(0.22)), vec3f(1), shFactor);
  let aoD = sdCapsuleX(vec3f((p.x - center), 0, p.z), halfW, 0.24);
  let ao = mix(0.66, 1, smoothstep(-0.04, 0.24, aoD));
  return ((albedo * tintShadow) * ao);
}

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  let uvs = array<vec2f, 3>(vec2f(0, 0), vec2f(2, 0), vec2f(0, 2));
  return VertexOut(vec4f(positions[vid], 0, 1), uvs[vid]);
}
