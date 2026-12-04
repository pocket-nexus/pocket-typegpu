struct PhongUniforms {
  time: f32,
  aspect: f32,
  ambient: f32,
  diffuse: f32,
  specular: f32,
  shininess: f32,
  camYaw: f32,
  camPitch: f32,
  rotTrig: vec4f,
};

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

fn sdTorus(p: vec3f, rMajor: f32, rMinor: f32) -> f32 {
  let q = vec2f((length(p.xz) - rMajor), p.y);
  return (length(q) - rMinor);
}

fn rotObj(p: vec3f) -> vec3f {
  let rx = vec3f(p.x, ((p.y * u.rotTrig.x) - (p.z * u.rotTrig.y)), ((p.y * u.rotTrig.y) + (p.z * u.rotTrig.x)));
  return vec3f(((rx.x * u.rotTrig.z) + (rx.z * u.rotTrig.w)), rx.y, ((-rx.x * u.rotTrig.w) + (rx.z * u.rotTrig.z)));
}

fn sceneDist(p: vec3f) -> f32 {
  let lp = (p - vec3f(0, 0.15, 0));
  let dTor = sdTorus(rotObj(lp), 0.92, 0.31);
  let dSph = (length(lp) - 0.44);
  return min(dTor, dSph);
}

fn sceneNormal(p: vec3f) -> vec3f {
  let e = 0.005;
  let c = sceneDist(p);
  return normalize(vec3f((sceneDist((p + vec3f(e, 0, 0))) - c), (sceneDist((p + vec3f(0, e, 0))) - c), (sceneDist((p + vec3f(0, 0, e))) - c)));
}

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VertexOut {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  let uvs = array<vec2f, 3>(vec2f(0, 0), vec2f(2, 0), vec2f(0, 2));
  return VertexOut(vec4f(positions[vid], 0, 1), uvs[vid]);
}
