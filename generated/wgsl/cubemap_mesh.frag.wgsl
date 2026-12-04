struct CubeVpUniforms {
  mvp: mat4x4f,
  model: mat4x4f,
  normalMat: mat3x3f,
};

struct CubeFpUniforms {
  camPos: vec3f,
  reflectivity: f32,
  lightDir: vec3f,
  tintMix: f32,
  baseTint: vec3f,
  shininess: f32,
};

@group(0) @binding(1) var<uniform> fpU: CubeFpUniforms;

@group(0) @binding(2) var envCube: texture_cube<f32>;

@group(0) @binding(3) var envSamp: sampler;

@fragment
fn main(@location(0) worldPos: vec3f, @location(1) worldNormal: vec3f, @location(2) uv: vec2f) -> @location(0) vec4f {
  let N = normalize(worldNormal);
  let V = normalize((fpU.camPos - worldPos));
  let L = normalize(fpU.lightDir);
  let H = normalize((L + V));
  let reflDir = reflect((-V), N);
  let envSample = textureSample(envCube, envSamp, reflDir);
  let ndotv = max(dot(N, V), 0);
  let fresnel = (0.22 + (0.78 * pow((1 - ndotv), 4)));
  let reflWeight = clamp(mix((fpU.reflectivity * 0.65), 0.98, fresnel), 0, 1);
  let ndotl = max(dot(N, L), 0);
  let spec = pow(max(dot(N, H), 0), fpU.shininess);
  let direct = ((fpU.baseTint * ((0.16 + (0.65 * ndotl)))) + (vec3f(1, 0.98, 0.95) * ((spec * 0.75))));
  let envTinted = (envSample.rgb * mix(vec3f(1), (fpU.baseTint * 1.15), fpU.tintMix));
  let finalCol = (mix(direct, envTinted, reflWeight) + (vec3f(1, 0.97, 0.92) * ((spec * 0.45))));
  return vec4f(clamp(finalCol, vec3f(0), vec3f(1)), 1);
}
