struct BoxRayUniforms {
  camPos: vec3f,
  aspect: f32,
  camRight: vec3f,
  density: f32,
  camUp: vec3f,
  solidMode: f32,
  camFwd: vec3f,
  time: f32,
};

@group(0) @binding(0) var<uniform> u: BoxRayUniforms;

@group(0) @binding(1) var voxelTex: texture_3d<f32>;

@group(0) @binding(2) var voxelSamp: sampler;

fn backdrop(uv: vec2f) -> vec3f {
  let ndc = ((uv * 2) - vec2f(1, 1));
  let vig = clamp((1 - (dot(ndc, ndc) * 0.28)), 0, 1);
  let grad = mix(vec3f(0.03, 0.04, 0.09), vec3f(0.1, 0.14, 0.24), clamp(((uv.y * 0.85) + 0.15), 0, 1));
  return (grad * ((0.72 + (0.35 * vig))));
}

@fragment
fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
  let rd = normalize((((u.camFwd * 1.55) + (u.camRight * (((((uv.x * 2) - 1)) * u.aspect)))) + (u.camUp * (((uv.y * 2) - 1)))));
  let sgn = ((step(vec3f(0), rd) * 2) - vec3f(1));
  let invRd = vec3f((1 / ((rd.x + (sgn.x * 0.0001)))), (1 / ((rd.y + (sgn.y * 0.0001)))), (1 / ((rd.z + (sgn.z * 0.0001)))));
  var tEnter = 0;
  var tExit = 0;
  var faceN = vec3f(0, 0, -sgn.z);
  {
    let t0 = (((vec3f(0) - u.camPos)) * invRd);
    let t1 = (((vec3f(7) - u.camPos)) * invRd);
    let tMinV = min(t0, t1);
    let tMaxV = max(t0, t1);
    tEnter = max(max(tMinV.x, tMinV.y), max(tMinV.z, 0.001));
    tExit = min(min(tMaxV.x, tMaxV.y), tMaxV.z);
    if (((tMinV.x >= tMinV.y) && (tMinV.x >= tMinV.z))) {
      faceN = vec3f(-sgn.x, 0, 0);
    } else if ((tMinV.y >= tMinV.z)) {
      faceN = vec3f(0, -sgn.y, 0);
    }
  }
  var accum = vec3f(0, 0, 0);
  var trans = 1;
  if ((tExit > tEnter)) {
    var tCur = (tEnter + 0.002);
    var cell = clamp(floor((u.camPos + (rd * tCur))), vec3f(0), vec3f(6));
    var tMax = ((((cell + step(vec3f(0), rd)) - u.camPos)) * invRd);
    let tDelta = abs(invRd);
    let lightDir = normalize(vec3f(0.55, 0.82, 0.45));
    let halfVec = normalize((lightDir - rd));
    for (var stepIdx: f32 = 0; (stepIdx < 22); stepIdx = (stepIdx + 1)) {
      if (((((((cell.x < -0.1) || (cell.x > 6.5)) || (cell.y < -0.1)) || (cell.y > 6.5)) || (cell.z < -0.1)) || (cell.z > 6.5))) {
        break;
      }
      var tNext = tMax.z;
      var axis = 2;
      if (((tMax.x <= tMax.y) && (tMax.x <= tMax.z))) {
        tNext = tMax.x;
        axis = 0;
      } else if ((tMax.y <= tMax.z)) {
        tNext = tMax.y;
        axis = 1;
      }
      let segLen = max(0, (min(tNext, tExit) - tCur));
      let vox = textureSample(voxelTex, voxelSamp, (((cell + vec3f(0.5))) * 0.125));
      if ((vox.a > 0.5)) {
        let fracP = abs((fract((u.camPos + (rd * tCur))) - vec3f(0.5)));
        let bevel = smoothstep(0.41, 0.495, max(max(fracP.x, fracP.y), fracP.z));
        let ndotl = max(dot(faceN, lightDir), 0);
        let rim = pow((1 - max(dot(faceN, -rd), 0)), 2.5);
        let spec = pow(max(dot(faceN, halfVec), 0), 36);
        if ((u.solidMode > 0.5)) {
          accum = ((vox.rgb * (((0.28 + (0.72 * ndotl)) + (rim * 0.22)))) + (vec3f(1, 0.98, 0.94) * (((spec * 0.55) + (bevel * 0.14)))));
          trans = 0;
          break;
        } else {
          let atten = exp((-segLen * u.density));
          let alpha = (1 - atten);
          let glow = ((vox.rgb * (((0.42 + (0.55 * ndotl)) + (rim * 0.28)))) + (vec3f(1, 0.98, 0.95) * (((spec * 0.35) + (bevel * 0.16)))));
          accum = (accum + (glow * ((trans * alpha))));
          trans = (trans * atten);
          if ((trans < 0.04)) {
            break;
          }
        }
      }
      tCur = tNext;
      if ((axis < 0.5)) {
        cell = (cell + vec3f(sgn.x, 0, 0));
        tMax = (tMax + vec3f(tDelta.x, 0, 0));
        faceN = vec3f(-sgn.x, 0, 0);
      } else if ((axis < 1.5)) {
        cell = (cell + vec3f(0, sgn.y, 0));
        tMax = (tMax + vec3f(0, tDelta.y, 0));
        faceN = vec3f(0, -sgn.y, 0);
      } else {
        cell = (cell + vec3f(0, 0, sgn.z));
        tMax = (tMax + vec3f(0, 0, tDelta.z));
        faceN = vec3f(0, 0, -sgn.z);
      }
    }
  }
  var col = (accum + (backdrop(uv) * trans));
  col = (((col / ((col + vec3f(0.75))))) * 1.32);
  col = pow(clamp(col, vec3f(0), vec3f(1)), vec3f(1.05));
  return vec4f(col, 1);
}
