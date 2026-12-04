struct RcUniforms {
  cursorPos: vec2f,
  aspect: f32,
  time: f32,
  layoutMode: f32,
  giMode: f32,
  pad0: f32,
  pad1: f32,
};

@group(0) @binding(0) var<uniform> rcU: RcUniforms;

@group(0) @binding(1) var sceneTex: texture_2d<f32>;

@group(0) @binding(2) var cascadeTex: texture_2d<f32>;

@group(0) @binding(3) var linSamp: sampler;

fn sdBox2d(p: vec2f, b: vec2f) -> f32 {
  let q = abs(p) - b;
  return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0);
}

fn sdDisk(p: vec2f, r: f32) -> f32 {
  return length(p) - r;
}

fn evalScene(uv: vec2f) -> vec4f {
  let asp = vec2f(rcU.aspect, 1);
  let p = (((uv - vec2f(0.5, 0.5))) * asp);
  let cur = (((rcU.cursorPos - vec2f(0.5, 0.5))) * asp);
  let t = rcU.time;
  var minD = 10;
  var col = vec3f(0, 0, 0);
  {
    let dCur = sdDisk((p - cur), 0.044);
    if ((dCur < minD)) {
      minD = dCur;
      col = (vec3f(0.35, 1, 0.82) * 1.15);
    }
  }
  if ((rcU.layoutMode < 0.5)) {
    let sunPos = vec2f((-0.48 + (sin((t * 0.45)) * 0.05)), (-0.22 + (cos((t * 0.6)) * 0.04)));
    let dSun = sdDisk((p - sunPos), 0.072);
    if ((dSun < minD)) {
      minD = dSun;
      col = (vec3f(1, 0.72, 0.16) * 1.2);
    }
    let barPos = vec2f(0.54, (-0.14 + (sin((t * 0.5)) * 0.05)));
    let dBar = sdBox2d((p - barPos), vec2f(0.026, 0.19));
    if ((dBar < minD)) {
      minD = dBar;
      col = (vec3f(1, 0.12, 0.62) * 1.25);
    }
    let cyanPos = vec2f(-0.44, 0.28);
    let dCyan = sdDisk((p - cyanPos), 0.062);
    if ((dCyan < minD)) {
      minD = dCyan;
      col = (vec3f(0.1, 0.86, 1) * 1.18);
    }
    let dWall1 = sdBox2d((p - vec2f(-0.18, -0.05)), vec2f(0.032, 0.21));
    if ((dWall1 < minD)) {
      minD = dWall1;
      col = vec3f(0, 0, 0);
    }
    let dWall2 = sdBox2d((p - vec2f(0.24, 0.18)), vec2f(0.19, 0.03));
    if ((dWall2 < minD)) {
      minD = dWall2;
      col = vec3f(0, 0, 0);
    }
    let dPillar = sdDisk((p - vec2f(0.14, -0.14)), 0.075);
    if ((dPillar < minD)) {
      minD = dPillar;
      col = vec3f(0, 0, 0);
    }
  } else if ((rcU.layoutMode < 1.5)) {
    let dR = sdDisk((p - vec2f(-0.56, -0.24)), 0.064);
    if ((dR < minD)) {
      minD = dR;
      col = (vec3f(1, 0.2, 0.12) * 1.25);
    }
    let dG = sdDisk((p - vec2f(-0.56, 0)), 0.064);
    if ((dG < minD)) {
      minD = dG;
      col = (vec3f(0.16, 1, 0.36) * 1.2);
    }
    let dB = sdDisk((p - vec2f(-0.56, 0.24)), 0.064);
    if ((dB < minD)) {
      minD = dB;
      col = (vec3f(0.18, 0.56, 1) * 1.25);
    }
    let dS1 = sdBox2d((p - vec2f(-0.14, -0.32)), vec2f(0.026, 0.14));
    if ((dS1 < minD)) {
      minD = dS1;
      col = vec3f(0, 0, 0);
    }
    let dS2 = sdBox2d((p - vec2f(-0.14, 0)), vec2f(0.026, 0.085));
    if ((dS2 < minD)) {
      minD = dS2;
      col = vec3f(0, 0, 0);
    }
    let dS3 = sdBox2d((p - vec2f(-0.14, 0.32)), vec2f(0.026, 0.14));
    if ((dS3 < minD)) {
      minD = dS3;
      col = vec3f(0, 0, 0);
    }
    let dMid = sdDisk((p - vec2f(0.28, (sin((t * 0.7)) * 0.12))), 0.088);
    if ((dMid < minD)) {
      minD = dMid;
      col = vec3f(0, 0, 0);
    }
  } else {
    let dCenter = sdDisk(p, 0.072);
    if ((dCenter < minD)) {
      minD = dCenter;
      col = (vec3f(1, 0.8, 0.28) * 1.25);
    }
    let dTL = sdBox2d((p - vec2f(-0.62, -0.28)), vec2f(0.032, 0.11));
    if ((dTL < minD)) {
      minD = dTL;
      col = (vec3f(0.12, 0.88, 1) * 1.15);
    }
    let dBR = sdBox2d((p - vec2f(0.62, 0.28)), vec2f(0.032, 0.11));
    if ((dBR < minD)) {
      minD = dBR;
      col = (vec3f(1, 0.16, 0.72) * 1.15);
    }
    let a0 = (t * 0.45);
    let ca = cos(a0);
    let sa = sin(a0);
    let o1 = vec2f((ca * 0.24), (sa * 0.24));
    let o2 = vec2f((-sa * 0.24), (ca * 0.24));
    let dP1 = sdDisk((p - o1), 0.048);
    if ((dP1 < minD)) {
      minD = dP1;
      col = vec3f(0, 0, 0);
    }
    let dP2 = sdDisk((p + o1), 0.048);
    if ((dP2 < minD)) {
      minD = dP2;
      col = vec3f(0, 0, 0);
    }
    let dP3 = sdDisk((p - o2), 0.048);
    if ((dP3 < minD)) {
      minD = dP3;
      col = vec3f(0, 0, 0);
    }
    let dP4 = sdDisk((p + o2), 0.048);
    if ((dP4 < minD)) {
      minD = dP4;
      col = vec3f(0, 0, 0);
    }
  }
  return vec4f(col.x, col.y, col.z, minD);
}

fn marchFarRay(probeUv: vec2f, angle: f32, invAspect: f32) -> vec4f {
  let dir = vec2f((cos(angle) * invAspect), sin(angle));
  var rgb = vec3f(0, 0, 0);
  var trans = 1;
  var dist = 0.115;
  for (var s: f32 = 0; (s < 14); s++) {
    let q = (probeUv + (dir * dist));
    if (((((q.x < 0) || (q.x > 1)) || (q.y < 0)) || (q.y > 1))) {
      break;
    }
    let tex = textureSample(sceneTex, linSamp, q);
    if ((tex.a > 0.35)) {
      rgb = tex.rgb;
      trans = 0;
      break;
    }
    dist += 0.044;
  }
  return vec4f(rgb.x, rgb.y, rgb.z, trans);
}

fn acesFilm(x: vec3f) -> vec3f {
  let num = (x * (((x * 2.51) + vec3f(0.03))));
  let den = ((x * (((x * 2.43) + vec3f(0.59)))) + vec3f(0.14));
  return clamp((num / den), vec3f(0), vec3f(1));
}

@fragment
fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
  let invAsp = (1 / rcU.aspect);
  let binSpan = (6.2831853 / 16);
  let probePx = clamp((uv * 32), vec2f(0.5, 0.5), vec2f(31.5, 31.5));
  var totalRgb = vec3f(0, 0, 0);
  for (var b: f32 = 0; (b < 16); b++) {
    let bf = f32(b);
    let by = floor((bf * 0.25));
    let bx = (bf - (by * 4));
    let ang = (((bf + 0.5)) * binSpan);
    let dir = vec2f((cos(ang) * invAsp), sin(ang));
    var rayRgb = vec3f(0, 0, 0);
    var trans = 1;
    {
      if ((trans > 0.5)) {
        let tStep = (0.012 + (0.0 * 0.021));
        let q = (uv + (dir * tStep));
        if (((((q.x >= 0) && (q.x <= 1)) && (q.y >= 0)) && (q.y <= 1))) {
          let s = textureSample(sceneTex, linSamp, q);
          if ((s.a > 0.35)) {
            rayRgb = s.rgb;
            trans = 0;
          }
        }
      }
    }
    {
      if ((trans > 0.5)) {
        let tStep = (0.012 + (1.0 * 0.021));
        let q = (uv + (dir * tStep));
        if (((((q.x >= 0) && (q.x <= 1)) && (q.y >= 0)) && (q.y <= 1))) {
          let s = textureSample(sceneTex, linSamp, q);
          if ((s.a > 0.35)) {
            rayRgb = s.rgb;
            trans = 0;
          }
        }
      }
    }
    {
      if ((trans > 0.5)) {
        let tStep = (0.012 + (2.0 * 0.021));
        let q = (uv + (dir * tStep));
        if (((((q.x >= 0) && (q.x <= 1)) && (q.y >= 0)) && (q.y <= 1))) {
          let s = textureSample(sceneTex, linSamp, q);
          if ((s.a > 0.35)) {
            rayRgb = s.rgb;
            trans = 0;
          }
        }
      }
    }
    {
      if ((trans > 0.5)) {
        let tStep = (0.012 + (3.0 * 0.021));
        let q = (uv + (dir * tStep));
        if (((((q.x >= 0) && (q.x <= 1)) && (q.y >= 0)) && (q.y <= 1))) {
          let s = textureSample(sceneTex, linSamp, q);
          if ((s.a > 0.35)) {
            rayRgb = s.rgb;
            trans = 0;
          }
        }
      }
    }
    {
      if ((trans > 0.5)) {
        let tStep = (0.012 + (4.0 * 0.021));
        let q = (uv + (dir * tStep));
        if (((((q.x >= 0) && (q.x <= 1)) && (q.y >= 0)) && (q.y <= 1))) {
          let s = textureSample(sceneTex, linSamp, q);
          if ((s.a > 0.35)) {
            rayRgb = s.rgb;
            trans = 0;
          }
        }
      }
    }
    {
      if ((trans > 0.5)) {
        let tStep = (0.012 + (5.0 * 0.021));
        let q = (uv + (dir * tStep));
        if (((((q.x >= 0) && (q.x <= 1)) && (q.y >= 0)) && (q.y <= 1))) {
          let s = textureSample(sceneTex, linSamp, q);
          if ((s.a > 0.35)) {
            rayRgb = s.rgb;
            trans = 0;
          }
        }
      }
    }
    if (((trans > 0.5) && (rcU.giMode < 0.5))) {
      let c1Uv = ((((vec2f(bx, by) * 32) + probePx)) * ((1 / 128)));
      let farRad = textureSample(cascadeTex, linSamp, c1Uv);
      rayRgb = (rayRgb + (farRad.rgb * trans));
    }
    totalRgb = (totalRgb + rayRgb);
  }
  let irr = (totalRgb * ((2.6 / 16)));
  return vec4f(clamp(irr, vec3f(0), vec3f(1)), 1);
}
