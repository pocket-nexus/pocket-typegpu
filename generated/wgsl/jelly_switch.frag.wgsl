struct SwitchUniforms {
  aspect: f32,
  progress: f32,
  squashX: f32,
  squashZ: f32,
  wiggleX: f32,
  camYaw: f32,
  camPitch: f32,
  time: f32,
  jellyColor: vec4f,
};

@group(0) @binding(0) var<uniform> u: SwitchUniforms;

fn sdRoundBox2D(p: vec2f, b: vec2f, r: f32) -> f32 {
  let q = ((abs(p) - b) + vec2f(r, r));
  return ((length(max(q, vec2f(0, 0))) + min(max(q.x, q.y), 0)) - r);
}

fn sdRoundBox3D(p: vec3f, b: vec3f, r: f32) -> f32 {
  let q = (abs(p) - b);
  return ((length(max(q, vec3f(0))) + min(max(q.x, max(q.y, q.z)), 0)) - r);
}

fn sdStadiumGroove(xz: vec2f) -> f32 {
  return sdRoundBox2D(xz, vec2f(0.76, 0.35), 0.35);
}

fn sdHousing(p: vec3f) -> f32 {
  let groove2d = sdStadiumGroove(vec2f(p.x, p.z));
  var v = vec2f(-groove2d, (abs((p.y + 0.03)) - 0.09));
  var res = min((p.y + 0.13), ((length(max(v, vec2f(0, 0))) + min(max(v.x, v.y), 0)) - 0.025));
  v = vec2f(max(sdRoundBox2D(vec2f(p.x, p.z), vec2f(0.92, 0.49), 0.49), (-groove2d + 0.015)), (abs((p.y - 0.072)) - 0.018));
  res = min(res, ((length(max(v, vec2f(0, 0))) + min(max(v.x, v.y), 0)) - 0.022));
  return res;
}

fn sdJelly(p: vec3f) -> f32 {
  let railX = ((((u.progress - 0.5)) * 0.74) - ((u.squashX * ((u.progress - 0.5))) * 0.14));
  var q = (((p - vec3f(railX, 0.22, 0))) * vec3f((1 - (u.squashX * 0.45)), (1 + (u.squashX * 0.22)), (1 - (u.squashZ * 0.35))));
  var c = cos(u.wiggleX);
  var s = sin(u.wiggleX);
  q = vec3f(((q.x * c) - (q.y * s)), ((q.x * s) + (q.y * c)), q.z);
  c = cos((0.62 * q.x));
  s = sin((0.62 * q.x));
  q = vec3f(((q.x * c) - (q.y * s)), ((q.x * s) + (q.y * c)), q.z);
  return (sdRoundBox3D(q, vec3f(0.24, 0.175, 0.215), 0.125) * 0.85);
}

fn housingNormal(p: vec3f) -> vec3f {
  if (((abs(p.x) > 1.04) || (abs(p.z) > 0.6))) {
    return vec3f(0, 1, 0);
  }
  let c = sdHousing(p);
  return normalize(vec3f((sdHousing((p + vec3f(0.004, 0, 0))) - c), (sdHousing((p + vec3f(0, 0.004, 0))) - c), (sdHousing((p + vec3f(0, 0, 0.004))) - c)));
}

fn jellyNormal(p: vec3f) -> vec3f {
  let c = sdJelly(p);
  return normalize(vec3f((sdJelly((p + vec3f(0.004, 0, 0))) - c), (sdJelly((p + vec3f(0, 0.004, 0))) - c), (sdJelly((p + vec3f(0, 0, 0.004))) - c)));
}

fn computeAO(p: vec3f, n: vec3f) -> f32 {
  var occ: f32 = 0;
  var w: f32 = 1;
  for (var i: f32 = 1; (i <= 3); i += 1) {
    let h = (i * 0.052);
    let sp = (p + (n * h));
    occ += (max(0, (h - min(sdHousing(sp), sdJelly(sp)))) * w);
    w *= 0.52;
  }
  return clamp((1 - (occ * 4.2)), 0.24, 1);
}

fn softShadowJelly(ro: vec3f, rd: vec3f) -> f32 {
  var res: f32 = 1;
  var st: f32 = 0.035;
  for (var i: f32 = 0; (i < 6); i += 1) {
    let h = sdJelly((ro + (rd * st)));
    res = min(res, clamp((((6 * h)) / st), 0, 1));
    st += clamp(h, 0.05, 0.25);
    if ((st > 1.7)) {
      break;
    }
  }
  return clamp(res, 0, 1);
}

fn shadeStudioBase(p: vec3f, n: vec3f, viewDir: vec3f, sh: f32, ao: f32) -> vec3f {
  let lightDir = normalize(vec3f(-0.42, 0.86, 0.54));
  let inGroove = (1 - smoothstep(-0.02, 0.03, sdStadiumGroove(vec2f(p.x, p.z))));
  let onRim = (((1 - smoothstep(-0.02, 0.02, sdRoundBox2D(vec2f(p.x, p.z), vec2f(0.92, 0.49), 0.49)))) * ((1 - inGroove)));
  var albedo = mix(vec3f(0.89, 0.91, 0.95), vec3f(0.96, 0.97, 0.99), onRim);
  albedo = mix(albedo, mix(vec3f(0.6, 0.64, 0.72), ((u.jellyColor.xyz * 0.48) + vec3f(0.28)), (u.progress * 0.42)), inGroove);
  var mark = (abs((length(vec2f((p.x - 0.46), p.z)) - 0.075)) - 0.015);
  albedo = mix(albedo, vec3f(0.97, 0.99, 1), ((((1 - smoothstep(-0.008, 0.012, mark))) * inGroove) * 0.58));
  mark = sdRoundBox2D(vec2f((p.x + 0.46), p.z), vec2f(0.016, 0.075), 0.008);
  albedo = mix(albedo, vec3f(0.36, 0.4, 0.48), ((((1 - smoothstep(-0.008, 0.012, mark))) * inGroove) * 0.65));
  let causticTint = mix(((u.jellyColor.xyz * 0.72) + vec3f(0.2)), vec3f(1, 1, 1), sh);
  var lit = (((albedo * (((vec3f(0.34, 0.36, 0.41) + ((vec3f(0.74, 0.73, 0.71) * max(dot(n, lightDir), 0)) * causticTint)) + vec3f((max(dot(n, normalize(vec3f(0.65, 0.55, -0.52))), 0) * 0.24))))) * ao) * mix(1, clamp((0.64 + (((p.y + 0.13)) * 2.2)), 0.5, 1), inGroove));
  let floorRefl = mix(vec3f(0.8, 0.84, 0.92), vec3f(0.98, 0.99, 1), smoothstep(-0.1, 0.7, reflect(-viewDir, n).y));
  lit = mix(lit, floorRefl, (((0.04 + (0.22 * pow((1 - max(dot(n, viewDir), 0)), 4)))) * ((0.32 - (inGroove * 0.22)))));
  let toJelly = (p - vec3f((((u.progress - 0.5)) * 0.74), 0.15, 0));
  let sqDist = dot(toJelly, toJelly);
  let glowPower = (0.28 + (u.progress * 1.05));
  lit += (u.jellyColor.xyz * (((((glowPower / (((sqDist * 8.5) + 0.48)))) * 0.42) + ((((glowPower / (((sqDist * 16) + 0.45)))) * abs(n.z)) * 0.38))));
  lit += vec3f(((pow(max(dot(n, normalize((lightDir + viewDir))), 0), 36) * ((0.18 + (onRim * 0.34)))) * sh));
  return lit;
}

fn getRayDir(ro: vec3f, inUv: vec2f) -> vec3f {
  var uv = ((inUv * 2) - 1);
  uv.x *= u.aspect;
  let fwd = normalize((vec3f(0, 0.08, 0) - ro));
  let right = normalize(cross(fwd, vec3f(0, 1, 0)));
  let up = cross(right, fwd);
  return normalize((((fwd * 1.85) + (right * uv.x)) + (up * uv.y)));
}

fn shadeJellyHit(p: vec3f, rd: vec3f) -> vec3f {
  let n = jellyNormal(p);
  let cosi = clamp(dot(-rd, n), 0, 1);
  let k = max((1 - (0.4959 * ((1 - (cosi * cosi))))), 0);
  let refrDir = normalize(((rd * 0.7042) + (n * (((0.7042 * cosi) - sqrt(k))))));
  var rt: f32 = 0.04;
  for (var j: f32 = 0; (j < 8); j += 1) {
    let rh = sdHousing((p + (refrDir * rt)));
    if ((rh < 0.006)) {
      break;
    }
    rt += max(rh, 0.03);
    if ((rt > 2.2)) {
      break;
    }
  }
  let backP = (p + (refrDir * rt));
  let envBehind = shadeStudioBase(backP, housingNormal(backP), -refrDir, 0.62, 0.82);
  let lightDir = normalize(vec3f(-0.42, 0.86, 0.54));
  let activeGlow = mix(0.28, 1, u.progress);
  let transmittance = exp(((-((vec3f(1, 1, 1) - (u.jellyColor.xyz * 0.9))) * ((1.8 + (activeGlow * 3)))) * clamp(((rt * 1.15) + (((1 - cosi)) * 0.45)), 0.18, 1.45)));
  let sss = ((u.jellyColor.xyz * (((0.18 + (0.52 * max(dot(n, lightDir), 0))) + (0.95 * pow(max(dot(lightDir, refrDir), 0), 2.5))))) * ((0.42 + (activeGlow * 0.82))));
  var col = (((envBehind * transmittance) + (sss * ((1 - (transmittance * 0.55))))) + (((u.jellyColor.xyz * smoothstep(-0.02, 0.36, p.y)) * u.progress) * 0.24));
  let refl = reflect(rd, n);
  let skyRefl = mix(vec3f(0.74, 0.79, 0.89), vec3f(1, 1, 1), clamp(((smoothstep(0.42, 0.86, refl.y) * smoothstep(-0.45, 0.38, refl.z)) + ((smoothstep(0.15, 0.65, -refl.x) * smoothstep(0, 0.55, refl.y)) * 0.65)), 0, 1));
  let rimFresnel = (pow((1 - cosi), 2.4) * 0.34);
  let fresnel = (0.0301 + (0.9699 * pow((1 - cosi), 5)));
  col = mix(col, skyRefl, clamp(((fresnel * 0.88) + (rimFresnel * 0.35)), 0, 0.94));
  let ndh = max(dot(n, normalize((lightDir - rd))), 0);
  col += vec3f(((pow(ndh, 80) * 1.45) + (pow(ndh, 16) * 0.2)));
  col += ((mix(vec3f(0.95, 0.97, 1), (u.jellyColor.xyz * 1.2), (u.progress * 0.5)) * rimFresnel) * 0.2);
  return col;
}

fn checkNearSwitch(ro: vec3f, rd: vec3f) -> f32 {
  let pDeck = (ro + (rd * ((((0.085 - ro.y)) / rd.y))));
  if (((abs(pDeck.x) < 1.15) && (abs(pDeck.z) < 0.72))) {
    return 1;
  }
  let pTop = (ro + (rd * max((((0.52 - ro.y)) / rd.y), 0)));
  if (((abs(pTop.x) < 1.05) && (abs(pTop.z) < 0.65))) {
    return 1;
  }
  return 0;
}

@fragment
fn main(@location(0) inUv: vec2f) -> @location(0) vec4f {
  let ro = vec3f((sin(u.camYaw) * 2.15), (1.62 + (u.camPitch * 0.72)), (cos(u.camYaw) * 2.15));
  let rd = getRayDir(ro, inUv);
  let bgCol = mix(vec3f(0.84, 0.87, 0.93), vec3f(0.95, 0.96, 0.99), clamp(inUv.y, 0, 1));
  var outCol: vec3f = bgCol;
  if ((rd.y < -0.001)) {
    if ((checkNearSwitch(ro, rd) > 0.5)) {
      let maxDist = min(((((-0.14 - ro.y)) / rd.y) + 0.15), 8);
      var t: f32 = max((((0.52 - ro.y)) / rd.y), 0);
      var hitKind: f32 = 0;
      for (var i: f32 = 0; (i < 28); i += 1) {
        let p = (ro + (rd * t));
        let dh = sdHousing(p);
        let dj = sdJelly(p);
        let dMin = min(dh, dj);
        if ((dMin < 0.003)) {
          hitKind = select(1, 2, (dj < dh));
          break;
        }
        t += dMin;
        if ((t > maxDist)) {
          break;
        }
      }
      if ((hitKind > 1.5)) {
        outCol = shadeJellyHit((ro + (rd * t)), rd);
      } else if ((hitKind > 0.5)) {
        let p = (ro + (rd * t));
        let n = housingNormal(p);
        let sh = softShadowJelly((p + (n * 0.01)), normalize(vec3f(-0.42, 0.86, 0.54)));
        let ao = computeAO(p, n);
        outCol = mix(shadeStudioBase(p, n, -rd, sh, ao), bgCol, smoothstep(4.2, 11.5, t));
      }
    } else {
      let tDeck = (((0.085 - ro.y)) / rd.y);
      if (((tDeck > 0) && (tDeck < 12))) {
        let pDeck = (ro + (rd * tDeck));
        outCol = mix(shadeStudioBase(pDeck, vec3f(0, 1, 0), -rd, 1, 1), bgCol, smoothstep(4.2, 11.5, tDeck));
      }
    }
  }
  outCol = clamp((outCol / (((outCol * 0.32) + vec3f(0.74, 0.74, 0.74)))), vec3f(0), vec3f(1));
  return vec4f(outCol, 1);
}
