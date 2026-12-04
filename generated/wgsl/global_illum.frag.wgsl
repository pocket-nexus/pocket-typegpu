struct GiUniforms {
  aspect: f32,
  camYaw: f32,
  camPitch: f32,
  lightX: f32,
  giEnabled: f32,
  mirrorSphere: f32,
  time: f32,
  pad0: f32,
};

@group(0) @binding(0) var<uniform> u: GiUniforms;

fn hitTallBox(ro: vec3f, rd: vec3f) -> vec4f {
  var v = (ro - vec3f(-0.34, -0.38, -0.24));
  let lro = vec3f(((v.x * 0.9397) + (v.z * 0.342)), v.y, ((-v.x * 0.342) + (v.z * 0.9397)));
  let lrd = vec3f(((rd.x * 0.9397) + (rd.z * 0.342)), rd.y, ((-rd.x * 0.342) + (rd.z * 0.9397)));
  v = vec3f((1 / ((lrd.x + (select(0, 0.0001, (abs(lrd.x) < 0.0001)))))), (1 / ((lrd.y + (select(0, 0.0001, (abs(lrd.y) < 0.0001)))))), (1 / ((lrd.z + (select(0, 0.0001, (abs(lrd.z) < 0.0001)))))));
  let t0 = (((vec3f(-0.28, -0.62, -0.28) - lro)) * v);
  let t1 = (((vec3f(0.28, 0.62, 0.28) - lro)) * v);
  v = min(t0, t1);
  let tNear = max(max(v.x, v.y), v.z);
  let tFar = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
  if ((((tFar < 0.002) || (tNear > tFar)) || (tNear < 0.002))) {
    return vec4f(100, 0, 1, 0);
  }
  var ln = vec3f(0, 0, select(1, -1, (lrd.z > 0)));
  if (((v.x >= v.y) && (v.x >= v.z))) {
    ln = vec3f(select(1, -1, (lrd.x > 0)), 0, 0);
  } else if ((v.y >= v.z)) {
    ln = vec3f(0, select(1, -1, (lrd.y > 0)), 0);
  }
  return vec4f(tNear, ((ln.x * 0.9397) - (ln.z * 0.342)), ln.y, ((ln.x * 0.342) + (ln.z * 0.9397)));
}

fn hitShortBox(ro: vec3f, rd: vec3f) -> vec4f {
  var v = (ro - vec3f(0.35, -0.72, 0.18));
  let lro = vec3f(((v.x * 0.9272) - (v.z * 0.3746)), v.y, ((v.x * 0.3746) + (v.z * 0.9272)));
  let lrd = vec3f(((rd.x * 0.9272) - (rd.z * 0.3746)), rd.y, ((rd.x * 0.3746) + (rd.z * 0.9272)));
  v = vec3f((1 / ((lrd.x + (select(0, 0.0001, (abs(lrd.x) < 0.0001)))))), (1 / ((lrd.y + (select(0, 0.0001, (abs(lrd.y) < 0.0001)))))), (1 / ((lrd.z + (select(0, 0.0001, (abs(lrd.z) < 0.0001)))))));
  let t0 = (((vec3f(-0.28, -0.28, -0.28) - lro)) * v);
  let t1 = (((vec3f(0.28, 0.28, 0.28) - lro)) * v);
  v = min(t0, t1);
  let tNear = max(max(v.x, v.y), v.z);
  let tFar = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
  if ((((tFar < 0.002) || (tNear > tFar)) || (tNear < 0.002))) {
    return vec4f(100, 0, 1, 0);
  }
  var ln = vec3f(0, 0, select(1, -1, (lrd.z > 0)));
  if (((v.x >= v.y) && (v.x >= v.z))) {
    ln = vec3f(select(1, -1, (lrd.x > 0)), 0, 0);
  } else if ((v.y >= v.z)) {
    ln = vec3f(0, select(1, -1, (lrd.y > 0)), 0);
  }
  return vec4f(tNear, ((ln.x * 0.9272) + (ln.z * 0.3746)), ln.y, ((-ln.x * 0.3746) + (ln.z * 0.9272)));
}

fn hitSphere(ro: vec3f, rd: vec3f) -> vec4f {
  let oc = (ro - vec3f(0.35, -0.14, 0.18));
  let b = dot(oc, rd);
  let disc = ((b * b) - ((dot(oc, oc) - 0.09)));
  if ((disc < 0)) {
    return vec4f(100, 0, 1, 0);
  }
  let t = (-b - sqrt(disc));
  if ((t < 0.002)) {
    return vec4f(100, 0, 1, 0);
  }
  let n = (((oc + (rd * t))) * 3.3333);
  return vec4f(t, n.x, n.y, n.z);
}

fn isOccluded(ro: vec3f, rd: vec3f, maxT: f32) -> f32 {
  var v = (ro - vec3f(-0.34, -0.38, -0.24));
  var lro = vec3f(((v.x * 0.9397) + (v.z * 0.342)), v.y, ((-v.x * 0.342) + (v.z * 0.9397)));
  var lrd = vec3f(((rd.x * 0.9397) + (rd.z * 0.342)), rd.y, ((-rd.x * 0.342) + (rd.z * 0.9397)));
  v = vec3f((1 / ((lrd.x + (select(0, 0.0001, (abs(lrd.x) < 0.0001)))))), (1 / ((lrd.y + (select(0, 0.0001, (abs(lrd.y) < 0.0001)))))), (1 / ((lrd.z + (select(0, 0.0001, (abs(lrd.z) < 0.0001)))))));
  var t0 = (((vec3f(-0.28, -0.62, -0.28) - lro)) * v);
  var t1 = (((vec3f(0.28, 0.62, 0.28) - lro)) * v);
  v = min(t0, t1);
  var tN = max(max(v.x, v.y), v.z);
  v = max(t0, t1);
  if ((((tN > 0.012) && (tN < maxT)) && (tN <= min(min(v.x, v.y), v.z)))) {
    return 1;
  }
  v = (ro - vec3f(0.35, -0.72, 0.18));
  lro = vec3f(((v.x * 0.9272) - (v.z * 0.3746)), v.y, ((v.x * 0.3746) + (v.z * 0.9272)));
  lrd = vec3f(((rd.x * 0.9272) - (rd.z * 0.3746)), rd.y, ((rd.x * 0.3746) + (rd.z * 0.9272)));
  v = vec3f((1 / ((lrd.x + (select(0, 0.0001, (abs(lrd.x) < 0.0001)))))), (1 / ((lrd.y + (select(0, 0.0001, (abs(lrd.y) < 0.0001)))))), (1 / ((lrd.z + (select(0, 0.0001, (abs(lrd.z) < 0.0001)))))));
  t0 = (((vec3f(-0.28, -0.28, -0.28) - lro)) * v);
  t1 = (((vec3f(0.28, 0.28, 0.28) - lro)) * v);
  v = min(t0, t1);
  tN = max(max(v.x, v.y), v.z);
  v = max(t0, t1);
  if ((((tN > 0.012) && (tN < maxT)) && (tN <= min(min(v.x, v.y), v.z)))) {
    return 1;
  }
  v = (ro - vec3f(0.35, -0.14, 0.18));
  let b = dot(v, rd);
  let disc = ((b * b) - ((dot(v, v) - 0.09)));
  if ((disc > 0)) {
    tN = (-b - sqrt(disc));
    if (((tN > 0.015) && (tN < maxT))) {
      return 1;
    }
  }
  return 0;
}

fn directAreaLight(p: vec3f, n: vec3f) -> f32 {
  var vis: f32 = 0;
  for (var k: f32 = 0; (k < 4); k += 1) {
    let ox = select(0.21, -0.21, (k < 1.5));
    let oz = select(0.18, -0.18, ((k < 0.5) || (((k > 1.5) && (k < 2.5)))));
    var lDir = (vec3f((u.lightX + ox), 0.985, oz) - p);
    let dist = length(lDir);
    lDir = (lDir * ((1 / max(dist, 0.01))));
    let ndl = max(dot(n, lDir), 0);
    if (((ndl > 0.001) && (lDir.y > 0.01))) {
      vis += ((((((1 - isOccluded((p + (n * 0.01)), lDir, (dist - 0.02)))) * ndl) * lDir.y)) / ((((dist * dist) * 0.52) + 0.35)));
    }
  }
  return (vis * 0.62);
}

fn computeMultiBounceGI(p: vec3f, n: vec3f) -> vec3f {
  var gi = vec3f(0, 0, 0);
  for (var k: f32 = 0; (k < 4); k += 1) {
    var dir = vec3f(clamp((p.x * 0.55), -0.7, 0.7), 0.05, -0.99);
    var pNorm = vec3f(0, 0, 1);
    var pCol = vec3f(0.44, 0.42, 0.39);
    if ((k < 0.5)) {
      dir = vec3f(-0.99, clamp(((p.y * 0.45) - 0.08), -0.6, 0.45), clamp((p.z * 0.58), -0.65, 0.65));
      pNorm = vec3f(1, 0, 0);
      pCol = (vec3f(0.96, 0.11, 0.07) * ((1.28 / ((((((u.lightX + 1)) * ((u.lightX + 1))) * 0.35) + 0.48)))));
    } else if ((k < 1.5)) {
      dir = vec3f(0.99, clamp(((p.y * 0.45) - 0.08), -0.6, 0.45), clamp((p.z * 0.58), -0.65, 0.65));
      pNorm = vec3f(-1, 0, 0);
      pCol = (vec3f(0.09, 0.86, 0.21) * ((1.28 / ((((((u.lightX - 1)) * ((u.lightX - 1))) * 0.35) + 0.48)))));
    } else if ((k < 2.5)) {
      let fx = clamp(((u.lightX * 0.45) + (p.x * 0.35)), -0.7, 0.7);
      dir = vec3f(fx, -0.99, clamp((p.z * 0.5), -0.65, 0.65));
      pNorm = vec3f(0, 1, 0);
      pCol = (mix(mix(vec3f(0.86, 0.83, 0.78), vec3f(0.92, 0.14, 0.09), clamp((-fx * 0.45), 0, 0.42)), vec3f(0.1, 0.82, 0.2), clamp((fx * 0.45), 0, 0.42)) * 0.72);
    }
    dir = (dir - p);
    let d2 = dot(dir, dir);
    let dist = sqrt(max(d2, 0.05));
    dir = (dir * ((1 / dist)));
    let ff = (((max(dot(n, dir), 0) * max(dot(pNorm, -dir), 0))) / (((d2 * 0.68) + 0.28)));
    if ((ff > 0.004)) {
      gi += ((pCol * ff) * ((1 - (isOccluded((p + (n * 0.012)), dir, max((dist - 0.04), 0.01)) * 0.68))));
    }
  }
  let frontFill = (max(n.z, 0) * 0.22);
  gi += vec3f(((0.11 + frontFill) + clamp((-p.x * 0.12), 0, 0.12)), ((0.105 + frontFill) + clamp((p.x * 0.11), 0, 0.11)), (0.09 + (frontFill * 0.95)));
  return ((gi * clamp(((((1.12 - (abs(p.x) * 0.14))) * ((1.1 - (abs(p.y) * 0.12)))) * ((1.08 - (max(-p.z, 0) * 0.12)))), 0.66, 1)));
}

fn traceCornellScene(ro: vec3f, rd: vec3f) -> vec4f {
  var bestT: f32 = 90;
  var bestMat: f32 = 0;
  var bnX: f32 = 0;
  var bnY: f32 = 1;
  if ((rd.x < -0.0001)) {
    let t = (((-1 - ro.x)) / rd.x);
    if (((t > 0.002) && (t < bestT))) {
      let h = (ro + (rd * t));
      if ((((abs(h.y) <= 1.001) && (h.z >= -1.001)) && (h.z <= 1.001))) {
        bestT = t;
        bestMat = 2;
      }
    }
  }
  if ((rd.x > 0.0001)) {
    let t = (((1 - ro.x)) / rd.x);
    if (((t > 0.002) && (t < bestT))) {
      let h = (ro + (rd * t));
      if ((((abs(h.y) <= 1.001) && (h.z >= -1.001)) && (h.z <= 1.001))) {
        bestT = t;
        bestMat = 3;
      }
    }
  }
  if ((rd.y < -0.0001)) {
    let t = (((-1 - ro.y)) / rd.y);
    if (((t > 0.002) && (t < bestT))) {
      let h = (ro + (rd * t));
      if ((((abs(h.x) <= 1.001) && (h.z >= -1.001)) && (h.z <= 1.001))) {
        bestT = t;
        bestMat = 1;
      }
    }
  }
  if ((rd.y > 0.0001)) {
    let t = (((1 - ro.y)) / rd.y);
    if (((t > 0.002) && (t < bestT))) {
      let h = (ro + (rd * t));
      if ((((abs(h.x) <= 1.001) && (h.z >= -1.001)) && (h.z <= 1.001))) {
        bestT = t;
        bestMat = select(1.5, 4, ((abs((h.x - u.lightX)) < 0.36) && (abs((h.z + 0)) < 0.28)));
      }
    }
  }
  if ((rd.z < -0.0001)) {
    let t = (((-1 - ro.z)) / rd.z);
    if (((t > 0.002) && (t < bestT))) {
      let h = (ro + (rd * t));
      if (((abs(h.x) <= 1.001) && (abs(h.y) <= 1.001))) {
        bestT = t;
        bestMat = 1.25;
      }
    }
  }
  var obj = hitTallBox(ro, rd);
  if ((obj.x < bestT)) {
    bestT = obj.x;
    bestMat = 5;
    bnX = obj.y;
    bnY = obj.z;
  }
  obj = hitShortBox(ro, rd);
  if ((obj.x < bestT)) {
    bestT = obj.x;
    bestMat = 5.5;
    bnX = obj.y;
    bnY = obj.z;
  }
  obj = hitSphere(ro, rd);
  if ((obj.x < bestT)) {
    bestT = obj.x;
    bestMat = 6;
    bnX = obj.y;
    bnY = obj.z;
  }
  return vec4f(bestT, bestMat, bnX, bnY);
}

fn resolveHitNormal(ro: vec3f, rd: vec3f, hit: vec4f) -> vec3f {
  let mat = hit.y;
  if ((mat > 5.75)) {
    return normalize(((ro + (rd * hit.x)) - vec3f(0.35, -0.14, 0.18)));
  }
  if ((mat > 4.5)) {
    let nzMag = sqrt(max(((1 - (hit.z * hit.z)) - (hit.w * hit.w)), 0));
    let nz = select(-nzMag, nzMag, ((((rd.x * hit.z) + (rd.y * hit.w)) + (rd.z * nzMag)) < 0));
    return normalize(vec3f(hit.z, hit.w, nz));
  }
  if ((mat > 3.5)) {
    return vec3f(0, -1, 0);
  }
  if ((mat > 2.5)) {
    return vec3f(-1, 0, 0);
  }
  if ((mat > 1.75)) {
    return vec3f(1, 0, 0);
  }
  if ((mat > 1.4)) {
    return vec3f(0, -1, 0);
  }
  if ((mat > 1.15)) {
    return vec3f(0, 0, 1);
  }
  return vec3f(0, 1, 0);
}

fn getCameraRay(ro: vec3f, inUv: vec2f) -> vec3f {
  var uv = ((inUv * 2) - 1);
  uv.x *= u.aspect;
  let fwd = normalize((vec3f(0, -0.02, -0.12) - ro));
  let right = normalize(cross(fwd, vec3f(0, 1, 0)));
  let up = cross(right, fwd);
  return normalize((((fwd * 1.55) + (right * uv.x)) + (up * uv.y)));
}

@fragment
fn main(@location(0) inUv: vec2f) -> @location(0) vec4f {
  var ro = vec3f((sin(u.camYaw) * 2.55), (-0.02 + (u.camPitch * 0.72)), (cos(u.camYaw) * 2.55));
  var rd = getCameraRay(ro, inUv);
  var hit = traceCornellScene(ro, rd);
  var tint = vec3f(1, 1, 1);
  if (((hit.y > 5.75) && (u.mirrorSphere > 0.5))) {
    let sp = (ro + (rd * hit.x));
    let sn = resolveHitNormal(ro, rd, hit);
    let fres = (0.8 + (0.2 * pow((1 - max(dot(-rd, sn), 0)), 4)));
    tint = (vec3f(0.94, 0.96, 0.99) * fres);
    ro = (sp + (sn * 0.008));
    rd = reflect(rd, sn);
    hit = traceCornellScene(ro, rd);
  }
  var col = vec3f(0.02, 0.022, 0.03);
  if ((hit.y > 0.5)) {
    if (((hit.y > 3.5) && (hit.y < 4.5))) {
      col = (vec3f(2.6, 2.48, 2.2) * tint);
    } else {
      let n = resolveHitNormal(ro, rd, hit);
      ro = (ro + (rd * hit.x));
      rd = vec3f(0.86, 0.84, 0.8);
      if (((hit.y > 2.5) && (hit.y < 3.5))) {
        rd = vec3f(0.1, 0.74, 0.2);
      } else if (((hit.y > 1.75) && (hit.y < 2.5))) {
        rd = vec3f(0.86, 0.11, 0.08);
      } else if ((hit.y > 5.75)) {
        rd = vec3f(0.92, 0.91, 0.88);
      }
      col = (((rd * vec3f(1, 0.96, 0.89)) * directAreaLight(ro, n)) * 1.45);
      if ((u.giEnabled > 0.5)) {
        col += ((rd * computeMultiBounceGI(ro, n)) * 1.25);
      } else {
        col += (rd * 0.018);
      }
      col = (col * tint);
    }
  }
  col = (col / ((col + vec3f(0.82, 0.82, 0.82))));
  col = pow(clamp((col * 1.38), vec3f(0), vec3f(1)), vec3f(0.82));
  return vec4f(col, 1);
}
