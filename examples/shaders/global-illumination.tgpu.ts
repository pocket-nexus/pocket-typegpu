// Official TypeGPU Flagship: rendering/global-illumination (written in native 'use gpu' TS)
// Real-time 3D Cornell Box with 4-tap soft area-light penumbra shadows, real multi-bounce
// colored wall color-bleeding GI (vivid red left / emerald green right walls + floor/back bounce),
// rotated tall & short boxes, and interactive Matte / Chrome Mirror sphere.
import { tgpu, d, std } from '../../packages/pocket-typegpu/src/runtime/shader-dsl.ts';

const GiUniforms = d.struct({
  aspect: d.f32,
  camYaw: d.f32,
  camPitch: d.f32,
  lightX: d.f32,
  giEnabled: d.f32,
  mirrorSphere: d.f32,
  time: d.f32,
  pad0: d.f32,
});

const u = tgpu.uniform(GiUniforms, 'fragment');

// Tall box: center (-0.34, -0.38, -0.24), half (0.28, 0.62, 0.28), rot +20 deg (cos=0.9397, sin=0.3420)
function hitTallBox(ro: d.v3f, rd: d.v3f): d.v4f {
  'use gpu';
  let v = ro - d.vec3f(-0.34, -0.38, -0.24);
  const lro = d.vec3f(v.x * 0.9397 + v.z * 0.3420, v.y, -v.x * 0.3420 + v.z * 0.9397);
  const lrd = d.vec3f(rd.x * 0.9397 + rd.z * 0.3420, rd.y, -rd.x * 0.3420 + rd.z * 0.9397);
  v = d.vec3f(
    1.0 / (lrd.x + (std.abs(lrd.x) < 0.0001 ? 0.0001 : 0.0)),
    1.0 / (lrd.y + (std.abs(lrd.y) < 0.0001 ? 0.0001 : 0.0)),
    1.0 / (lrd.z + (std.abs(lrd.z) < 0.0001 ? 0.0001 : 0.0)),
  );
  const t0 = (d.vec3f(-0.28, -0.62, -0.28) - lro) * v;
  const t1 = (d.vec3f(0.28, 0.62, 0.28) - lro) * v;
  v = std.min(t0, t1);
  const tNear = std.max(std.max(v.x, v.y), v.z);
  const tFar = std.min(std.min(std.max(t0.x, t1.x), std.max(t0.y, t1.y)), std.max(t0.z, t1.z));
  if (tFar < 0.002 || tNear > tFar || tNear < 0.002) {
    return d.vec4f(100.0, 0.0, 1.0, 0.0);
  }
  let ln = d.vec3f(0.0, 0.0, lrd.z > 0.0 ? -1.0 : 1.0);
  if (v.x >= v.y && v.x >= v.z) {
    ln = d.vec3f(lrd.x > 0.0 ? -1.0 : 1.0, 0.0, 0.0);
  } else if (v.y >= v.z) {
    ln = d.vec3f(0.0, lrd.y > 0.0 ? -1.0 : 1.0, 0.0);
  }
  return d.vec4f(tNear, ln.x * 0.9397 - ln.z * 0.3420, ln.y, ln.x * 0.3420 + ln.z * 0.9397);
}

// Short box: center (0.35, -0.72, 0.18), half (0.28, 0.28, 0.28), rot -22 deg (cos=0.9272, sin=-0.3746)
function hitShortBox(ro: d.v3f, rd: d.v3f): d.v4f {
  'use gpu';
  let v = ro - d.vec3f(0.35, -0.72, 0.18);
  const lro = d.vec3f(v.x * 0.9272 - v.z * 0.3746, v.y, v.x * 0.3746 + v.z * 0.9272);
  const lrd = d.vec3f(rd.x * 0.9272 - rd.z * 0.3746, rd.y, rd.x * 0.3746 + rd.z * 0.9272);
  v = d.vec3f(
    1.0 / (lrd.x + (std.abs(lrd.x) < 0.0001 ? 0.0001 : 0.0)),
    1.0 / (lrd.y + (std.abs(lrd.y) < 0.0001 ? 0.0001 : 0.0)),
    1.0 / (lrd.z + (std.abs(lrd.z) < 0.0001 ? 0.0001 : 0.0)),
  );
  const t0 = (d.vec3f(-0.28, -0.28, -0.28) - lro) * v;
  const t1 = (d.vec3f(0.28, 0.28, 0.28) - lro) * v;
  v = std.min(t0, t1);
  const tNear = std.max(std.max(v.x, v.y), v.z);
  const tFar = std.min(std.min(std.max(t0.x, t1.x), std.max(t0.y, t1.y)), std.max(t0.z, t1.z));
  if (tFar < 0.002 || tNear > tFar || tNear < 0.002) {
    return d.vec4f(100.0, 0.0, 1.0, 0.0);
  }
  let ln = d.vec3f(0.0, 0.0, lrd.z > 0.0 ? -1.0 : 1.0);
  if (v.x >= v.y && v.x >= v.z) {
    ln = d.vec3f(lrd.x > 0.0 ? -1.0 : 1.0, 0.0, 0.0);
  } else if (v.y >= v.z) {
    ln = d.vec3f(0.0, lrd.y > 0.0 ? -1.0 : 1.0, 0.0);
  }
  return d.vec4f(tNear, ln.x * 0.9272 + ln.z * 0.3746, ln.y, -ln.x * 0.3746 + ln.z * 0.9272);
}

// Sphere perched on top of short box: center (0.35, -0.14, 0.18), radius 0.30
function hitSphere(ro: d.v3f, rd: d.v3f): d.v4f {
  'use gpu';
  const oc = ro - d.vec3f(0.35, -0.14, 0.18);
  const b = std.dot(oc, rd);
  const disc = b * b - (std.dot(oc, oc) - 0.09);
  if (disc < 0.0) {
    return d.vec4f(100.0, 0.0, 1.0, 0.0);
  }
  const t = -b - std.sqrt(disc);
  if (t < 0.002) {
    return d.vec4f(100.0, 0.0, 1.0, 0.0);
  }
  const n = (oc + rd * t) * 3.3333;
  return d.vec4f(t, n.x, n.y, n.z);
}

// Ultra-lean shadow/bounce ray occlusion against tall box, short box & sphere
function isOccluded(ro: d.v3f, rd: d.v3f, maxT: number): number {
  'use gpu';
  let v = ro - d.vec3f(-0.34, -0.38, -0.24);
  let lro = d.vec3f(v.x * 0.9397 + v.z * 0.3420, v.y, -v.x * 0.3420 + v.z * 0.9397);
  let lrd = d.vec3f(rd.x * 0.9397 + rd.z * 0.3420, rd.y, -rd.x * 0.3420 + rd.z * 0.9397);
  v = d.vec3f(
    1.0 / (lrd.x + (std.abs(lrd.x) < 0.0001 ? 0.0001 : 0.0)),
    1.0 / (lrd.y + (std.abs(lrd.y) < 0.0001 ? 0.0001 : 0.0)),
    1.0 / (lrd.z + (std.abs(lrd.z) < 0.0001 ? 0.0001 : 0.0)),
  );
  let t0 = (d.vec3f(-0.28, -0.62, -0.28) - lro) * v;
  let t1 = (d.vec3f(0.28, 0.62, 0.28) - lro) * v;
  v = std.min(t0, t1);
  let tN = std.max(std.max(v.x, v.y), v.z);
  v = std.max(t0, t1);
  if (tN > 0.012 && tN < maxT && tN <= std.min(std.min(v.x, v.y), v.z)) {
    return 1.0;
  }

  v = ro - d.vec3f(0.35, -0.72, 0.18);
  lro = d.vec3f(v.x * 0.9272 - v.z * 0.3746, v.y, v.x * 0.3746 + v.z * 0.9272);
  lrd = d.vec3f(rd.x * 0.9272 - rd.z * 0.3746, rd.y, rd.x * 0.3746 + rd.z * 0.9272);
  v = d.vec3f(
    1.0 / (lrd.x + (std.abs(lrd.x) < 0.0001 ? 0.0001 : 0.0)),
    1.0 / (lrd.y + (std.abs(lrd.y) < 0.0001 ? 0.0001 : 0.0)),
    1.0 / (lrd.z + (std.abs(lrd.z) < 0.0001 ? 0.0001 : 0.0)),
  );
  t0 = (d.vec3f(-0.28, -0.28, -0.28) - lro) * v;
  t1 = (d.vec3f(0.28, 0.28, 0.28) - lro) * v;
  v = std.min(t0, t1);
  tN = std.max(std.max(v.x, v.y), v.z);
  v = std.max(t0, t1);
  if (tN > 0.012 && tN < maxT && tN <= std.min(std.min(v.x, v.y), v.z)) {
    return 1.0;
  }

  v = ro - d.vec3f(0.35, -0.14, 0.18);
  const b = std.dot(v, rd);
  const disc = b * b - (std.dot(v, v) - 0.09);
  if (disc > 0.0) {
    tN = -b - std.sqrt(disc);
    if (tN > 0.015 && tN < maxT) {
      return 1.0;
    }
  }
  return 0.0;
}

// 4-tap stratified area-light soft penumbra direct lighting (hardware LOOP!)
function directAreaLight(p: d.v3f, n: d.v3f): number {
  'use gpu';
  let vis: number = 0.0;
  for (let k: number = 0.0; k < 4.0; k += 1.0) {
    const ox = k < 1.5 ? -0.21 : 0.21;
    const oz = k < 0.5 || (k > 1.5 && k < 2.5) ? -0.18 : 0.18;
    let lDir = d.vec3f(u.$.lightX + ox, 0.985, oz) - p;
    const dist = std.length(lDir);
    lDir = lDir * (1.0 / std.max(dist, 0.01));
    const ndl = std.max(std.dot(n, lDir), 0.0);
    if (ndl > 0.001 && lDir.y > 0.01) {
      vis += ((1.0 - isOccluded(p + n * 0.01, lDir, dist - 0.02)) * ndl * lDir.y) / (dist * dist * 0.52 + 0.35);
    }
  }
  return vis * 0.62;
}

// Multi-bounce Cornell Box GI: 4-patch ray-occluded colored wall & floor radiosity + 2nd-bounce glow!
function computeMultiBounceGI(p: d.v3f, n: d.v3f): d.v3f {
  'use gpu';
  let gi = d.vec3f(0.0, 0.0, 0.0);

  // 4-patch hardware loop: Vivid Red Left Wall, Vivid Green Right Wall, 2nd-bounce Tinted Floor, Back Wall
  for (let k: number = 0.0; k < 4.0; k += 1.0) {
    let dir = d.vec3f(std.clamp(p.x * 0.55, -0.7, 0.7), 0.05, -0.99);
    let pNorm = d.vec3f(0.0, 0.0, 1.0);
    let pCol = d.vec3f(0.44, 0.42, 0.39);

    if (k < 0.5) {
      // Vivid RED left wall patch tracking hit height/depth
      dir = d.vec3f(-0.99, std.clamp(p.y * 0.45 - 0.08, -0.6, 0.45), std.clamp(p.z * 0.58, -0.65, 0.65));
      pNorm = d.vec3f(1.0, 0.0, 0.0);
      pCol = d.vec3f(0.96, 0.11, 0.07) * (1.28 / ((u.$.lightX + 1.0) * (u.$.lightX + 1.0) * 0.35 + 0.48));
    } else if (k < 1.5) {
      // Vivid GREEN right wall patch tracking hit height/depth
      dir = d.vec3f(0.99, std.clamp(p.y * 0.45 - 0.08, -0.6, 0.45), std.clamp(p.z * 0.58, -0.65, 0.65));
      pNorm = d.vec3f(-1.0, 0.0, 0.0);
      pCol = d.vec3f(0.09, 0.86, 0.21) * (1.28 / ((u.$.lightX - 1.0) * (u.$.lightX - 1.0) * 0.35 + 0.48));
    } else if (k < 2.5) {
      // Lit floor upward bounce carrying 2nd-bounce red/green tint near side walls
      const fx = std.clamp(u.$.lightX * 0.45 + p.x * 0.35, -0.7, 0.7);
      dir = d.vec3f(fx, -0.99, std.clamp(p.z * 0.5, -0.65, 0.65));
      pNorm = d.vec3f(0.0, 1.0, 0.0);
      pCol =
        std.mix(
          std.mix(d.vec3f(0.86, 0.83, 0.78), d.vec3f(0.92, 0.14, 0.09), std.clamp(-fx * 0.45, 0.0, 0.42)),
          d.vec3f(0.10, 0.82, 0.20),
          std.clamp(fx * 0.45, 0.0, 0.42),
        ) * 0.72;
    }

    dir = dir - p;
    const d2 = std.dot(dir, dir);
    const dist = std.sqrt(std.max(d2, 0.05));
    dir = dir * (1.0 / dist);
    const ff = (std.max(std.dot(n, dir), 0.0) * std.max(std.dot(pNorm, -dir), 0.0)) / (d2 * 0.68 + 0.28);
    if (ff > 0.004) {
      gi += pCol * ff * (1.0 - isOccluded(p + n * 0.012, dir, std.max(dist - 0.04, 0.01)) * 0.68);
    }
  }

  // 2nd-bounce room-wide colored radiosity + smooth front-hemisphere fill (eliminates harsh sphere front shadow!)
  const frontFill = std.max(n.z, 0.0) * 0.22;
  gi += d.vec3f(
    0.11 + frontFill + std.clamp(-p.x * 0.12, 0.0, 0.12),
    0.105 + frontFill + std.clamp(p.x * 0.11, 0.0, 0.11),
    0.09 + frontFill * 0.95,
  );
  return (
    gi *
    std.clamp(
      (1.12 - std.abs(p.x) * 0.14) * (1.10 - std.abs(p.y) * 0.12) * (1.08 - std.max(-p.z, 0.0) * 0.12),
      0.66,
      1.0,
    )
  );
}

// Trace ray against full Cornell Box; returns vec4(tHit, matId, nx, ny)
function traceCornellScene(ro: d.v3f, rd: d.v3f): d.v4f {
  'use gpu';
  let bestT: number = 90.0;
  let bestMat: number = 0.0;
  let bnX: number = 0.0;
  let bnY: number = 1.0;

  if (rd.x < -0.0001) {
    const t = (-1.0 - ro.x) / rd.x;
    if (t > 0.002 && t < bestT) {
      const h = ro + rd * t;
      if (std.abs(h.y) <= 1.001 && h.z >= -1.001 && h.z <= 1.001) {
        bestT = t;
        bestMat = 2.0;
      }
    }
  }
  if (rd.x > 0.0001) {
    const t = (1.0 - ro.x) / rd.x;
    if (t > 0.002 && t < bestT) {
      const h = ro + rd * t;
      if (std.abs(h.y) <= 1.001 && h.z >= -1.001 && h.z <= 1.001) {
        bestT = t;
        bestMat = 3.0;
      }
    }
  }
  if (rd.y < -0.0001) {
    const t = (-1.0 - ro.y) / rd.y;
    if (t > 0.002 && t < bestT) {
      const h = ro + rd * t;
      if (std.abs(h.x) <= 1.001 && h.z >= -1.001 && h.z <= 1.001) {
        bestT = t;
        bestMat = 1.0;
      }
    }
  }
  if (rd.y > 0.0001) {
    const t = (1.0 - ro.y) / rd.y;
    if (t > 0.002 && t < bestT) {
      const h = ro + rd * t;
      if (std.abs(h.x) <= 1.001 && h.z >= -1.001 && h.z <= 1.001) {
        bestT = t;
        bestMat = std.abs(h.x - u.$.lightX) < 0.36 && std.abs(h.z + 0.0) < 0.28 ? 4.0 : 1.5;
      }
    }
  }
  if (rd.z < -0.0001) {
    const t = (-1.0 - ro.z) / rd.z;
    if (t > 0.002 && t < bestT) {
      const h = ro + rd * t;
      if (std.abs(h.x) <= 1.001 && std.abs(h.y) <= 1.001) {
        bestT = t;
        bestMat = 1.25;
      }
    }
  }

  let obj = hitTallBox(ro, rd);
  if (obj.x < bestT) {
    bestT = obj.x;
    bestMat = 5.0;
    bnX = obj.y;
    bnY = obj.z;
  }

  obj = hitShortBox(ro, rd);
  if (obj.x < bestT) {
    bestT = obj.x;
    bestMat = 5.5;
    bnX = obj.y;
    bnY = obj.z;
  }

  obj = hitSphere(ro, rd);
  if (obj.x < bestT) {
    bestT = obj.x;
    bestMat = 6.0;
    bnX = obj.y;
    bnY = obj.z;
  }

  return d.vec4f(bestT, bestMat, bnX, bnY);
}

function resolveHitNormal(ro: d.v3f, rd: d.v3f, hit: d.v4f): d.v3f {
  'use gpu';
  const mat = hit.y;
  if (mat > 5.75) {
    return std.normalize(ro + rd * hit.x - d.vec3f(0.35, -0.14, 0.18));
  }
  if (mat > 4.5) {
    const nzMag = std.sqrt(std.max(1.0 - hit.z * hit.z - hit.w * hit.w, 0.0));
    const nz = rd.x * hit.z + rd.y * hit.w + rd.z * nzMag < 0.0 ? nzMag : -nzMag;
    return std.normalize(d.vec3f(hit.z, hit.w, nz));
  }
  if (mat > 3.5) {
    return d.vec3f(0.0, -1.0, 0.0);
  }
  if (mat > 2.5) {
    return d.vec3f(-1.0, 0.0, 0.0);
  }
  if (mat > 1.75) {
    return d.vec3f(1.0, 0.0, 0.0);
  }
  if (mat > 1.4) {
    return d.vec3f(0.0, -1.0, 0.0);
  }
  if (mat > 1.15) {
    return d.vec3f(0.0, 0.0, 1.0);
  }
  return d.vec3f(0.0, 1.0, 0.0);
}

function getCameraRay(ro: d.v3f, inUv: d.v2f): d.v3f {
  'use gpu';
  let uv = inUv * 2.0 - 1.0;
  uv.x *= u.$.aspect;
  const fwd = std.normalize(d.vec3f(0.0, -0.02, -0.12) - ro);
  const right = std.normalize(std.cross(fwd, d.vec3f(0.0, 1.0, 0.0)));
  const up = std.cross(right, fwd);
  return std.normalize(fwd * 1.55 + right * uv.x + up * uv.y);
}

export const mainVertex = tgpu.vertexFn({
  in: { vid: d.builtin.vertexIndex },
  out: { pos: d.builtin.position, uv: d.vec2f },
})(({ vid }) => {
  'use gpu';
  const positions = [d.vec2f(-1.0, -1.0), d.vec2f(3.0, -1.0), d.vec2f(-1.0, 3.0)];
  const uvs = [d.vec2f(0.0, 0.0), d.vec2f(2.0, 0.0), d.vec2f(0.0, 2.0)];
  return { pos: d.vec4f(positions[vid], 0.0, 1.0), uv: uvs[vid] };
});

export const mainFragment = tgpu.fragmentFn({
  in: { inUv: d.vec2f },
  out: d.vec4f,
})(({ inUv }) => {
  'use gpu';
  let ro = d.vec3f(
    std.sin(u.$.camYaw) * 2.55,
    -0.02 + u.$.camPitch * 0.72,
    std.cos(u.$.camYaw) * 2.55,
  );
  let rd = getCameraRay(ro, inUv);

  let hit = traceCornellScene(ro, rd);
  let tint = d.vec3f(1.0, 1.0, 1.0);

  if (hit.y > 5.75 && u.$.mirrorSphere > 0.5) {
    const sp = ro + rd * hit.x;
    const sn = resolveHitNormal(ro, rd, hit);
    const fres = 0.80 + 0.20 * std.pow(1.0 - std.max(std.dot(-rd, sn), 0.0), 4.0);
    tint = d.vec3f(0.94, 0.96, 0.99) * fres;
    ro = sp + sn * 0.008;
    rd = std.reflect(rd, sn);
    hit = traceCornellScene(ro, rd);
  }

  let col = d.vec3f(0.02, 0.022, 0.03);
  if (hit.y > 0.5) {
    if (hit.y > 3.5 && hit.y < 4.5) {
      col = d.vec3f(2.6, 2.48, 2.20) * tint;
    } else {
      const n = resolveHitNormal(ro, rd, hit);
      ro = ro + rd * hit.x;
      rd = d.vec3f(0.86, 0.84, 0.80);
      if (hit.y > 2.5 && hit.y < 3.5) {
        rd = d.vec3f(0.10, 0.74, 0.20);
      } else if (hit.y > 1.75 && hit.y < 2.5) {
        rd = d.vec3f(0.86, 0.11, 0.08);
      } else if (hit.y > 5.75) {
        rd = d.vec3f(0.92, 0.91, 0.88);
      }
      col = rd * d.vec3f(1.0, 0.96, 0.89) * directAreaLight(ro, n) * 1.45;
      if (u.$.giEnabled > 0.5) {
        col += rd * computeMultiBounceGI(ro, n) * 1.25;
      } else {
        col += rd * 0.018;
      }
      col = col * tint;
    }
  }

  col = col / (col + d.vec3f(0.82, 0.82, 0.82));
  col = std.pow(std.clamp(col * 1.38, d.vec3f(0.0), d.vec3f(1.0)), d.vec3f(0.82));
  return d.vec4f(col, 1.0);
});
