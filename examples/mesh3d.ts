/**
 * Pure TypeScript 3D Matrix Math, Procedural Indexed Meshes & Seamless Procedural CubeMaps
 * for pocket-typegpu M2.2 3D RSX examples (zero external dependencies, QuickJS-friendly).
 */

export type Mat4 = Float32Array<ArrayBuffer>;
export type Mat3 = Float32Array<ArrayBuffer>;

export function mat4Identity(): Mat4 {
  const m = new Float32Array(16);
  m[0] = 1; m[5] = 1; m[10] = 1; m[15] = 1;
  return m;
}

/** Column-major 4x4 matrix multiply: out = a * b */
export function mat4Mul(a: Mat4, b: Mat4): Mat4 {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4 + 0]!;
    const b1 = b[c * 4 + 1]!;
    const b2 = b[c * 4 + 2]!;
    const b3 = b[c * 4 + 3]!;
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r]! * b0 +
        a[1 * 4 + r]! * b1 +
        a[2 * 4 + r]! * b2 +
        a[3 * 4 + r]! * b3;
    }
  }
  return out;
}

export function mat4Translate(tx: number, ty: number, tz: number): Mat4 {
  const m = mat4Identity();
  m[12] = tx; m[13] = ty; m[14] = tz;
  return m;
}

export function mat4Scale(sx: number, sy: number, sz: number): Mat4 {
  const m = new Float32Array(16);
  m[0] = sx; m[5] = sy; m[10] = sz; m[15] = 1;
  return m;
}

export function mat4RotateX(rad: number): Mat4 {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  const m = mat4Identity();
  m[5] = c; m[6] = s;
  m[9] = -s; m[10] = c;
  return m;
}

export function mat4RotateY(rad: number): Mat4 {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  const m = mat4Identity();
  m[0] = c; m[2] = -s;
  m[8] = s; m[10] = c;
  return m;
}

export function mat4RotateZ(rad: number): Mat4 {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  const m = mat4Identity();
  m[0] = c; m[1] = s;
  m[4] = -s; m[5] = c;
  return m;
}

/** Right-handed WebGPU perspective projection mapping z_view in [-near, -far] -> z_ndc in [0, 1]. */
export function mat4Perspective(fovYRad: number, aspect: number, near: number, far: number): Mat4 {
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  const nf = 1.0 / (near - far);
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = far * nf;
  m[11] = -1.0;
  m[14] = far * near * nf;
  return m;
}

/** Right-handed WebGPU orthographic projection mapping z_view in [-near, -far] -> z_ndc in [0, 1]. */
export function mat4Ortho(
  left: number,
  right: number,
  bottom: number,
  top: number,
  near: number,
  far: number,
): Mat4 {
  const lr = 1.0 / (left - right);
  const bt = 1.0 / (bottom - top);
  const nf = 1.0 / (near - far);
  const m = new Float32Array(16);
  m[0] = -2.0 * lr;
  m[5] = -2.0 * bt;
  m[10] = nf;
  m[12] = (left + right) * lr;
  m[13] = (top + bottom) * bt;
  m[14] = near * nf;
  m[15] = 1.0;
  return m;
}

/** Right-handed column-major lookAt view matrix. */
export function mat4LookAt(
  eye: readonly [number, number, number],
  target: readonly [number, number, number],
  up: readonly [number, number, number],
): Mat4 {
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  let zlen = Math.hypot(zx, zy, zz);
  if (zlen > 1e-6) { zx /= zlen; zy /= zlen; zz /= zlen; } else { zz = 1; }

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  let xlen = Math.hypot(xx, xy, xz);
  if (xlen > 1e-6) { xx /= xlen; xy /= xlen; xz /= xlen; } else { xx = 1; }

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  const m = new Float32Array(16);
  m[0] = xx; m[1] = yx; m[2] = zx; m[3] = 0;
  m[4] = xy; m[5] = yy; m[6] = zy; m[7] = 0;
  m[8] = xz; m[9] = yz; m[10] = zz; m[11] = 0;
  m[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  m[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  m[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  m[15] = 1;
  return m;
}

/** Extract upper-left 3x3 (column-major, 9 floats) for rigid / uniform-scale normal transforms. */
export function mat3UpperLeft(m: Mat4): Mat3 {
  const out = new Float32Array(9);
  out[0] = m[0]!; out[1] = m[1]!; out[2] = m[2]!;
  out[3] = m[4]!; out[4] = m[5]!; out[5] = m[6]!;
  out[6] = m[8]!; out[7] = m[9]!; out[8] = m[10]!;
  return out;
}

/** Extract inverse-transpose upper-left 3x3 for non-uniformly scaled models. */
export function mat3NormalMatrix(m: Mat4): Mat3 {
  const a00 = m[0]!, a01 = m[1]!, a02 = m[2]!;
  const a10 = m[4]!, a11 = m[5]!, a12 = m[6]!;
  const a20 = m[8]!, a21 = m[9]!, a22 = m[10]!;
  const b01 = a22 * a11 - a12 * a21;
  const b11 = -a22 * a10 + a12 * a20;
  const b21 = a21 * a10 - a11 * a20;
  let det = a00 * b01 + a01 * b11 + a02 * b21;
  if (Math.abs(det) < 1e-8) return mat3UpperLeft(m);
  det = 1.0 / det;
  // Transpose of inverse in column-major
  const out = new Float32Array(9);
  out[0] = b01 * det;
  out[1] = (-a22 * a01 + a02 * a21) * det;
  out[2] = (a12 * a01 - a02 * a11) * det;
  out[3] = b11 * det;
  out[4] = (a22 * a00 - a02 * a20) * det;
  out[5] = (-a12 * a00 + a02 * a10) * det;
  out[6] = b21 * det;
  out[7] = (-a21 * a00 + a01 * a20) * det;
  out[8] = (a11 * a00 - a01 * a10) * det;
  return out;
}

export interface IndexedMeshData {
  vertices: Float32Array;
  indices: Uint16Array;
  stride: number;
}

/**
 * 3D Colored Cube: 24 verts, 36 u16 indices, CCW outward winding.
 * Interleaved layout (stride 44 bytes): pos(3f) @0, normal(3f) @12, uv(2f) @24, color(3f) @32
 */
export function buildColoredCubeMesh(facePalette: readonly [number, number, number][]): IndexedMeshData {
  const faces: { n: [number, number, number]; v: [number, number, number][] }[] = [
    // +Z front
    { n: [0, 0, 1], v: [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]] },
    // -Z back
    { n: [0, 0, -1], v: [[1, -1, -1], [-1, -1, -1], [-1, 1, -1], [1, 1, -1]] },
    // +X right
    { n: [1, 0, 0], v: [[1, -1, 1], [1, -1, -1], [1, 1, -1], [1, 1, 1]] },
    // -X left
    { n: [-1, 0, 0], v: [[-1, -1, -1], [-1, -1, 1], [-1, 1, 1], [-1, 1, -1]] },
    // +Y top
    { n: [0, 1, 0], v: [[-1, 1, 1], [1, 1, 1], [1, 1, -1], [-1, 1, -1]] },
    // -Y bottom
    { n: [0, -1, 0], v: [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]] },
  ];
  const uvs: [number, number][] = [[0, 0], [1, 0], [1, 1], [0, 1]];
  const verts = new Float32Array(24 * 11);
  const idx = new Uint16Array(36);
  let vo = 0;
  let io = 0;
  for (let f = 0; f < 6; f++) {
    const face = faces[f]!;
    const col = facePalette[f % facePalette.length]!;
    const base = f * 4;
    for (let k = 0; k < 4; k++) {
      const p = face.v[k]!;
      const uv = uvs[k]!;
      verts[vo++] = p[0]; verts[vo++] = p[1]; verts[vo++] = p[2];
      verts[vo++] = face.n[0]; verts[vo++] = face.n[1]; verts[vo++] = face.n[2];
      verts[vo++] = uv[0]; verts[vo++] = uv[1];
      verts[vo++] = col[0]; verts[vo++] = col[1]; verts[vo++] = col[2];
    }
    idx[io++] = base; idx[io++] = base + 1; idx[io++] = base + 2;
    idx[io++] = base; idx[io++] = base + 2; idx[io++] = base + 3;
  }
  return { vertices: verts, indices: idx, stride: 44 };
}

/**
 * Colored floor quad (stride 44 bytes matching buildColoredCubeMesh).
 */
export function buildColoredPlaneMesh(halfSize: number, color: [number, number, number]): IndexedMeshData {
  const s = halfSize;
  const verts = new Float32Array([
    -s, 0,  s,  0, 1, 0,  0, 0,  color[0], color[1], color[2],
     s, 0,  s,  0, 1, 0,  1, 0,  color[0], color[1], color[2],
     s, 0, -s,  0, 1, 0,  1, 1,  color[0], color[1], color[2],
    -s, 0, -s,  0, 1, 0,  0, 1,  color[0], color[1], color[2],
  ]);
  const indices = new Uint16Array([0, 1, 2, 0, 2, 3]);
  return { vertices: verts, indices, stride: 44 };
}

/**
 * Standard 3D Mesh layout (stride 32 bytes): pos(3f) @0, normal(3f) @12, uv(2f) @24
 */
export function buildBoxMesh(hx = 1, hy = 1, hz = 1): IndexedMeshData {
  const faces: { n: [number, number, number]; v: [number, number, number][] }[] = [
    { n: [0, 0, 1], v: [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]] },
    { n: [0, 0, -1], v: [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]] },
    { n: [1, 0, 0], v: [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]] },
    { n: [-1, 0, 0], v: [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]] },
    { n: [0, 1, 0], v: [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]] },
    { n: [0, -1, 0], v: [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]] },
  ];
  const uvs: [number, number][] = [[0, 0], [1, 0], [1, 1], [0, 1]];
  const verts = new Float32Array(24 * 8);
  const idx = new Uint16Array(36);
  let vo = 0, io = 0;
  for (let f = 0; f < 6; f++) {
    const face = faces[f]!;
    const base = f * 4;
    for (let k = 0; k < 4; k++) {
      const p = face.v[k]!;
      const uv = uvs[k]!;
      verts[vo++] = p[0]; verts[vo++] = p[1]; verts[vo++] = p[2];
      verts[vo++] = face.n[0]; verts[vo++] = face.n[1]; verts[vo++] = face.n[2];
      verts[vo++] = uv[0]; verts[vo++] = uv[1];
    }
    idx[io++] = base; idx[io++] = base + 1; idx[io++] = base + 2;
    idx[io++] = base; idx[io++] = base + 2; idx[io++] = base + 3;
  }
  return { vertices: verts, indices: idx, stride: 32 };
}

export function buildPlaneMesh(halfSize: number): IndexedMeshData {
  const s = halfSize;
  const verts = new Float32Array([
    -s, 0,  s,  0, 1, 0,  0, 0,
     s, 0,  s,  0, 1, 0,  1, 0,
     s, 0, -s,  0, 1, 0,  1, 1,
    -s, 0, -s,  0, 1, 0,  0, 1,
  ]);
  const indices = new Uint16Array([0, 1, 2, 0, 2, 3]);
  return { vertices: verts, indices, stride: 32 };
}

/** Smooth UV Sphere (stride 32 bytes: pos3, normal3, uv2, CCW outward). */
export function buildSphereMesh(radius = 1.35, stacks = 22, slices = 32): IndexedMeshData {
  const vCount = (stacks + 1) * (slices + 1);
  const verts = new Float32Array(vCount * 8);
  const idxList: number[] = [];
  let vo = 0;
  for (let i = 0; i <= stacks; i++) {
    const v = i / stacks;
    const phi = v * Math.PI;
    const sinPhi = Math.sin(phi);
    const cosPhi = Math.cos(phi);
    for (let j = 0; j <= slices; j++) {
      const u = j / slices;
      const theta = u * Math.PI * 2;
      const nx = sinPhi * Math.cos(theta);
      const ny = cosPhi;
      const nz = sinPhi * Math.sin(theta);
      verts[vo++] = nx * radius;
      verts[vo++] = ny * radius;
      verts[vo++] = nz * radius;
      verts[vo++] = nx;
      verts[vo++] = ny;
      verts[vo++] = nz;
      verts[vo++] = u;
      verts[vo++] = v;
    }
  }
  const ring = slices + 1;
  for (let i = 0; i < stacks; i++) {
    for (let j = 0; j < slices; j++) {
      const a = i * ring + j;
      const b = (i + 1) * ring + j;
      const c = (i + 1) * ring + (j + 1);
      const d = i * ring + (j + 1);
      // Outward CCW winding
      idxList.push(a, d, b, d, c, b);
    }
  }
  return { vertices: verts, indices: new Uint16Array(idxList), stride: 32 };
}

/** Smooth 3D Torus (stride 32 bytes: pos3, normal3, uv2, CCW outward). */
export function buildTorusMesh(
  majorR = 1.15,
  minorR = 0.44,
  majorSegs = 36,
  minorSegs = 20,
): IndexedMeshData {
  const vCount = (majorSegs + 1) * (minorSegs + 1);
  const verts = new Float32Array(vCount * 8);
  const idxList: number[] = [];
  let vo = 0;
  for (let i = 0; i <= majorSegs; i++) {
    const u = i / majorSegs;
    const phi = u * Math.PI * 2;
    const cosP = Math.cos(phi);
    const sinP = Math.sin(phi);
    for (let j = 0; j <= minorSegs; j++) {
      const v = j / minorSegs;
      const theta = v * Math.PI * 2;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);
      const r = majorR + minorR * cosT;
      const x = r * cosP;
      const y = minorR * sinT;
      const z = r * sinP;
      const nx = cosT * cosP;
      const ny = sinT;
      const nz = cosT * sinP;
      verts[vo++] = x; verts[vo++] = y; verts[vo++] = z;
      verts[vo++] = nx; verts[vo++] = ny; verts[vo++] = nz;
      verts[vo++] = u; verts[vo++] = v;
    }
  }
  const ring = minorSegs + 1;
  for (let i = 0; i < majorSegs; i++) {
    for (let j = 0; j < minorSegs; j++) {
      const a = i * ring + j;
      const b = (i + 1) * ring + j;
      const c = (i + 1) * ring + (j + 1);
      const d = i * ring + (j + 1);
      idxList.push(a, d, b, d, c, b);
    }
  }
  return { vertices: verts, indices: new Uint16Array(idxList), stride: 32 };
}

/**
 * Skybox Cube (stride 12 bytes: pos3). Faces inward so cullMode='none' or 'back' renders cleanly from inside.
 */
export function buildSkyboxMesh(size = 10): IndexedMeshData {
  const s = size;
  const verts = new Float32Array([
    -s, -s,  s,   s, -s,  s,   s,  s,  s,  -s,  s,  s,
    -s, -s, -s,   s, -s, -s,   s,  s, -s,  -s,  s, -s,
  ]);
  const indices = new Uint16Array([
    0, 2, 1,  0, 3, 2, // +Z
    5, 7, 4,  5, 6, 7, // -Z
    1, 6, 5,  1, 2, 6, // +X
    4, 3, 0,  4, 7, 3, // -X
    3, 6, 2,  3, 7, 6, // +Y
    4, 1, 5,  4, 0, 1, // -Y
  ]);
  return { vertices: verts, indices, stride: 12 };
}

/**
 * 2D Stencil Mask shapes (stride 16 bytes: pos2 @0, uv2 @8).
 * Returns triangle fan mesh + outline line-list vertices.
 */
export function buildStencilShape(kind: 'star' | 'triangle' | 'diamond'): {
  triVerts: Float32Array;
  triCount: number;
  lineVerts: Float32Array;
  lineCount: number;
} {
  const pts: [number, number][] = [];
  if (kind === 'star') {
    const spikes = 5;
    for (let i = 0; i < spikes * 2; i++) {
      const ang = (i * Math.PI) / spikes + Math.PI * 0.5;
      const r = i % 2 === 0 ? 0.66 : 0.30;
      pts.push([Math.cos(ang) * r, Math.sin(ang) * r]);
    }
  } else if (kind === 'triangle') {
    for (let i = 0; i < 3; i++) {
      const ang = (i * Math.PI * 2) / 3 + Math.PI * 0.5;
      pts.push([Math.cos(ang) * 0.68, Math.sin(ang) * 0.68]);
    }
  } else {
    // Octagonal diamond jewel
    for (let i = 0; i < 8; i++) {
      const ang = (i * Math.PI * 2) / 8 + Math.PI * 0.125;
      const r = i % 2 === 0 ? 0.66 : 0.48;
      pts.push([Math.cos(ang) * r, Math.sin(ang) * r]);
    }
  }

  const n = pts.length;
  const triVerts = new Float32Array(n * 3 * 4);
  const lineVerts = new Float32Array(n * 2 * 4);
  let to = 0;
  let lo = 0;
  for (let i = 0; i < n; i++) {
    const p0 = pts[i]!;
    const p1 = pts[(i + 1) % n]!;
    // Triangle (center, p0, p1)
    triVerts[to++] = 0; triVerts[to++] = 0; triVerts[to++] = 0.5; triVerts[to++] = 0.5;
    triVerts[to++] = p0[0]; triVerts[to++] = p0[1]; triVerts[to++] = p0[0] * 0.5 + 0.5; triVerts[to++] = p0[1] * 0.5 + 0.5;
    triVerts[to++] = p1[0]; triVerts[to++] = p1[1]; triVerts[to++] = p1[0] * 0.5 + 0.5; triVerts[to++] = p1[1] * 0.5 + 0.5;
    // Line segment (p0 -> p1)
    lineVerts[lo++] = p0[0]; lineVerts[lo++] = p0[1]; lineVerts[lo++] = 0; lineVerts[lo++] = 0;
    lineVerts[lo++] = p1[0]; lineVerts[lo++] = p1[1]; lineVerts[lo++] = 1; lineVerts[lo++] = 1;
  }
  return { triVerts, triCount: n * 3, lineVerts, lineCount: n * 2 };
}

/**
 * Generate a 6-face seamless procedural RGBA8 CubeMap (+X, -X, +Y, -Y, +Z, -Z) of `size x size`.
 */
export function buildProceduralCubemap(size: number, theme: 0 | 1 | 2): Uint8Array {
  const out = new Uint8Array(6 * size * size * 4);

  const clamp01 = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x);
  const smoothstep = (e0: number, e1: number, x: number) => {
    const t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3 - 2 * t);
  };

  let ptr = 0;
  for (let face = 0; face < 6; face++) {
    for (let y = 0; y < size; y++) {
      const v = ((y + 0.5) / size) * 2.0 - 1.0;
      for (let x = 0; x < size; x++) {
        const u = ((x + 0.5) / size) * 2.0 - 1.0;
        let dx = 0, dy = 0, dz = 0;
        if (face === 0) { dx = 1; dy = -v; dz = -u; }       // +X
        else if (face === 1) { dx = -1; dy = -v; dz = u; }  // -X
        else if (face === 2) { dx = u; dy = 1; dz = v; }    // +Y
        else if (face === 3) { dx = u; dy = -1; dz = -v; }  // -Y
        else if (face === 4) { dx = u; dy = -v; dz = 1; }   // +Z
        else { dx = -u; dy = -v; dz = -1; }                 // -Z

        const invLen = 1.0 / Math.hypot(dx, dy, dz);
        dx *= invLen; dy *= invLen; dz *= invLen;

        let r = 0, g = 0, b = 0;
        const az = Math.atan2(dz, dx);

        if (theme === 0) {
          // Theme 0: Vivid Azure Sky + Golden Sun + Horizon Studio Checker Floor
          const sunDot = Math.max(0, dx * 0.55 + dy * 0.62 + dz * 0.56);
          if (dy >= 0) {
            const t = Math.pow(dy, 0.55);
            r = 0.72 * (1 - t) + 0.08 * t;
            g = 0.86 * (1 - t) + 0.36 * t;
            b = 0.98 * (1 - t) + 0.88 * t;
            // Soft cloud wisps
            const cloud =
              0.5 +
              0.5 * Math.sin(az * 5.0 + dy * 12.0) * Math.cos(az * 3.0 - dy * 7.0);
            const cloudBand = smoothstep(0.06, 0.35, dy) * (1.0 - smoothstep(0.45, 0.85, dy));
            const cf = smoothstep(0.58, 0.92, cloud) * cloudBand * 0.48;
            r = r * (1 - cf) + 1.0 * cf;
            g = g * (1 - cf) + 0.98 * cf;
            b = b * (1 - cf) + 0.96 * cf;
            // Bright sun halo + core
            const halo = Math.pow(sunDot, 22.0) * 0.65 + Math.pow(sunDot, 220.0) * 1.4;
            r += halo * 1.0; g += halo * 0.90; b += halo * 0.65;
          } else {
            // Ground reflection plane with crisp architectural tile grid
            const t = Math.min(1, -dy * 1.8);
            const gx = dx / Math.max(0.08, -dy);
            const gz = dz / Math.max(0.08, -dy);
            const cx = Math.floor(gx * 1.5);
            const cz = Math.floor(gz * 1.5);
            const chk = ((cx + cz) & 1) ? 0.24 : 0.14;
            const fog = Math.exp(-Math.hypot(gx, gz) * 0.18);
            const baseR = chk * 0.85 + 0.05;
            const baseG = chk * 1.0 + 0.08;
            const baseB = chk * 1.25 + 0.12;
            r = 0.68 * (1 - fog) + baseR * fog;
            g = 0.80 * (1 - fog) + baseG * fog;
            b = 0.94 * (1 - fog) + baseB * fog;
            r *= 1 - t * 0.25; g *= 1 - t * 0.2;
          }
          // Crisp bright horizon glow
          const horiz = Math.exp(-Math.abs(dy) * 14.0) * 0.28;
          r += horiz * 1.0; g += horiz * 0.94; b += horiz * 0.82;
        } else if (theme === 1) {
          // Theme 1: Cyberpunk Neon Skyline (Magenta + Cyan + Deep Violet)
          if (dy >= 0) {
            const t = Math.pow(dy, 0.6);
            r = 0.28 * (1 - t) + 0.03 * t;
            g = 0.06 * (1 - t) + 0.02 * t;
            b = 0.42 * (1 - t) + 0.14 * t;
            // Glowing neon city skyline towers around horizon
            const sec = Math.floor(((az + Math.PI) / (Math.PI * 2)) * 28.0);
            const h = 0.08 + ((sec * 37 + 11) % 13) * 0.018;
            if (dy < h) {
              r = 0.04; g = 0.03; b = 0.10;
              // Lit cyan/magenta windows
              const wy = Math.floor(dy * 90.0);
              const wx = Math.floor(((az + Math.PI) / (Math.PI * 2)) * 168.0);
              if (((wx * 13 + wy * 29) & 7) === 0) {
                if ((sec & 1) === 0) { r = 0.05; g = 0.95; b = 1.0; }
                else { r = 1.0; g = 0.12; b = 0.72; }
              }
            }
            // Twin neon moons / overhead light strips
            const strip = Math.pow(Math.max(0, Math.cos(az * 2.0)), 18.0) * smoothstep(0.3, 0.8, dy);
            r += strip * 0.15; g += strip * 0.85; b += strip * 1.0;
          } else {
            // Neon laser grid floor
            const gx = dx / Math.max(0.06, -dy);
            const gz = dz / Math.max(0.06, -dy);
            const fx = Math.abs(gx - Math.round(gx));
            const fz = Math.abs(gz - Math.round(gz));
            const line = Math.max(1 - smoothstep(0.0, 0.07, fx), 1 - smoothstep(0.0, 0.07, fz));
            const fog = Math.exp(-Math.hypot(gx, gz) * 0.16);
            r = 0.04 + line * fog * 0.95;
            g = 0.02 + line * fog * 0.18;
            b = 0.12 + line * fog * 0.85;
          }
          const hglow = Math.exp(-Math.abs(dy) * 18.0);
          r += hglow * 0.72; g += hglow * 0.14; b += hglow * 0.88;
        } else {
          // Theme 2: Sunset Canyon (Blazing Amber Sun + Crimson Clouds + Water Reflection)
          const sunDot = Math.max(0, dx * -0.70 + dy * 0.24 + dz * 0.67);
          if (dy >= 0) {
            const t = Math.pow(dy, 0.5);
            r = 1.00 * (1 - t) + 0.10 * t;
            g = 0.44 * (1 - t) + 0.12 * t;
            b = 0.18 * (1 - t) + 0.34 * t;
            const sun = Math.pow(sunDot, 16.0) * 0.8 + Math.pow(sunDot, 180.0) * 1.6;
            r += sun * 1.0; g += sun * 0.78; b += sun * 0.32;
            const mtn = 0.07 + 0.06 * Math.sin(az * 4.0) + 0.03 * Math.cos(az * 9.0);
            if (dy < mtn) {
              r = 0.14; g = 0.07; b = 0.16;
            }
          } else {
            // Rippled twilight water reflection
            const reflSun = Math.pow(Math.max(0, dx * -0.70 + (-dy) * 0.24 + dz * 0.67), 32.0);
            const ripple = 0.5 + 0.5 * Math.sin(dy * 90.0 + az * 6.0);
            r = 0.12 + reflSun * (0.7 + 0.4 * ripple);
            g = 0.09 + reflSun * (0.35 + 0.25 * ripple);
            b = 0.22 + (1 + dy) * 0.14;
          }
          const hglow = Math.exp(-Math.abs(dy) * 12.0) * 0.32;
          r += hglow * 1.0; g += hglow * 0.52; b += hglow * 0.18;
        }

        out[ptr++] = Math.round(clamp01(r) * 255);
        out[ptr++] = Math.round(clamp01(g) * 255);
        out[ptr++] = Math.round(clamp01(b) * 255);
        out[ptr++] = 255;
      }
    }
  }
  return out;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
}

export interface VoxelItem {
  isActive: number;
  r: number;
  g: number;
  b: number;
}

/**
 * Generates a 7x7x7 voxel sculpture (343 items in x-fastest, then y, then z order)
 * matching official TypeGPU rendering/box-raytracing + two extra geometric sculptures.
 */
export function generateVoxelSculpture(preset: 0 | 1 | 2): VoxelItem[] {
  const X = 7;
  const Y = 7;
  const Z = 7;
  const items: VoxelItem[] = [];
  for (let k = 0; k < Z; k++) {
    for (let j = 0; j < Y; j++) {
      for (let i = 0; i < X; i++) {
        let isActive = 0;
        let r = 0;
        let g = 0;
        let b = 0;

        if (preset === 0) {
          // Preset 0: Official TypeGPU Rainbow Prism (7 - i + j + (7 - k) > 6)
          isActive = X - i + j + (Z - k) > 6 ? 1 : 0;
          r = clamp01(0.12 + (i / (X - 1)) * 0.88);
          g = clamp01(0.10 + (j / (Y - 1)) * 0.88);
          b = clamp01(0.15 + (k / (Z - 1)) * 0.65 + ((X - 1 - i) / (X - 1)) * 0.35);
        } else if (preset === 1) {
          // Preset 1: Hollow Menger-style Architectural Lattice + Cyan/Gold Core
          const edgeX = i === 0 || i === 6;
          const edgeY = j === 0 || j === 6;
          const edgeZ = k === 0 || k === 6;
          const edgeCnt = (edgeX ? 1 : 0) + (edgeY ? 1 : 0) + (edgeZ ? 1 : 0);
          const centerCross =
            (i === 3 && j === 3) || (j === 3 && k === 3) || (i === 3 && k === 3);
          const core = Math.abs(i - 3) <= 1 && Math.abs(j - 3) <= 1 && Math.abs(k - 3) <= 1 &&
            (Math.abs(i - 3) + Math.abs(j - 3) + Math.abs(k - 3) <= 1);
          if (edgeCnt >= 2) {
            isActive = 1;
            r = 0.14 + (i / 6) * 0.35;
            g = 0.62 + (j / 6) * 0.35;
            b = 0.98;
          } else if (core) {
            isActive = 1;
            r = 1.0;
            g = 0.72;
            b = 0.14;
          } else if (centerCross) {
            isActive = 1;
            r = 0.96;
            g = 0.24;
            b = 0.68;
          }
        } else {
          // Preset 2: Concentric Octahedron Crystal Shell + Glowing Core
          const dist = Math.abs(i - 3) + Math.abs(j - 3) + Math.abs(k - 3);
          if (dist <= 1) {
            isActive = 1;
            r = 1.0;
            g = 0.88;
            b = 0.22;
          } else if (dist === 3 || dist === 4) {
            isActive = 1;
            const t = (j + k) / 12;
            r = clamp01(0.18 + t * 0.78);
            g = clamp01(0.88 - Math.abs(t - 0.5) * 0.7);
            b = clamp01(0.96 - t * 0.52);
          }
        }

        items.push({ isActive, r, g, b });
      }
    }
  }
  return items;
}

export interface ProceduralMaterialTextures {
  albedoRgba: Uint8Array;
  normalRoughRgba: Uint8Array;
  size: number;
}

/**
 * Generates seamlessly tileable 2D Albedo + Tangent-Space Normal/Roughness textures
 * for rendering/triplanar-mapping (Stone / Tech Circuit / Marble).
 */
export function generateTriplanarMaterial(
  theme: 0 | 1 | 2,
  size = 128,
): ProceduralMaterialTextures {
  const albedo = new Uint8Array(size * size * 4);
  const normalRough = new Uint8Array(size * size * 4);
  const height = new Float32Array(size * size);
  const rough = new Float32Array(size * size);

  const hash2 = (x: number, y: number): number => {
    const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
    return s - Math.floor(s);
  };

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const idx = y * size + x;
      let r = 0.5;
      let g = 0.5;
      let b = 0.5;
      let h = 0.5;
      let rg = 0.5;

      if (theme === 0) {
        // Theme 0: Layered Warm Cobblestone / Architectural Masonry
        const rows = 4;
        const cols = 4;
        const ry = Math.floor(v * rows);
        const shift = (ry & 1) ? 0.5 : 0.0;
        const ux = (u * cols + shift) % cols;
        const rx = Math.floor(ux);
        const fx = ux - rx;
        const fy = v * rows - ry;

        const edgeX = Math.min(fx, 1.0 - fx);
        const edgeY = Math.min(fy, 1.0 - fy);
        const mortar = smoothstep(0.035, 0.09, Math.min(edgeX, edgeY));

        const idRand = hash2(rx + 17, ry + 31);
        const micro =
          0.5 +
          0.25 * Math.sin((u * 12.0 + idRand * 5.0) * Math.PI * 2) *
            Math.cos((v * 12.0 - idRand * 3.0) * Math.PI * 2) +
          0.25 * Math.sin((u * 24.0 - v * 20.0) * Math.PI * 2);

        const stoneR = 0.62 + idRand * 0.22 - micro * 0.12;
        const stoneG = 0.46 + idRand * 0.16 - micro * 0.10;
        const stoneB = 0.34 + idRand * 0.10 - micro * 0.08;

        r = 0.18 * (1 - mortar) + stoneR * mortar;
        g = 0.17 * (1 - mortar) + stoneG * mortar;
        b = 0.16 * (1 - mortar) + stoneB * mortar;
        h = mortar * (0.68 + 0.28 * micro);
        rg = 0.88 * (1 - mortar) + (0.48 + 0.24 * micro) * mortar;
      } else if (theme === 1) {
        // Theme 1: Sci-Fi Tech Circuit Grid (Dark Slate + Glowing Cyan & Gold Traces)
        const cells = 4;
        const gx = u * cells;
        const gy = v * cells;
        const ix = Math.floor(gx);
        const iy = Math.floor(gy);
        const fx = gx - ix;
        const fy = gy - iy;

        const border = Math.min(Math.min(fx, 1 - fx), Math.min(fy, 1 - fy));
        const groove = 1.0 - smoothstep(0.025, 0.06, border);

        const traceH = 1.0 - smoothstep(0.03, 0.065, Math.abs(fy - 0.5));
        const traceV = 1.0 - smoothstep(0.03, 0.065, Math.abs(fx - 0.5));
        const padD = Math.hypot(fx - 0.5, fy - 0.5);
        const pad = 1.0 - smoothstep(0.14, 0.18, padD);
        const ring = 1.0 - smoothstep(0.02, 0.05, Math.abs(padD - 0.26));

        const isGold = ((ix + iy) & 1) === 0;
        const trace = Math.max(traceH, traceV);
        const brushed = 0.03 * Math.sin(v * Math.PI * 32.0);

        r = 0.08 + brushed;
        g = 0.12 + brushed;
        b = 0.20 + brushed;

        if (isGold) {
          r += trace * 0.82 + pad * 0.90 + ring * 0.35;
          g += trace * 0.58 + pad * 0.68 + ring * 0.25;
          b += trace * 0.10 + pad * 0.14;
        } else {
          r += trace * 0.08 + pad * 0.12 + ring * 0.15;
          g += trace * 0.78 + pad * 0.88 + ring * 0.52;
          b += trace * 0.92 + pad * 0.95 + ring * 0.68;
        }

        r *= 1.0 - groove * 0.65;
        g *= 1.0 - groove * 0.65;
        b *= 1.0 - groove * 0.65;
        h = clamp01(0.45 + trace * 0.28 + pad * 0.35 - groove * 0.38);
        rg = clamp01(0.42 - trace * 0.22 - pad * 0.28 + groove * 0.35);
      } else {
        // Theme 2: Swirled Emerald / Ivory / Gold Mineral Marble
        const a = u * Math.PI * 2;
        const c = v * Math.PI * 2;
        const warp =
          0.65 * Math.sin(a * 2.0 + c * 1.0) +
          0.35 * Math.cos(a * 3.0 - c * 2.0) +
          0.22 * Math.sin(a * 5.0 + c * 4.0);
        const veinRaw = Math.abs(Math.sin((u + v) * Math.PI * 3.0 + warp * 1.9));
        const vein = Math.pow(1.0 - veinRaw, 6.0);
        const goldVein = Math.pow(1.0 - Math.abs(Math.sin((u * 2.0 - v) * Math.PI * 2.0 - warp * 1.5)), 10.0);
        const band = 0.5 + 0.5 * Math.sin((u * 2.0 + v * 2.0) * Math.PI + warp * 1.4);

        r = 0.78 + band * 0.16 - vein * 0.58 + goldVein * 0.22;
        g = 0.84 + band * 0.12 - vein * 0.36 + goldVein * 0.12;
        b = 0.82 + band * 0.10 - vein * 0.42 - goldVein * 0.48;
        h = clamp01(0.65 - vein * 0.30 + goldVein * 0.18 + band * 0.08);
        rg = clamp01(0.16 + vein * 0.32 - goldVein * 0.08);
      }

      const o = idx * 4;
      albedo[o] = Math.round(clamp01(r) * 255);
      albedo[o + 1] = Math.round(clamp01(g) * 255);
      albedo[o + 2] = Math.round(clamp01(b) * 255);
      albedo[o + 3] = 255;
      height[idx] = h;
      rough[idx] = rg;
    }
  }

  // Derive tileable tangent-space normal map from heightfield via central differences
  const strength = theme === 2 ? 2.2 : 3.6;
  for (let y = 0; y < size; y++) {
    const ym = (y - 1 + size) & (size - 1);
    const yp = (y + 1) & (size - 1);
    for (let x = 0; x < size; x++) {
      const xm = (x - 1 + size) & (size - 1);
      const xp = (x + 1) & (size - 1);
      const dx = (height[y * size + xp]! - height[y * size + xm]!) * strength;
      const dy = (height[yp * size + x]! - height[ym * size + x]!) * strength;
      let nx = -dx;
      let ny = -dy;
      let nz = 1.0;
      const invL = 1.0 / Math.hypot(nx, ny, nz);
      nx *= invL;
      ny *= invL;
      nz *= invL;
      const o = (y * size + x) * 4;
      normalRough[o] = Math.round((nx * 0.5 + 0.5) * 255);
      normalRough[o + 1] = Math.round((ny * 0.5 + 0.5) * 255);
      normalRough[o + 2] = Math.round((nz * 0.5 + 0.5) * 255);
      normalRough[o + 3] = Math.round(clamp01(rough[y * size + x]!) * 255);
    }
  }

  return { albedoRgba: albedo, normalRoughRgba: normalRough, size };
}
