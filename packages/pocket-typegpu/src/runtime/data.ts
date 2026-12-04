/**
 * TypeGPU-compatible `d` data constructors & schema descriptors for pocket-typegpu runtime.
 */

export interface Vec2f { readonly kind: 'vec2f'; x: number; y: number }
export interface Vec3f { readonly kind: 'vec3f'; x: number; y: number; z: number }
export interface Vec4f { readonly kind: 'vec4f'; x: number; y: number; z: number; w: number }
export interface Mat2x2f { readonly kind: 'mat2x2f'; readonly values: Float32Array }
export interface Mat3x3f { readonly kind: 'mat3x3f'; readonly values: Float32Array }
export interface Mat4x4f { readonly kind: 'mat4x4f'; readonly values: Float32Array }

function flattenMatArgs(args: (number | Vec2f | Vec3f | Vec4f | Float32Array | readonly number[])[], expected: number): Float32Array {
  const out = new Float32Array(expected);
  if (args.length === 1) {
    const a0 = args[0]!;
    if (a0 instanceof Float32Array || Array.isArray(a0)) {
      for (let i = 0; i < Math.min(expected, a0.length); i++) out[i] = a0[i]!;
      return out;
    }
  }
  let idx = 0;
  for (const a of args) {
    if (typeof a === 'number') {
      if (idx < expected) out[idx++] = a;
    } else if (a instanceof Float32Array || Array.isArray(a)) {
      for (let i = 0; i < a.length && idx < expected; i++) out[idx++] = a[i]!;
    } else if (a && typeof a === 'object') {
      const v = a as { x?: number; y?: number; z?: number; w?: number };
      if (v.x !== undefined && idx < expected) out[idx++] = v.x;
      if (v.y !== undefined && idx < expected) out[idx++] = v.y;
      if (v.z !== undefined && idx < expected) out[idx++] = v.z;
      if (v.w !== undefined && idx < expected) out[idx++] = v.w;
    }
  }
  return out;
}

export const d = {
  f32: Object.assign((v = 0) => v, { kind: 'f32' as const, floats: 1 }),
  u32: Object.assign((v = 0) => v >>> 0, { kind: 'u32' as const, floats: 1 }),
  i32: Object.assign((v = 0) => v | 0, { kind: 'i32' as const, floats: 1 }),

  vec2f(x = 0, y = x): Vec2f {
    return { kind: 'vec2f', x, y };
  },
  vec3f(x = 0, y = x, z = x): Vec3f {
    return { kind: 'vec3f', x, y, z };
  },
  vec4f(x: number | Vec3f = 0, y?: number, z?: number, w?: number): Vec4f {
    if (typeof x === 'object' && x.kind === 'vec3f') {
      return { kind: 'vec4f', x: x.x, y: x.y, z: x.z, w: y ?? 1 };
    }
    const nx = x as number;
    return { kind: 'vec4f', x: nx, y: y ?? nx, z: z ?? nx, w: w ?? nx };
  },
  mat2x2f(...args: (number | Vec2f | Float32Array | readonly number[])[]): Mat2x2f {
    return { kind: 'mat2x2f', values: flattenMatArgs(args, 4) };
  },
  mat3x3f(...args: (number | Vec3f | Float32Array | readonly number[])[]): Mat3x3f {
    return { kind: 'mat3x3f', values: flattenMatArgs(args, 9) };
  },
  mat4x4f(...args: (number | Vec4f | Float32Array | readonly number[])[]): Mat4x4f {
    return { kind: 'mat4x4f', values: flattenMatArgs(args, 16) };
  },
  struct<T extends Record<string, unknown>>(fields: T) {
    return { kind: 'struct' as const, fields };
  },
  arrayOf<T>(elem: T, count = 0) {
    return { kind: 'array' as const, elem, count };
  },
};

export type UniformValue =
  | number
  | Vec2f
  | Vec3f
  | Vec4f
  | Mat2x2f
  | Mat3x3f
  | Mat4x4f
  | Float32Array
  | readonly number[]
  | Record<string, unknown>;
