/**
 * TypeGPU-compatible `d` data constructors & schema descriptors for pocket-typegpu runtime.
 */

export interface Vec2f { readonly kind: 'vec2f'; x: number; y: number }
export interface Vec3f { readonly kind: 'vec3f'; x: number; y: number; z: number }
export interface Vec4f { readonly kind: 'vec4f'; x: number; y: number; z: number; w: number }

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
  struct<T extends Record<string, unknown>>(fields: T) {
    return { kind: 'struct' as const, fields };
  },
  arrayOf<T>(elem: T, count = 0) {
    return { kind: 'array' as const, elem, count };
  },
};

export type UniformValue = number | Vec2f | Vec3f | Vec4f | Record<string, unknown>;
