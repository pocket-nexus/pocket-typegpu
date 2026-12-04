/**
 * Compile-time TypeGPU `'use gpu'` TypeScript DSL type stubs for `.tgpu.ts` shader modules.
 * Transpiled at build time by `tgsl-transpiler.ts` into WGSL -> RSX NV40 / Cell 6xSPU.
 */

/* eslint-disable @typescript-eslint/no-explicit-any */
export namespace d {
  export type v2f = any;
  export type v3f = any;
  export type v4f = any;
  export type v2u = any;
  export type v3u = any;
  export type v4u = any;
  export type m2x2f = any;
  export type m3x3f = any;
  export type m4x4f = any;

  export const f32: any = (v?: any) => v;
  export const u32: any = (v?: any) => v;
  export const i32: any = (v?: any) => v;
  export const bool: any = (v?: any) => v;
  export const vec2f: any = (...a: any[]) => a;
  export const vec3f: any = (...a: any[]) => a;
  export const vec4f: any = (...a: any[]) => a;
  export const vec2u: any = (...a: any[]) => a;
  export const vec3u: any = (...a: any[]) => a;
  export const vec4u: any = (...a: any[]) => a;
  export const mat2x2f: any = (...a: any[]) => a;
  export const mat3x3f: any = (...a: any[]) => a;
  export const mat4x4f: any = (...a: any[]) => a;
  export const struct: any = (fields: any) => Object.assign((v?: any) => v, fields);
  export const arrayOf: any = (elem: any, count?: number) => ({ elem, count });
  export const builtin = {
    vertexIndex: 'vertex_index',
    instanceIndex: 'instance_index',
    position: 'position',
    globalInvocationId: 'global_invocation_id',
  } as const;
}

export const std: Record<string, any> = new Proxy({}, { get: () => (...a: any[]) => a[0] });

export const tgpu = {
  uniform: (_schema: any, _stage?: 'vertex' | 'fragment' | 'compute'): { $: any } => ({ $: {} }),
  storage: (_schema: any, _mode?: 'read' | 'read_write'): { $: any } => ({ $: [] }),
  texture2d: (): any => ({}),
  sampler: (): any => ({}),
  slot: <T>(def: T): { $: T } => ({ $: def }),
  vertexFn: (_spec: any) => (fn: any) => fn,
  fragmentFn: (_spec: any) => (fn: any) => fn,
  computeFn: (_spec: any) => (fn: any) => fn,
};
