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
  export type v2i = any;
  export type v3i = any;
  export type v4i = any;
  export type m2x2f = any;
  export type m3x3f = any;
  export type m4x4f = any;

  export const f32: any = (v?: any) => v;
  export const u32: any = (v?: any) => v;
  export const i32: any = (v?: any) => v;
  export const bool: any = (v?: any) => v;
  export const atomic: any = (t: any) => t;
  export const vec2f: any = (...a: any[]) => a;
  export const vec3f: any = (...a: any[]) => a;
  export const vec4f: any = (...a: any[]) => a;
  export const vec2u: any = (...a: any[]) => a;
  export const vec3u: any = (...a: any[]) => a;
  export const vec4u: any = (...a: any[]) => a;
  export const vec2i: any = (...a: any[]) => a;
  export const vec3i: any = (...a: any[]) => a;
  export const vec4i: any = (...a: any[]) => a;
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
    localInvocationId: 'local_invocation_id',
    localInvocationIndex: 'local_invocation_index',
    workgroupId: 'workgroup_id',
    numWorkgroups: 'num_workgroups',
  } as const;
}

export const std: Record<string, any> = new Proxy({}, { get: () => (...a: any[]) => a[0] });

export const tgpu = {
  uniform: (_schema: any, _stage?: 'vertex' | 'fragment' | 'compute'): { $: any } => ({ $: {} }),
  storage: (_schema: any, _mode?: 'read' | 'read_write'): { $: any } => ({ $: [] }),
  workgroupVar: (_schema: any): { $: any } => ({ $: [] }),
  texture2d: (): any => ({}),
  texture3d: (): any => ({}),
  textureCube: (): any => ({}),
  sampler: (): any => ({}),
  slot: <T>(def: T): { $: T } => ({ $: def }),
  accessor: <T>(_schema: any, def?: T): { $: T } => ({ $: def as T }),
  fn: (_args: any[], _ret?: any) => (fn: any) => fn,
  unroll: (count: number, fn: (i: number) => void): void => {
    for (let i = 0; i < count; i++) fn(i);
  },
  vertexFn: (_spec: any) => (fn: any) => fn,
  fragmentFn: (_spec: any) => (fn: any) => fn,
  computeFn: (_spec: any) => (fn: any) => fn,
};

/** Built-in @typegpu/color compile-time stubs (resolved to WGSL by tgsl-transpiler) */
export const color = {
  oklabToRgb: (lab: d.v3f): d.v3f => lab,
  rgbToOklab: (rgb: d.v3f): d.v3f => rgb,
  oklabToLinearRgb: (lab: d.v3f): d.v3f => lab,
  linearRgbToOklab: (rgb: d.v3f): d.v3f => rgb,
  linearToSrgb: (rgb: d.v3f): d.v3f => rgb,
  srgbToLinear: (rgb: d.v3f): d.v3f => rgb,
};

/** Built-in @typegpu/sdf compile-time stubs (resolved to WGSL by tgsl-transpiler) */
export const sdf = {
  sdCircle: (_p: d.v2f, _r: number): number => 0,
  sdDisk: (_p: d.v2f, _r: number): number => 0,
  sdBox2d: (_p: d.v2f, _b: d.v2f): number => 0,
  sdRoundedBox2d: (_p: d.v2f, _b: d.v2f, _r: number): number => 0,
  sdBox3d: (_p: d.v3f, _b: d.v3f): number => 0,
  sdRoundedBox3d: (_p: d.v3f, _b: d.v3f, _r: number): number => 0,
  sdBoxFrame3d: (_p: d.v3f, _b: d.v3f, _e: number): number => 0,
  sdSphere: (_p: d.v3f, _r: number): number => 0,
  sdPlane: (_p: d.v3f, _n: d.v3f, _h: number): number => 0,
  sdTorus: (_p: d.v3f, _majorR: number, _minorR: number): number => 0,
};
