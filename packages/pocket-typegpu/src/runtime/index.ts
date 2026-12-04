/**
 * pocket-typegpu Runtime Shim (TypeGPU-compatible API running on PS3 QuickJS + RSX NV40 + Cell 6xSPU).
 * M2.2: Full 3D RSX Pipeline State, BindGroups, Vertex/Index Buffers, Offscreen RTTs & Hardware CubeMaps.
 */

import { TGPU_MANIFEST } from '../../../../generated/manifest.ts';
import type { UniformValue, Vec2f, Vec3f, Vec4f } from './data.ts';
export { d } from './data.ts';

export type RenderScaleName = '1080p' | '720p' | '540p' | '360p';

export type CompareFunction =
  | 'less'
  | 'lequal'
  | 'less-equal'
  | 'greater'
  | 'gequal'
  | 'greater-equal'
  | 'equal'
  | 'not-equal'
  | 'always'
  | 'never';

export type StencilOperation = 'keep' | 'zero' | 'replace' | 'incr' | 'decr' | 'invert';
export type BlendMode = 'none' | 'alpha' | 'additive';
export type CullMode = 'none' | 'back' | 'front';
export type FrontFace = 'ccw' | 'cw';
export type PrimitiveTopology = 'triangle-list' | 'line-list' | 'point-list';

export interface StencilStateOptions {
  enable?: boolean;
  func?: CompareFunction;
  ref?: number;
  readMask?: number;
  writeMask?: number;
  failOp?: StencilOperation;
  zFailOp?: StencilOperation;
  passOp?: StencilOperation;
}

export interface PipelineStateOptions {
  depthTest?: boolean;
  depthWrite?: boolean;
  depthCompare?: CompareFunction;
  colorWrite?: boolean | number;
  stencil?: StencilStateOptions;
  blend?: BlendMode;
  cullMode?: CullMode;
  frontFace?: FrontFace;
  topology?: PrimitiveTopology;
}

export interface VertexAttribDescriptor {
  vreg: number;
  comps: 1 | 2 | 3 | 4;
  type?: 'f32' | 'u8';
  offset: number;
}

export interface VertexLayoutDescriptor {
  stride: number;
  attribs: readonly VertexAttribDescriptor[];
}

export interface TgpuNativeStats {
  drawCalls: number;
  triangles: number;
  renderW: number;
  renderH: number;
  tvW: number;
  tvH: number;
  vramBytes: number;
  gpuMs: number;
  pipelines: number;
  activeSpus: number;
  spuMs: number;
  spuDispatches: number;
}

interface NativeTgpuBridge {
  createPipeline(vpo: Uint8Array, fpo: Uint8Array): number;
  createBuffer(byteSize: number): number;
  writeBuffer(bufId: number, offset: number, data: ArrayBufferView): boolean;
  readBuffer(bufId: number, byteOffset?: number, byteLength?: number): ArrayBuffer | null;
  createComputeBuffer(byteSize: number): number;
  writeComputeBuffer(bufId: number, data: ArrayBufferView, offset?: number): boolean;
  readComputeBuffer(bufId: number, byteOffset?: number, byteLength?: number): ArrayBuffer | null;
  uploadComputeBufferToVertexBuffer(
    bufId: number,
    vbufId: number,
    byteOffset?: number,
    byteLength?: number,
  ): boolean;
  uploadComputeBufferToTexture(
    bufId: number,
    texId: number,
    w: number,
    h: number,
    mode: number,
  ): boolean;
  uploadComputeBufferToTexture3D(
    bufId: number,
    texId: number,
    w: number,
    h: number,
    d: number,
    mode: number,
  ): boolean;
  createVertexBuffer(dataOrBytes: ArrayBufferView | number): number;
  updateVertexBuffer(vbufId: number, offset: number, data: ArrayBufferView): boolean;
  createIndexBuffer(data: ArrayBufferView, is32Bit?: boolean): number;
  createTexture(w: number, h: number, linear: boolean, repeat: boolean): number;
  uploadTexture(texId: number, rgba: Uint8Array): boolean;
  createCubeTexture(size: number, facesRgba: Uint8Array, linear?: boolean): number;
  uploadCubeTexture(texId: number, facesRgba: Uint8Array): boolean;
  createTexture3D(
    w: number,
    h: number,
    d: number,
    rgba: Uint8Array,
    linear?: boolean,
    repeat?: boolean,
  ): number;
  updateTexture3D(texId: number, rgba: Uint8Array): boolean;
  createRenderTarget(
    w: number,
    h: number,
    withDepth?: boolean,
    linear?: boolean,
  ): { rtId: number; texId: number } | null;
  beginRenderTarget(
    rtId: number,
    clearArgb: number,
    clearColor: boolean,
    clearDepth: boolean,
    clearStencil: boolean,
    stencilVal?: number,
  ): void;
  endRenderTarget(): void;
  createCubeRenderTarget(
    size: number,
    withDepth?: boolean,
    linear?: boolean,
  ): { cubeRtId: number; texId: number } | null;
  beginCubeRenderTargetFace(
    cubeRtId: number,
    face: number,
    clearArgb: number,
    clearColor: boolean,
    clearDepth: boolean,
  ): void;
  endCubeRenderTargetFace(cubeRtId: number, face: number): void;
  clear(
    argb: number,
    clearColor: boolean,
    clearDepth: boolean,
    clearStencil: boolean,
    stencilVal?: number,
  ): void;
  bindTexture(unit: number, texId: number, linear?: boolean): void;
  setState(state?: PipelineStateOptions): void;
  syncGridToTexture(texId: number, bufId: number, w: number, h: number): boolean;
  dispatchCompute(
    kernelId: number,
    dimX: number,
    dimY: number,
    uniforms: ArrayBufferView,
    inBufId: number,
    outBufId: number,
    elemCount: number,
    elemBytes: number,
  ): boolean;
  dispatchComputeGeneric(
    kernelId: number,
    bufIds: readonly number[],
    bufFlags: readonly number[],
    params: ArrayBufferView,
    wgX: number,
    wgY: number,
    wgZ: number,
    totalX?: number,
    totalY?: number,
    totalZ?: number,
    wgSizeX?: number,
    wgSizeY?: number,
    wgSizeZ?: number,
    writeElemBytes?: number,
  ): boolean;
  setRenderScale(mode: number): void;
  beginFrame(r: number, g: number, b: number, a: number): void;
  draw(
    pipeId: number,
    vertCount: number,
    instCount: number,
    vertBufId: number,
    instBufId: number,
    tex0Id: number,
    vpConsts: Float32Array,
    vpSlots: number,
    fpConsts: Float32Array,
    fpSlots: number,
  ): void;
  draw3D(
    pipeId: number,
    vbufId: number,
    stride: number,
    attribs: readonly VertexAttribDescriptor[],
    ibufId: number,
    count: number,
    first: number,
    texIds: readonly number[],
    vpConsts: Float32Array,
    vpSlots: number,
    fpConsts: Float32Array,
    fpSlots: number,
    state?: PipelineStateOptions,
  ): void;
  endFrame(): void;
  nowMs(): number;
  getStats(): TgpuNativeStats;
}

declare global {
  // eslint-disable-next-line no-var
  var __tgpu: NativeTgpuBridge | undefined;
}

const SCALE_TO_MODE: Record<RenderScaleName, number> = {
  '1080p': 0,
  '720p': 1,
  '540p': 2,
  '360p': 3,
};

function getNative(): NativeTgpuBridge {
  if (!globalThis.__tgpu) {
    throw new Error('pocket-typegpu: native PS3 __tgpu bridge not installed');
  }
  return globalThis.__tgpu;
}

export function packArgbHex(rgba: readonly [number, number, number, number]): number {
  const r = Math.max(0, Math.min(255, Math.round(rgba[0] * 255)));
  const g = Math.max(0, Math.min(255, Math.round(rgba[1] * 255)));
  const b = Math.max(0, Math.min(255, Math.round(rgba[2] * 255)));
  const a = Math.max(0, Math.min(255, Math.round(rgba[3] * 255)));
  return (((a << 24) | (r << 16) | (g << 8) | b) >>> 0);
}

export type ResourceReader = (key: string) => Uint8Array;

export interface PocketTgpuUniform<T extends Record<string, unknown>> {
  readonly values: T;
  write(data: T): void;
  patch(partial: Partial<T>): void;
}

export type BufferElementFormat = 'f32' | 'u32' | 'i32' | 'u8';
export type ComputeTextureUploadMode = 'u32-gray' | 'f32-heatmap' | 'vec4f-rgba' | 'u32-rgba';
export type ComputeTexture3DUploadMode = 'f32-volume' | 'f32-plasma' | 'vec4f-rgba' | 'u32-rgba' | 'u32-volume';

export const TGPU_BUF_FLAG_READ = 1;
export const TGPU_BUF_FLAG_WRITE = 2;
export const TGPU_BUF_FLAG_SLICE = 4;
export const TGPU_BUF_FLAG_ATOMIC = 8;

export interface PocketTgpuBuffer {
  readonly id: number;
  readonly byteSize: number;
  readonly elementFormat: BufferElementFormat;
  write(data: ArrayBufferView, offset?: number): void;
  read(format?: BufferElementFormat, byteOffset?: number, byteLength?: number): Float32Array | Uint32Array | Int32Array | Uint8Array;
  readFloat32(byteOffset?: number, byteLength?: number): Float32Array;
  readUint32(byteOffset?: number, byteLength?: number): Uint32Array;
  readBytes(byteOffset?: number, byteLength?: number): Uint8Array;
  uploadToVertexBuffer(vbuf: PocketTgpuVertexBuffer, byteOffset?: number, byteLength?: number): boolean;
  uploadToTexture(
    tex: PocketTgpuTexture,
    mode?: ComputeTextureUploadMode,
    width?: number,
    height?: number,
  ): boolean;
  uploadToTexture3D(
    tex: PocketTgpuTexture3D,
    w?: number,
    h?: number,
    d?: number,
    mode?: ComputeTexture3DUploadMode,
  ): boolean;
}

export interface PocketTgpuVertexBuffer {
  readonly id: number;
  readonly byteSize: number;
  update(data: ArrayBufferView, offset?: number): void;
}

export interface PocketTgpuIndexBuffer {
  readonly id: number;
  readonly indexCount: number;
  readonly is32Bit: boolean;
}

export interface PocketTgpuTexture {
  readonly id: number;
  readonly width: number;
  readonly height: number;
  readonly depth?: number;
  readonly isCube?: boolean;
  readonly is3D?: boolean;
  uploadRgba?(rgba: Uint8Array): void;
  syncFromU32Buffer(buf: PocketTgpuBuffer): void;
}

export interface PocketTgpuCubeTexture extends PocketTgpuTexture {
  readonly size: number;
  readonly isCube: true;
  uploadFaces(facesRgba: Uint8Array): void;
}

export interface PocketTgpuTexture3D extends PocketTgpuTexture {
  readonly depth: number;
  readonly is3D: true;
  uploadRgba(rgba: Uint8Array): void;
}

export interface PocketTgpuDataTexture {
  readonly texture: PocketTgpuTexture | PocketTgpuTexture3D;
  readonly dims: 1 | 2 | 3;
  readonly logicalSize: readonly [number, number, number];
  readonly texSize: readonly [number, number, number];
  update(rgba: Uint8Array): void;
}

export interface PocketTgpuRenderTarget {
  readonly rtId: number;
  readonly width: number;
  readonly height: number;
  readonly withDepth: boolean;
  readonly texture: PocketTgpuTexture;
}

export interface PocketTgpuCubeRenderTarget {
  readonly cubeRtId: number;
  readonly size: number;
  readonly withDepth: boolean;
  readonly texture: PocketTgpuCubeTexture;
}

export type BindGroupLayoutEntry =
  | { uniform: unknown; stage?: 'vertex' | 'fragment' | 'all' }
  | { texture: '2d' | '3d' | 'cube'; unit?: number }
  | { sampler: 'filtering' | 'non-filtering' };

export interface PocketTgpuBindGroupLayout<
  T extends Record<string, BindGroupLayoutEntry> = Record<string, BindGroupLayoutEntry>,
> {
  readonly entries: T;
}

export type BindGroupResource =
  | PocketTgpuUniform<Record<string, unknown>>
  | PocketTgpuTexture
  | PocketTgpuCubeTexture
  | { readonly sampler: true };

export interface PocketTgpuBindGroup {
  readonly layout: PocketTgpuBindGroupLayout;
  readonly resources: Record<string, BindGroupResource>;
}

export interface CompiledPipelineInfo {
  readonly id: string;
  readonly vpInstr: number;
  readonly fpInstr: number;
  readonly vpRegs: number;
  readonly fpRegs: number;
  readonly vpBytes: number;
  readonly fpBytes: number;
  readonly fpHasLoops: boolean;
  readonly fpAssembler: 'native-nv40' | 'cgcomp';
}

export type UniformFieldMeta = {
  readonly uniform?: string;
  readonly field: string;
  readonly type?: string;
  readonly slot: number;
  readonly comp: number;
  readonly floats: number;
};

function packMatrixColumns(
  out: Float32Array,
  startSlot: number,
  cols: number,
  rows: number,
  arr: Float32Array | readonly number[],
) {
  const stride = arr.length >= cols * 4 ? 4 : rows;
  for (let c = 0; c < cols; c++) {
    const dstBase = (startSlot + c) * 4;
    const srcBase = c * stride;
    for (let r = 0; r < rows; r++) {
      out[dstBase + r] = arr[srcBase + r] ?? 0;
    }
    for (let r = rows; r < 4; r++) {
      out[dstBase + r] = 0;
    }
  }
}

function lookupUniformField(src: Record<string, unknown>, field: string): unknown {
  if (field in src) return src[field];
  // Support indexed array field paths such as "bones[0]" or "nested.arr[2]"
  const bracketIdx = field.indexOf('[');
  if (bracketIdx >= 0 && field.endsWith(']')) {
    const base = field.slice(0, bracketIdx);
    const idx = parseInt(field.slice(bracketIdx + 1, -1), 10);
    const arr = base ? src[base] : src.value;
    if (Array.isArray(arr) && idx >= 0 && idx < arr.length) return arr[idx];
  }
  return undefined;
}

export function packUniforms(
  out: Float32Array,
  fields: readonly UniformFieldMeta[],
  src: Record<string, unknown> | undefined,
) {
  if (!src) return;
  for (let i = 0; i < fields.length; i++) {
    const f = fields[i]!;
    let raw: unknown;
    if (f.field) {
      raw = lookupUniformField(src, f.field);
      if (raw === undefined && f.uniform && typeof src[f.uniform] === 'object' && src[f.uniform] !== null) {
        raw = lookupUniformField(src[f.uniform] as Record<string, unknown>, f.field);
      }
    } else {
      raw = f.uniform && src[f.uniform] !== undefined ? src[f.uniform] : src.value;
    }
    if (raw === undefined) continue;
    const base = f.slot * 4 + f.comp;

    const matMatch = f.type ? /^mat([234])x([234])f?$/.exec(f.type) : null;
    const matCols = matMatch
      ? Number(matMatch[1])
      : f.floats === 16
        ? 4
        : f.floats === 9
          ? 3
          : 0;
    const matRows = matMatch
      ? Number(matMatch[2])
      : f.floats === 16
        ? 4
        : f.floats === 9
          ? 3
          : 0;

    if (matCols > 0) {
      if (raw instanceof Float32Array || Array.isArray(raw)) {
        packMatrixColumns(out, f.slot, matCols, matRows, raw);
        continue;
      }
      if (raw && typeof raw === 'object' && 'values' in raw) {
        const vals = (raw as { values: Float32Array | readonly number[] }).values;
        packMatrixColumns(out, f.slot, matCols, matRows, vals);
        continue;
      }
    }

    if (typeof raw === 'number') {
      out[base] = raw;
    } else if (raw instanceof Float32Array || Array.isArray(raw)) {
      const n = Math.min(f.floats, raw.length);
      for (let k = 0; k < n; k++) out[base + k] = raw[k]!;
    } else if (raw && typeof raw === 'object') {
      const v = raw as { x?: number; y?: number; z?: number; w?: number };
      if (v.x !== undefined) out[base] = v.x;
      if (f.floats >= 2 && v.y !== undefined) out[base + 1] = v.y;
      if (f.floats >= 3 && v.z !== undefined) out[base + 2] = v.z;
      if (f.floats >= 4 && v.w !== undefined) out[base + 3] = v.w;
    }
  }
}

export class PocketTgpuRenderPipeline {
  readonly info: CompiledPipelineInfo;
  private readonly nativeId: number;
  private readonly vpSlots: number;
  private readonly fpSlots: number;
  private readonly vpMeta: readonly UniformFieldMeta[];
  private readonly fpMeta: readonly UniformFieldMeta[];
  private readonly vpBuf = new Float32Array(96);
  private readonly fpBuf = new Float32Array(96);

  private boundVpUniform?: Record<string, unknown>;
  private boundFpUniform?: Record<string, unknown>;
  private boundVertBuf = 0;
  private boundInstBuf = 0;
  private boundVramVbuf = 0;
  private boundVramIbuf = 0;
  private boundLayout?: VertexLayoutDescriptor;
  private readonly boundTexIds = [0, 0, 0, 0];
  private boundState?: PipelineStateOptions;

  constructor(
    meta: (typeof TGPU_MANIFEST.pipelines)[number],
    nativeId: number,
    defaultState?: PipelineStateOptions,
  ) {
    this.nativeId = nativeId;
    this.vpSlots = meta.vpUniformSlots;
    this.fpSlots = meta.fpUniformSlots;
    this.vpMeta = meta.vpUniforms;
    this.fpMeta = meta.fpUniforms;
    this.boundState = defaultState;
    this.info = {
      id: meta.id,
      vpInstr: meta.vpInstr,
      fpInstr: meta.fpInstr,
      vpRegs: meta.vpRegs,
      fpRegs: meta.fpRegs,
      vpBytes: meta.vpBytes,
      fpBytes: meta.fpBytes,
      fpHasLoops: meta.fpHasLoops,
      fpAssembler: meta.fpAssembler,
    };
  }

  withState(state?: PipelineStateOptions): this {
    this.boundState = state;
    return this;
  }

  withUniforms(opts: {
    vp?: PocketTgpuUniform<Record<string, unknown>>;
    fp?: PocketTgpuUniform<Record<string, unknown>>;
  }): this {
    if (opts.vp !== undefined) this.boundVpUniform = opts.vp.values;
    if (opts.fp !== undefined) this.boundFpUniform = opts.fp.values;
    return this;
  }

  withBindGroup(bg: PocketTgpuBindGroup): this {
    let nextTexUnit = 0;
    for (const [key, entry] of Object.entries(bg.layout.entries)) {
      const res = bg.resources[key];
      if (!res) continue;
      if ('uniform' in entry && 'values' in res) {
        const vals = (res as PocketTgpuUniform<Record<string, unknown>>).values;
        const stage = entry.stage ?? 'all';
        if (stage === 'vertex' || stage === 'all') {
          this.boundVpUniform = { ...(this.boundVpUniform ?? {}), ...vals, [key]: vals };
        }
        if (stage === 'fragment' || stage === 'all') {
          this.boundFpUniform = { ...(this.boundFpUniform ?? {}), ...vals, [key]: vals };
        }
      } else if ('texture' in entry && 'id' in res) {
        const unit = entry.unit ?? nextTexUnit++;
        if (unit >= 0 && unit < 4) {
          this.boundTexIds[unit] = (res as PocketTgpuTexture).id;
        }
      }
    }
    return this;
  }

  withVertexBuffer(buf: PocketTgpuBuffer): this {
    this.boundVertBuf = buf.id;
    return this;
  }

  withInstanceBuffer(buf: PocketTgpuBuffer): this {
    this.boundInstBuf = buf.id;
    return this;
  }

  withVertexLayout(layout: VertexLayoutDescriptor, vbuf: PocketTgpuVertexBuffer): this {
    this.boundLayout = layout;
    this.boundVramVbuf = vbuf.id;
    return this;
  }

  withIndexBuffer(ibuf: PocketTgpuIndexBuffer): this {
    this.boundVramIbuf = ibuf.id;
    return this;
  }

  withTexture(tex: PocketTgpuTexture, unit = 0): this {
    if (unit >= 0 && unit < 4) {
      this.boundTexIds[unit] = tex.id;
    }
    return this;
  }

  draw(vertexCount: number, instanceCount = 1): void {
    const n = getNative();
    if (this.vpSlots > 0) packUniforms(this.vpBuf, this.vpMeta, this.boundVpUniform);
    if (this.fpSlots > 0) packUniforms(this.fpBuf, this.fpMeta, this.boundFpUniform);
    if (this.boundState) {
      n.setState(this.boundState);
    }
    if (this.boundVramVbuf > 0 && this.boundLayout) {
      n.draw3D(
        this.nativeId,
        this.boundVramVbuf,
        this.boundLayout.stride,
        this.boundLayout.attribs,
        0,
        vertexCount,
        0,
        this.boundTexIds,
        this.vpBuf,
        this.vpSlots,
        this.fpBuf,
        this.fpSlots,
        this.boundState,
      );
      return;
    }
    for (let u = 1; u < 4; u++) {
      if (this.boundTexIds[u]! > 0) {
        n.bindTexture(u, this.boundTexIds[u]!);
      }
    }
    n.draw(
      this.nativeId,
      vertexCount,
      instanceCount,
      this.boundVertBuf,
      this.boundInstBuf,
      this.boundTexIds[0]!,
      this.vpBuf,
      this.vpSlots,
      this.fpBuf,
      this.fpSlots,
    );
  }

  drawIndexed(indexCount: number, firstIndex = 0): void {
    const n = getNative();
    if (!this.boundLayout || this.boundVramVbuf === 0 || this.boundVramIbuf === 0) {
      throw new Error(`pocket-typegpu: drawIndexed requires vertexLayout, vertexBuffer and indexBuffer`);
    }
    if (this.vpSlots > 0) packUniforms(this.vpBuf, this.vpMeta, this.boundVpUniform);
    if (this.fpSlots > 0) packUniforms(this.fpBuf, this.fpMeta, this.boundFpUniform);
    n.draw3D(
      this.nativeId,
      this.boundVramVbuf,
      this.boundLayout.stride,
      this.boundLayout.attribs,
      this.boundVramIbuf,
      indexCount,
      firstIndex,
      this.boundTexIds,
      this.vpBuf,
      this.vpSlots,
      this.fpBuf,
      this.fpSlots,
      this.boundState,
    );
  }

  drawVertices(vertexCount: number, firstVertex = 0): void {
    const n = getNative();
    if (!this.boundLayout || this.boundVramVbuf === 0) {
      throw new Error(`pocket-typegpu: drawVertices requires vertexLayout and vertexBuffer`);
    }
    if (this.vpSlots > 0) packUniforms(this.vpBuf, this.vpMeta, this.boundVpUniform);
    if (this.fpSlots > 0) packUniforms(this.fpBuf, this.fpMeta, this.boundFpUniform);
    n.draw3D(
      this.nativeId,
      this.boundVramVbuf,
      this.boundLayout.stride,
      this.boundLayout.attribs,
      0,
      vertexCount,
      firstVertex,
      this.boundTexIds,
      this.vpBuf,
      this.vpSlots,
      this.fpBuf,
      this.fpSlots,
      this.boundState,
    );
  }
}

export class PocketTgpuComputePipeline {
  readonly id: string;
  readonly kernelIndex: number;
  readonly workgroupSize: readonly [number, number, number];
  private readonly storages: readonly {
    readonly name: string;
    readonly slot: number;
    readonly elemType: string;
    readonly elemBytes: number;
    readonly access: string;
    readonly isAtomic?: boolean;
  }[];
  private boundBuffers: readonly PocketTgpuBuffer[] = [];
  private boundFlags?: readonly number[];
  private boundParams: ArrayBufferView = new Float32Array(4);

  constructor(meta: (typeof TGPU_MANIFEST.computes)[number]) {
    this.id = meta.id;
    this.kernelIndex = meta.kernelIndex;
    this.workgroupSize = meta.workgroupSize;
    this.storages = meta.storages;
  }

  withBuffers(buffers: readonly PocketTgpuBuffer[], flags?: readonly number[]): this {
    this.boundBuffers = buffers;
    this.boundFlags = flags;
    return this;
  }

  withParams(params: ArrayBufferView): this {
    this.boundParams = params;
    return this;
  }

  /**
   * Universal M2.4 Cell 6xSPU multi-buffer 1D/2D/3D workgroup compute dispatch.
   * Executes directly through auto-generated `tgpu_spu_dispatch_generated` with zero manual C glue.
   */
  dispatchWorkgroups(
    wgX: number,
    wgY = 1,
    wgZ = 1,
    opts?: {
      buffers?: readonly PocketTgpuBuffer[];
      flags?: readonly number[];
      params?: ArrayBufferView;
      totalX?: number;
      totalY?: number;
      totalZ?: number;
      preloadWrite?: boolean;
    },
  ): boolean {
    const bufs = opts?.buffers ?? this.boundBuffers;
    const params = opts?.params ?? this.boundParams;
    const bufIds = bufs.map((b) => b.id);
    const bufFlags: number[] = [];
    let minWriteElemBytes = 0;

    for (let i = 0; i < bufs.length; i++) {
      const sm = this.storages[i];
      if (opts?.flags && opts.flags[i] !== undefined) {
        bufFlags.push(opts.flags[i]!);
      } else if (this.boundFlags && this.boundFlags[i] !== undefined) {
        bufFlags.push(this.boundFlags[i]!);
      } else if (sm?.isAtomic) {
        bufFlags.push(TGPU_BUF_FLAG_READ | TGPU_BUF_FLAG_WRITE | TGPU_BUF_FLAG_ATOMIC);
      } else if (sm?.access === 'read_write') {
        const base = TGPU_BUF_FLAG_WRITE | TGPU_BUF_FLAG_SLICE;
        bufFlags.push(opts?.preloadWrite ? (base | TGPU_BUF_FLAG_READ) : base);
      } else {
        bufFlags.push(TGPU_BUF_FLAG_READ);
      }
      if (sm && sm.access === 'read_write' && !sm.isAtomic) {
        if (minWriteElemBytes === 0 || sm.elemBytes < minWriteElemBytes) {
          minWriteElemBytes = sm.elemBytes;
        }
      }
    }

    return getNative().dispatchComputeGeneric(
      this.kernelIndex,
      bufIds,
      bufFlags,
      params,
      Math.max(1, Math.trunc(wgX)),
      Math.max(1, Math.trunc(wgY)),
      Math.max(1, Math.trunc(wgZ)),
      opts?.totalX ?? 0,
      opts?.totalY ?? 0,
      opts?.totalZ ?? 0,
      this.workgroupSize[0],
      this.workgroupSize[1],
      this.workgroupSize[2],
      minWriteElemBytes || 4,
    );
  }

  dispatchThreads(opts: {
    dimX: number;
    dimY?: number;
    uniforms: ArrayBufferView;
    input: PocketTgpuBuffer;
    output: PocketTgpuBuffer;
    elemCount: number;
    elemBytes: number;
  }): boolean {
    return getNative().dispatchCompute(
      this.kernelIndex,
      opts.dimX,
      opts.dimY ?? 1,
      opts.uniforms,
      opts.input.id,
      opts.output.id,
      opts.elemCount,
      opts.elemBytes,
    );
  }
}

export class PocketTgpuRoot {
  private readonly readResource: ResourceReader;
  private readonly nativePipeCache = new Map<string, number>();
  private readonly pipelineCache = new Map<string, PocketTgpuRenderPipeline>();

  constructor(readResource: ResourceReader) {
    this.readResource = readResource;
  }

  createUniform<T extends Record<string, unknown>>(initial: T): PocketTgpuUniform<T> {
    const state = { ...initial };
    return {
      values: state,
      write(data: T) {
        Object.assign(state, data);
      },
      patch(partial: Partial<T>) {
        Object.assign(state, partial);
      },
    };
  }

  createBindGroupLayout<T extends Record<string, BindGroupLayoutEntry>>(
    entries: T,
  ): PocketTgpuBindGroupLayout<T> {
    return { entries };
  }

  createBindGroup<T extends Record<string, BindGroupLayoutEntry>>(
    layout: PocketTgpuBindGroupLayout<T>,
    resources: Record<keyof T, BindGroupResource>,
  ): PocketTgpuBindGroup {
    return { layout, resources: resources as Record<string, BindGroupResource> };
  }

  createBuffer(
    byteSize: number,
    initial?: ArrayBufferView,
    elementFormat?: BufferElementFormat,
  ): PocketTgpuBuffer {
    const n = getNative();
    const id = n.createBuffer(byteSize);
    if (id === 0) throw new Error(`pocket-typegpu: failed to allocate buffer (${byteSize} B)`);
    if (initial) n.writeBuffer(id, 0, initial);
    const inferredFormat: BufferElementFormat =
      elementFormat ??
      (initial instanceof Float32Array
        ? 'f32'
        : initial instanceof Uint32Array
          ? 'u32'
          : initial instanceof Int32Array
            ? 'i32'
            : 'u8');

    const readAb = (byteOffset = 0, byteLength = 0): ArrayBuffer => {
      const ab = n.readComputeBuffer ? n.readComputeBuffer(id, byteOffset, byteLength) : n.readBuffer(id, byteOffset, byteLength);
      if (!ab) throw new Error(`pocket-typegpu: failed to read back buffer ${id}`);
      return ab;
    };

    const modeToInt = (mode: ComputeTextureUploadMode): number => {
      if (mode === 'f32-heatmap') return 1;
      if (mode === 'vec4f-rgba') return 2;
      if (mode === 'u32-rgba') return 3;
      return 0;
    };

    const mode3dToInt = (mode: ComputeTexture3DUploadMode): number => {
      if (mode === 'f32-plasma') return 1;
      if (mode === 'vec4f-rgba') return 2;
      if (mode === 'u32-rgba') return 3;
      if (mode === 'u32-volume') return 4;
      return 0;
    };

    return {
      id,
      byteSize,
      elementFormat: inferredFormat,
      write(data: ArrayBufferView, offset = 0) {
        n.writeBuffer(id, offset, data);
      },
      read(format?: BufferElementFormat, byteOffset = 0, byteLength = 0) {
        const ab = readAb(byteOffset, byteLength);
        const fmt = format ?? inferredFormat;
        if (fmt === 'f32') return new Float32Array(ab);
        if (fmt === 'u32') return new Uint32Array(ab);
        if (fmt === 'i32') return new Int32Array(ab);
        return new Uint8Array(ab);
      },
      readFloat32(byteOffset = 0, byteLength = 0) {
        return new Float32Array(readAb(byteOffset, byteLength));
      },
      readUint32(byteOffset = 0, byteLength = 0) {
        return new Uint32Array(readAb(byteOffset, byteLength));
      },
      readBytes(byteOffset = 0, byteLength = 0) {
        return new Uint8Array(readAb(byteOffset, byteLength));
      },
      uploadToVertexBuffer(vbuf: PocketTgpuVertexBuffer, byteOffset = 0, byteLength = 0) {
        return n.uploadComputeBufferToVertexBuffer(id, vbuf.id, byteOffset, byteLength);
      },
      uploadToTexture(
        tex: PocketTgpuTexture,
        mode: ComputeTextureUploadMode = 'u32-gray',
        width?: number,
        height?: number,
      ) {
        return n.uploadComputeBufferToTexture(
          id,
          tex.id,
          width ?? tex.width,
          height ?? tex.height,
          modeToInt(mode),
        );
      },
      uploadToTexture3D(
        tex: PocketTgpuTexture3D,
        w?: number,
        h?: number,
        d?: number,
        mode: ComputeTexture3DUploadMode = 'f32-volume',
      ) {
        return n.uploadComputeBufferToTexture3D(
          id,
          tex.id,
          w ?? tex.width,
          h ?? tex.height,
          d ?? tex.depth,
          mode3dToInt(mode),
        );
      },
    };
  }

  createVertexBuffer(data: ArrayBufferView): PocketTgpuVertexBuffer {
    const n = getNative();
    const id = n.createVertexBuffer(data);
    if (id === 0) throw new Error(`pocket-typegpu: failed to allocate VRAM vertex buffer (${data.byteLength} B)`);
    return {
      id,
      byteSize: data.byteLength,
      update(next: ArrayBufferView, offset = 0) {
        n.updateVertexBuffer(id, offset, next);
      },
    };
  }

  createIndexBuffer(data: Uint16Array | Uint32Array): PocketTgpuIndexBuffer {
    const n = getNative();
    const is32Bit = data instanceof Uint32Array;
    const id = n.createIndexBuffer(data, is32Bit);
    if (id === 0) throw new Error(`pocket-typegpu: failed to allocate VRAM index buffer (${data.byteLength} B)`);
    return {
      id,
      indexCount: data.length,
      is32Bit,
    };
  }

  createTexture(opts: {
    size: [number, number];
    linear?: boolean;
    repeat?: boolean;
    rgba?: Uint8Array;
  }): PocketTgpuTexture {
    const n = getNative();
    const [w, h] = opts.size;
    const id = n.createTexture(w, h, opts.linear ?? false, opts.repeat ?? false);
    if (id === 0) throw new Error(`pocket-typegpu: failed to allocate texture ${w}x${h}`);
    if (opts.rgba) n.uploadTexture(id, opts.rgba);
    return {
      id,
      width: w,
      height: h,
      uploadRgba(rgba: Uint8Array) {
        n.uploadTexture(id, rgba);
      },
      syncFromU32Buffer(buf: PocketTgpuBuffer) {
        n.syncGridToTexture(id, buf.id, w, h);
      },
    };
  }

  createCubeTexture(
    size: number,
    facesRgba: Uint8Array,
    linear = true,
  ): PocketTgpuCubeTexture {
    const n = getNative();
    const id = n.createCubeTexture(size, facesRgba, linear);
    if (id === 0) throw new Error(`pocket-typegpu: failed to allocate ${size}x${size} RSX CubeMap`);
    return {
      id,
      size,
      width: size,
      height: size,
      isCube: true,
      uploadFaces(nextFaces: Uint8Array) {
        n.uploadCubeTexture(id, nextFaces);
      },
      syncFromU32Buffer() {
        throw new Error('syncFromU32Buffer is not supported on CubeTexture');
      },
    };
  }

  createTexture3D(
    width: number,
    height: number,
    depth: number,
    rgba: Uint8Array,
    opts?: { linear?: boolean; repeat?: boolean },
  ): PocketTgpuTexture3D {
    const n = getNative();
    const linear = opts?.linear ?? false;
    const repeat = opts?.repeat ?? false;
    const id = n.createTexture3D(width, height, depth, rgba, linear, repeat);
    if (id === 0) {
      throw new Error(`pocket-typegpu: failed to allocate ${width}x${height}x${depth} RSX 3D texture`);
    }
    return {
      id,
      width,
      height,
      depth,
      is3D: true,
      uploadRgba(nextRgba: Uint8Array) {
        n.updateTexture3D(id, nextRgba);
      },
      syncFromU32Buffer() {
        throw new Error('syncFromU32Buffer is not supported on 3D Texture');
      },
    };
  }

  /**
   * Fragment Data Texture Packer: packs a 1D/2D/3D readonly structured array into an RGBA8
   * 2D or hardware 3D RSX texture so NV40 FP2.0 fragment shaders can read readonly storage arrays.
   */
  createStorageDataTexture<T>(opts: {
    size: [number] | [number, number] | [number, number, number];
    items: readonly T[];
    packRgba: (item: T, out: Uint8Array, byteOffset: number) => void;
    linear?: boolean;
    repeat?: boolean;
  }): PocketTgpuDataTexture {
    const nextPot = (v: number): number => {
      let p = 2;
      while (p < v) p <<= 1;
      return p;
    };
    const dims = opts.size.length as 1 | 2 | 3;
    const lw = opts.size[0];
    const lh = opts.size[1] ?? 1;
    const ld = opts.size[2] ?? 1;

    if (dims === 3) {
      const tw = nextPot(lw);
      const th = nextPot(lh);
      const td = nextPot(ld);
      const buf = new Uint8Array(tw * th * td * 4);
      let idx = 0;
      for (let z = 0; z < ld; z++) {
        for (let y = 0; y < lh; y++) {
          for (let x = 0; x < lw; x++) {
            const item = opts.items[idx++];
            if (item !== undefined) {
              const off = ((z * th + y) * tw + x) * 4;
              opts.packRgba(item, buf, off);
            }
          }
        }
      }
      const tex3d = this.createTexture3D(tw, th, td, buf, {
        linear: opts.linear ?? false,
        repeat: opts.repeat ?? false,
      });
      return {
        texture: tex3d,
        dims: 3,
        logicalSize: [lw, lh, ld],
        texSize: [tw, th, td],
        update(rgba: Uint8Array) {
          tex3d.uploadRgba(rgba);
        },
      };
    }

    const tw = nextPot(lw);
    const th = dims === 2 ? nextPot(lh) : 1;
    const buf = new Uint8Array(tw * th * 4);
    let idx = 0;
    for (let y = 0; y < lh; y++) {
      for (let x = 0; x < lw; x++) {
        const item = opts.items[idx++];
        if (item !== undefined) {
          const off = (y * tw + x) * 4;
          opts.packRgba(item, buf, off);
        }
      }
    }
    const tex2d = this.createTexture({
      size: [tw, th],
      linear: opts.linear ?? false,
      repeat: opts.repeat ?? false,
      rgba: buf,
    });
    return {
      texture: tex2d,
      dims,
      logicalSize: [lw, lh, 1],
      texSize: [tw, th, 1],
      update(rgba: Uint8Array) {
        tex2d.uploadRgba?.(rgba);
      },
    };
  }

  createRenderTarget(
    width: number,
    height: number,
    opts?: { withDepth?: boolean; linear?: boolean },
  ): PocketTgpuRenderTarget {
    const n = getNative();
    const withDepth = opts?.withDepth ?? true;
    const linear = opts?.linear ?? true;
    const res = n.createRenderTarget(width, height, withDepth, linear);
    if (!res) throw new Error(`pocket-typegpu: failed to allocate ${width}x${height} offscreen RTT`);
    const tex: PocketTgpuTexture = {
      id: res.texId,
      width,
      height,
      syncFromU32Buffer() {
        throw new Error('syncFromU32Buffer is not supported on RenderTarget texture');
      },
    };
    return {
      rtId: res.rtId,
      width,
      height,
      withDepth,
      texture: tex,
    };
  }

  createCubeRenderTarget(
    size: number,
    opts?: { withDepth?: boolean; linear?: boolean },
  ): PocketTgpuCubeRenderTarget {
    const n = getNative();
    const withDepth = opts?.withDepth ?? true;
    const linear = opts?.linear ?? false;
    const res = n.createCubeRenderTarget(size, withDepth, linear);
    if (!res) {
      throw new Error(`pocket-typegpu: failed to allocate ${size}x${size} 6-face Cube RenderTarget`);
    }
    const tex: PocketTgpuCubeTexture = {
      id: res.texId,
      size,
      width: size,
      height: size,
      isCube: true,
      uploadFaces() {
        throw new Error('uploadFaces is not supported on CubeRenderTarget texture');
      },
      syncFromU32Buffer() {
        throw new Error('syncFromU32Buffer is not supported on CubeRenderTarget texture');
      },
    };
    return {
      cubeRtId: res.cubeRtId,
      size,
      withDepth,
      texture: tex,
    };
  }

  createRenderPipeline(
    pipelineId: string,
    defaultState?: PipelineStateOptions,
  ): PocketTgpuRenderPipeline {
    const meta = TGPU_MANIFEST.pipelines.find((p) => p.id === pipelineId);
    if (!meta) throw new Error(`pocket-typegpu: compiled pipeline '${pipelineId}' not found in manifest`);
    if (!defaultState) {
      const cached = this.pipelineCache.get(pipelineId);
      if (cached) return cached;
    }
    let nativeId = this.nativePipeCache.get(pipelineId);
    if (nativeId === undefined) {
      const vpo = this.readResource(meta.vpPakKey);
      const fpo = this.readResource(meta.fpPakKey);
      nativeId = getNative().createPipeline(vpo, fpo);
      if (nativeId === 0) throw new Error(`pocket-typegpu: RSX rejected shader '${pipelineId}'`);
      this.nativePipeCache.set(pipelineId, nativeId);
    }
    const pipe = new PocketTgpuRenderPipeline(meta, nativeId, defaultState);
    if (!defaultState) this.pipelineCache.set(pipelineId, pipe);
    return pipe;
  }

  createGuardedComputePipeline(kernelId: string): PocketTgpuComputePipeline {
    const meta = TGPU_MANIFEST.computes.find((c) => c.id === kernelId);
    if (!meta) throw new Error(`pocket-typegpu: compiled SPU kernel '${kernelId}' not found in manifest`);
    return new PocketTgpuComputePipeline(meta);
  }

  createSpuKernel(id: string, kernelIndex: number): PocketTgpuComputePipeline {
    return new PocketTgpuComputePipeline({
      id,
      exampleId: id,
      kernelIndex,
      workgroupSize: [64, 1, 1],
      storages: [],
      uniforms: [],
      uniformFloats: 8,
    } as unknown as (typeof TGPU_MANIFEST.computes)[number]);
  }

  setRenderScale(scale: RenderScaleName): void {
    getNative().setRenderScale(SCALE_TO_MODE[scale]);
  }

  beginFrame(clearRgba: [number, number, number, number] = [0.03, 0.04, 0.08, 1.0]): void {
    getNative().beginFrame(clearRgba[0], clearRgba[1], clearRgba[2], clearRgba[3]);
  }

  setState(state?: PipelineStateOptions): void {
    getNative().setState(state);
  }

  bindTexture(unit: number, tex: PocketTgpuTexture, linear?: boolean): void {
    getNative().bindTexture(unit, tex.id, linear);
  }

  clear(opts?: {
    color?: [number, number, number, number];
    clearColor?: boolean;
    clearDepth?: boolean;
    clearStencil?: boolean;
    stencilValue?: number;
  }): void {
    const argb = opts?.color ? packArgbHex(opts.color) : 0xff000000;
    getNative().clear(
      argb,
      opts?.clearColor ?? (opts?.color !== undefined),
      opts?.clearDepth ?? false,
      opts?.clearStencil ?? false,
      opts?.stencilValue ?? 0,
    );
  }

  beginRenderTarget(
    rt: PocketTgpuRenderTarget,
    opts?: {
      clearColor?: [number, number, number, number];
      clearDepth?: boolean;
      clearStencil?: boolean;
      stencilValue?: number;
    },
  ): void {
    const hasColor = opts?.clearColor !== undefined;
    const argb = hasColor ? packArgbHex(opts!.clearColor!) : 0xffffffff;
    getNative().beginRenderTarget(
      rt.rtId,
      argb,
      hasColor,
      opts?.clearDepth ?? rt.withDepth,
      opts?.clearStencil ?? false,
      opts?.stencilValue ?? 0,
    );
  }

  endRenderTarget(): void {
    getNative().endRenderTarget();
  }

  beginCubeRenderTargetFace(
    cubeRt: PocketTgpuCubeRenderTarget,
    face: number,
    opts?: {
      clearColor?: [number, number, number, number];
      clearDepth?: boolean;
    },
  ): void {
    const hasColor = opts?.clearColor !== undefined;
    const argb = hasColor ? packArgbHex(opts!.clearColor!) : 0xffffffff;
    getNative().beginCubeRenderTargetFace(
      cubeRt.cubeRtId,
      face,
      argb,
      hasColor,
      opts?.clearDepth ?? cubeRt.withDepth,
    );
  }

  endCubeRenderTargetFace(cubeRt: PocketTgpuCubeRenderTarget, face: number): void {
    getNative().endCubeRenderTargetFace(cubeRt.cubeRtId, face);
  }

  endFrame(): void {
    getNative().endFrame();
  }

  nowMs(): number {
    return getNative().nowMs();
  }

  getStats(): TgpuNativeStats {
    return getNative().getStats();
  }
}

export const tgpu = {
  init(readResource: ResourceReader): PocketTgpuRoot {
    return new PocketTgpuRoot(readResource);
  },
};

export type { UniformValue, Vec2f, Vec3f, Vec4f };
