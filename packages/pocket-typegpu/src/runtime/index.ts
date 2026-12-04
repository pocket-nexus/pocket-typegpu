/**
 * pocket-typegpu Runtime Shim (TypeGPU-compatible API running on PS3 QuickJS + RSX NV40 + Cell 6xSPU).
 */

import { TGPU_MANIFEST } from '../../../../generated/manifest.ts';
import type { UniformValue, Vec2f, Vec3f, Vec4f } from './data.ts';
export { d } from './data.ts';

export type RenderScaleName = '1080p' | '720p' | '540p' | '360p';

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
  createTexture(w: number, h: number, linear: boolean, repeat: boolean): number;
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

export type ResourceReader = (key: string) => Uint8Array;

export interface PocketTgpuUniform<T extends Record<string, unknown>> {
  readonly values: T;
  write(data: T): void;
  patch(partial: Partial<T>): void;
}

export interface PocketTgpuBuffer {
  readonly id: number;
  readonly byteSize: number;
  write(data: ArrayBufferView, offset?: number): void;
}

export interface PocketTgpuTexture {
  readonly id: number;
  readonly width: number;
  readonly height: number;
  syncFromU32Buffer(buf: PocketTgpuBuffer): void;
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
}

export type UniformFieldMeta = {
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
  // Support both tightly packed column-major (e.g. 9 floats for mat3x3f, 16 for mat4x4f)
  // and std140 padded column-major (12 floats for mat3x3f).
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

export function packUniforms(
  out: Float32Array,
  fields: readonly UniformFieldMeta[],
  src: Record<string, unknown> | undefined,
) {
  if (!src) return;
  for (let i = 0; i < fields.length; i++) {
    const f = fields[i]!;
    const raw = f.field ? src[f.field] : src.value;
    if (raw === undefined) continue;
    const base = f.slot * 4 + f.comp;

    // Matrix uniform packing (mat2x2f -> 2 float4 slots, mat3x3f -> 3 float4 slots, mat4x4f -> 4 float4 slots)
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
  private readonly vpBuf = new Float32Array(64);
  private readonly fpBuf = new Float32Array(64);

  private boundVpUniform?: Record<string, unknown>;
  private boundFpUniform?: Record<string, unknown>;
  private boundVertBuf = 0;
  private boundInstBuf = 0;
  private boundTex0 = 0;

  constructor(
    meta: (typeof TGPU_MANIFEST.pipelines)[number],
    nativeId: number,
  ) {
    this.nativeId = nativeId;
    this.vpSlots = meta.vpUniformSlots;
    this.fpSlots = meta.fpUniformSlots;
    this.vpMeta = meta.vpUniforms;
    this.fpMeta = meta.fpUniforms;
    this.info = {
      id: meta.id,
      vpInstr: meta.vpInstr,
      fpInstr: meta.fpInstr,
      vpRegs: meta.vpRegs,
      fpRegs: meta.fpRegs,
      vpBytes: meta.vpBytes,
      fpBytes: meta.fpBytes,
      fpHasLoops: meta.fpHasLoops,
    };
  }

  withUniforms(opts: {
    vp?: PocketTgpuUniform<Record<string, unknown>>;
    fp?: PocketTgpuUniform<Record<string, unknown>>;
  }): this {
    this.boundVpUniform = opts.vp?.values;
    this.boundFpUniform = opts.fp?.values;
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

  withTexture(tex: PocketTgpuTexture): this {
    this.boundTex0 = tex.id;
    return this;
  }

  draw(vertexCount: number, instanceCount = 1): void {
    const n = getNative();
    if (this.vpSlots > 0) packUniforms(this.vpBuf, this.vpMeta, this.boundVpUniform);
    if (this.fpSlots > 0) packUniforms(this.fpBuf, this.fpMeta, this.boundFpUniform);
    n.draw(
      this.nativeId,
      vertexCount,
      instanceCount,
      this.boundVertBuf,
      this.boundInstBuf,
      this.boundTex0,
      this.vpBuf,
      this.vpSlots,
      this.fpBuf,
      this.fpSlots,
    );
  }
}

export class PocketTgpuComputePipeline {
  readonly id: string;
  private readonly kernelIndex: number;

  constructor(meta: (typeof TGPU_MANIFEST.computes)[number]) {
    this.id = meta.id;
    this.kernelIndex = meta.kernelIndex;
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

  createBuffer(byteSize: number, initial?: ArrayBufferView): PocketTgpuBuffer {
    const n = getNative();
    const id = n.createBuffer(byteSize);
    if (id === 0) throw new Error(`pocket-typegpu: failed to allocate buffer (${byteSize} B)`);
    if (initial) n.writeBuffer(id, 0, initial);
    return {
      id,
      byteSize,
      write(data: ArrayBufferView, offset = 0) {
        n.writeBuffer(id, offset, data);
      },
    };
  }

  createTexture(opts: {
    size: [number, number];
    linear?: boolean;
    repeat?: boolean;
  }): PocketTgpuTexture {
    const n = getNative();
    const [w, h] = opts.size;
    const id = n.createTexture(w, h, opts.linear ?? false, opts.repeat ?? false);
    if (id === 0) throw new Error(`pocket-typegpu: failed to allocate texture ${w}x${h}`);
    return {
      id,
      width: w,
      height: h,
      syncFromU32Buffer(buf: PocketTgpuBuffer) {
        n.syncGridToTexture(id, buf.id, w, h);
      },
    };
  }

  createRenderPipeline(pipelineId: string): PocketTgpuRenderPipeline {
    const cached = this.pipelineCache.get(pipelineId);
    if (cached) return cached;
    const meta = TGPU_MANIFEST.pipelines.find((p) => p.id === pipelineId);
    if (!meta) throw new Error(`pocket-typegpu: compiled pipeline '${pipelineId}' not found in manifest`);
    const vpo = this.readResource(meta.vpPakKey);
    const fpo = this.readResource(meta.fpPakKey);
    const nativeId = getNative().createPipeline(vpo, fpo);
    if (nativeId === 0) throw new Error(`pocket-typegpu: RSX rejected shader '${pipelineId}'`);
    const pipe = new PocketTgpuRenderPipeline(meta, nativeId);
    this.pipelineCache.set(pipelineId, pipe);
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

export type { UniformValue };
