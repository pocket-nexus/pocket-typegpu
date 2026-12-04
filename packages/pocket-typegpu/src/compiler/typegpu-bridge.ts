/**
 * Official TypeGPU -> pocket-typegpu Unified Compilation Bridge.
 *
 * Supports two seamless entry paths into pocket-typegpu's NV40 (PS3 RSX) and Cell 6xSPU backends:
 * 1. `compileResolvedWgsl(wgsl)` — accepts pre-resolved WGSL produced directly by official
 *    TypeGPU `tgpu.resolve(...)` (single or multi-stage WGSL modules).
 * 2. `compileTgslModule(pathOrSource)` — resolves `.tgpu.ts` modules with multi-file relative
 *    helper imports, `@typegpu/color` & `@typegpu/sdf` stdlibs, `tgpu.unroll`, `tgpu.accessor`,
 *    `tgpu.slot`, and closure constants.
 */

import { existsSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { parseWgsl } from './wgsl-parser.ts';
import { compileWgslToNv40, type Nv40CompileOptions, type Nv40CompileResult } from './nv40-codegen.ts';
import { compileWgslToSpu, type SpuCompileResult } from './spu-codegen.ts';
import {
  transpileTgslToWgsl,
  type TgslTranspileOptions,
  type TranspiledShaderStages,
} from './tgsl-transpiler.ts';

export interface BridgeCompileOptions {
  maxLoopSteps?: number;
  peephole?: boolean;
  vertexEntry?: string;
  fragmentEntry?: string;
  computeKernelName?: string;
}

export interface BridgeModuleOptions extends TgslTranspileOptions, BridgeCompileOptions {
  /** Treat first argument strictly as raw TS source rather than checking filesystem path. */
  isSource?: boolean;
}

export interface BridgeCompileResult {
  stages: TranspiledShaderStages;
  vertex?: Nv40CompileResult;
  fragment?: Nv40CompileResult;
  compute?: SpuCompileResult;
}

/**
 * Normalize minor WGSL syntax variations emitted by official `tgpu.resolve()` so they
 * parse cleanly through pocket-typegpu's WGSL parser.
 */
export function normalizeResolvedWgsl(wgsl: string): string {
  // Strip block-level or top-level @diagnostic(...) directives if present
  return wgsl.replace(/@diagnostic\s*\([^)]*\)\s*;?/g, '');
}

/**
 * Compile pre-resolved WGSL (e.g. from official `tgpu.resolve(...)`) through pocket-typegpu's
 * unified NV40 + Cell 6xSPU pipeline. Automatically detects and compiles all present stages.
 */
export function compileResolvedWgsl(
  wgsl: string,
  options?: BridgeCompileOptions,
): BridgeCompileResult {
  const normalized = normalizeResolvedWgsl(wgsl);
  const mod = parseWgsl(normalized);

  const hasVertex = mod.decls.some(
    (d) => d.kind === 'fn' && d.attrs.some((a) => a.name === 'vertex'),
  );
  const hasFragment = mod.decls.some(
    (d) => d.kind === 'fn' && d.attrs.some((a) => a.name === 'fragment'),
  );
  const hasCompute = mod.decls.some(
    (d) => d.kind === 'fn' && d.attrs.some((a) => a.name === 'compute'),
  );

  const nvOpts: Nv40CompileOptions = {
    maxLoopSteps: options?.maxLoopSteps,
    peephole: options?.peephole,
  };

  const vertex = hasVertex
    ? compileWgslToNv40(mod, 'vertex', { ...nvOpts, entryPoint: options?.vertexEntry })
    : undefined;
  const fragment = hasFragment
    ? compileWgslToNv40(mod, 'fragment', { ...nvOpts, entryPoint: options?.fragmentEntry })
    : undefined;
  const compute = hasCompute
    ? compileWgslToSpu(mod, options?.computeKernelName ?? 'resolved_kernel')
    : undefined;

  return {
    stages: {
      vertexWgsl: hasVertex ? normalized : undefined,
      fragmentWgsl: hasFragment ? normalized : undefined,
      computeWgsl: hasCompute ? normalized : undefined,
      fullWgsl: normalized,
    },
    vertex,
    fragment,
    compute,
  };
}

/**
 * Resolve & compile a `'use gpu'` TypeScript shader module (file path or inline source)
 * with full support for relative cross-file helper imports, `@typegpu/color`, `@typegpu/sdf`,
 * `tgpu.unroll`, `tgpu.accessor`, `tgpu.slot`, and closure constants.
 */
export function compileTgslModule(
  filePathOrSource: string,
  options?: BridgeModuleOptions,
): BridgeCompileResult {
  let source = filePathOrSource;
  let baseDir = options?.baseDir;

  if (!options?.isSource && !filePathOrSource.includes('\n') && existsSync(filePathOrSource)) {
    const abs = resolve(filePathOrSource);
    source = readFileSync(abs, 'utf8');
    baseDir = baseDir ?? dirname(abs);
  }

  const stages = transpileTgslToWgsl(source, {
    slots: options?.slots,
    accessors: options?.accessors,
    constants: options?.constants,
    baseDir,
    resolveImport: options?.resolveImport,
  });

  const nvOpts: Nv40CompileOptions = {
    maxLoopSteps: options?.maxLoopSteps,
    peephole: options?.peephole,
  };

  const vertex = stages.vertexWgsl
    ? compileWgslToNv40(parseWgsl(stages.vertexWgsl), 'vertex', {
        ...nvOpts,
        entryPoint: options?.vertexEntry,
      })
    : undefined;

  const fragment = stages.fragmentWgsl
    ? compileWgslToNv40(parseWgsl(stages.fragmentWgsl), 'fragment', {
        ...nvOpts,
        entryPoint: options?.fragmentEntry,
      })
    : undefined;

  const compute = stages.computeWgsl
    ? compileWgslToSpu(parseWgsl(stages.computeWgsl), options?.computeKernelName ?? 'tgsl_kernel')
    : undefined;

  return { stages, vertex, fragment, compute };
}
