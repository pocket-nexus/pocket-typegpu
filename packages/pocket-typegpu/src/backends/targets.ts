/**
 * Multi-target backend abstraction for pocket-typegpu.
 * Phase 1 ships the full PS3 (RSX NV40 + Cell 6xSPU) codegen & native runtime.
 * Vita (GXM), 3DS (PICA200), and PSP (GU+VFPU) share the same IR & capability audit contract.
 */

export type PocketTargetId = 'ps3-rsx-spu' | 'vita-gxm' | '3ds-pica200' | 'psp-gu-vfpu';

export type SupportTier =
  | 'native-hardware'
  | 'heterogeneous-compute'
  | 'synthesized-fixed-function'
  | 'vfpu-soft-tile'
  | 'unsupported';

export interface TargetCapabilities {
  readonly id: PocketTargetId;
  readonly displayName: string;
  readonly vertexSupport: SupportTier;
  readonly fragmentSupport: SupportTier;
  readonly computeSupport: SupportTier;
  readonly maxFragmentInstructions: number;
  readonly maxFragmentRegisters: number;
  readonly maxUniformVec4s: number;
  readonly supportsHardwareLoops: boolean;
  readonly supportsDynamicBranching: boolean;
  readonly supportsTextureSampling: boolean;
  readonly maxTextureUnits: number;
  readonly computeCores: number;
  readonly notes: string;
}

export const TARGET_CAPABILITIES: Record<PocketTargetId, TargetCapabilities> = {
  'ps3-rsx-spu': {
    id: 'ps3-rsx-spu',
    displayName: 'PlayStation 3 (RSX NV40 + Cell 6×SPU)',
    vertexSupport: 'native-hardware',
    fragmentSupport: 'native-hardware',
    computeSupport: 'heterogeneous-compute',
    maxFragmentInstructions: 4096,
    maxFragmentRegisters: 32,
    maxUniformVec4s: 32,
    supportsHardwareLoops: true,
    supportsDynamicBranching: true,
    supportsTextureSampling: true,
    maxTextureUnits: 16,
    computeCores: 6,
    notes: 'NV40 !!VP2.0 / !!FP2.0 compiled via cgcomp -a; @compute compiled to 6-SPU C99 ELF via spu-gcc -O3.',
  },
  'vita-gxm': {
    id: 'vita-gxm',
    displayName: 'PlayStation Vita (SGX543MP4+ GXM + 3×Cortex-A9 NEON)',
    vertexSupport: 'native-hardware',
    fragmentSupport: 'native-hardware',
    computeSupport: 'heterogeneous-compute',
    maxFragmentInstructions: 4096,
    maxFragmentRegisters: 64,
    maxUniformVec4s: 128,
    supportsHardwareLoops: true,
    supportsDynamicBranching: true,
    supportsTextureSampling: true,
    maxTextureUnits: 16,
    computeCores: 3,
    notes: 'Planned Phase 2: WGSL IR -> Cg -> psp2cgc (.gxp) + ARMv7 NEON thread pool compute.',
  },
  '3ds-pica200': {
    id: '3ds-pica200',
    displayName: 'Nintendo 3DS (PICA200 + Dual ARM11)',
    vertexSupport: 'native-hardware',
    fragmentSupport: 'synthesized-fixed-function',
    computeSupport: 'heterogeneous-compute',
    maxFragmentInstructions: 6, // 6 TEV stages
    maxFragmentRegisters: 4,
    maxUniformVec4s: 96,
    supportsHardwareLoops: true, // vertex only
    supportsDynamicBranching: false, // fragment TEV has no branching
    supportsTextureSampling: true,
    maxTextureUnits: 3,
    computeCores: 2,
    notes: 'Planned Phase 3: Vertex -> picasso .pica; Fragment -> 6-stage TEV combiner + LUT synthesis; Compute -> ARM11 C99.',
  },
  'psp-gu-vfpu': {
    id: 'psp-gu-vfpu',
    displayName: 'PlayStation Portable (GE Fixed-Function + VFPU + Media Engine)',
    vertexSupport: 'vfpu-soft-tile',
    fragmentSupport: 'vfpu-soft-tile',
    computeSupport: 'heterogeneous-compute',
    maxFragmentInstructions: 2, // GE TFX + Blend + CLUT
    maxFragmentRegisters: 8,
    maxUniformVec4s: 32,
    supportsHardwareLoops: false,
    supportsDynamicBranching: false,
    supportsTextureSampling: true,
    maxTextureUnits: 1,
    computeCores: 2, // Allegrex VFPU + Media Engine
    notes: 'Research target: VFPU streaming vertex transform, ME/VFPU compute, dynamic CLUT tricks, and 120×68/160×90 VFPU soft-tile + GE bilinear upscale.',
  },
};

export interface ShaderFeatureUsage {
  hasVertex: boolean;
  hasFragment: boolean;
  hasCompute: boolean;
  hasLoopsInFragment: boolean;
  hasBranchingInFragment: boolean;
  hasTranscendentalsInFragment: boolean;
  estimatedFragmentOps: number;
  usesStorageBuffers: boolean;
  usesTextures: boolean;
}

export interface TargetAuditResult {
  target: PocketTargetId;
  compatible: boolean;
  strategy: string;
  warnings: string[];
}

export function auditShaderForTarget(
  target: PocketTargetId,
  usage: ShaderFeatureUsage,
): TargetAuditResult {
  const cap = TARGET_CAPABILITIES[target];
  const warnings: string[] = [];

  if (target === 'ps3-rsx-spu') {
    const parts: string[] = [];
    if (usage.hasVertex || usage.hasFragment) parts.push('RSX NV40 VP2.0/FP2.0');
    if (usage.hasCompute) parts.push('Cell 6×SPU SIMD ELF');
    if (usage.hasLoopsInFragment) {
      warnings.push('Fragment loops compiled to NV40 hardware LOOP/BRK (recommended 540p/720p render scale for heavy raymarchers).');
    }
    return { target, compatible: true, strategy: parts.join(' + '), warnings };
  }

  if (target === 'vita-gxm') {
    const parts: string[] = [];
    if (usage.hasVertex || usage.hasFragment) parts.push('SGX543 GXM .gxp');
    if (usage.hasCompute) parts.push('ARMv7 NEON 3-core');
    return { target, compatible: true, strategy: parts.join(' + '), warnings };
  }

  if (target === '3ds-pica200') {
    if (usage.hasLoopsInFragment || usage.estimatedFragmentOps > 24) {
      warnings.push('Exceeds 6 TEV stages; requires LUT baking or reduced-res ARM11 software tile fallback.');
      return {
        target,
        compatible: false,
        strategy: 'PICA200 vertex + ARM11 soft-tile fallback required',
        warnings,
      };
    }
    return {
      target,
      compatible: true,
      strategy: usage.hasCompute ? 'PICA200 .pica + TEV + ARM11 compute' : 'PICA200 .pica + 6-stage TEV',
      warnings,
    };
  }

  // psp-gu-vfpu
  if (usage.hasLoopsInFragment) {
    warnings.push('Heavy procedural fragment: routes to 120×68 checkerboard VFPU soft-shader + GE bilinear upscale.');
    return {
      target,
      compatible: true,
      strategy: 'VFPU Soft-Tile (120×68→480×272 GE upscale)',
      warnings,
    };
  }
  if (usage.hasCompute) {
    return {
      target,
      compatible: true,
      strategy: 'VFPU/ME Compute + VFPU Streaming Vertex -> GE GU_TRANSFORM_2D',
      warnings,
    };
  }
  return {
    target,
    compatible: true,
    strategy: 'VFPU Vertex Transform + GE TFX/CLUT',
    warnings,
  };
}
