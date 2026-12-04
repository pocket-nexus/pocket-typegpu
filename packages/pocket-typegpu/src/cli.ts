#!/usr/bin/env bun
/**
 * pocket-typegpu CLI
 *   bun packages/pocket-typegpu/src/cli.ts compile  -> transpile 'use gpu' TS -> WGSL -> RSX .vpo/.fpo + Cell 6xSPU C99
 *   bun packages/pocket-typegpu/src/cli.ts audit    -> multi-target compatibility report (PS3 / Vita / 3DS / PSP)
 */

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import {
  assembleNv40FpToFpo,
  auditShaderForTarget,
  compileWgslToNv40,
  compileWgslToSpu,
  parseWgsl,
  TARGET_CAPABILITIES,
  transpileTgslToWgsl,
  type Nv40CompileResult,
  type PocketTargetId,
  type SpuCompileResult,
} from './compiler/index.ts';
import { EXAMPLE_CATALOG } from '../../../examples/catalog.ts';

const ROOT = resolve(import.meta.dir, '../../..');
const GEN_DIR = join(ROOT, 'generated');
const WGSL_DIR = join(GEN_DIR, 'wgsl');
const SHADER_DIR = join(GEN_DIR, 'shaders');
const SPU_DIR = join(GEN_DIR, 'spu');
const PS3_IMAGE = process.env.POCKET_PS3_IMAGE ?? 'hldtux/ps3dev:latest';

interface CompiledPipelineMeta {
  id: string;
  exampleId: string;
  vpBytes: number;
  fpBytes: number;
  vpInstr: number;
  fpInstr: number;
  vpRegs: number;
  fpRegs: number;
  vpUniformSlots: number;
  fpUniformSlots: number;
  vpHasLoops: boolean;
  fpHasLoops: boolean;
  vpUniforms: Nv40CompileResult['uniforms'];
  fpUniforms: Nv40CompileResult['uniforms'];
  textures: Nv40CompileResult['textures'];
  attributes: Nv40CompileResult['attributes'];
  vpPakKey: string;
  fpPakKey: string;
  fpAssembler: 'native-nv40' | 'cgcomp';
}

interface CompiledComputeMeta {
  id: string;
  exampleId: string;
  kernelIndex: number;
  workgroupSize: [number, number, number];
  storages: SpuCompileResult['storages'];
  uniforms: SpuCompileResult['uniforms'];
  uniformFloats: number;
  usesWorkgroupMemory: boolean;
  hasWorkgroupBarrier: boolean;
  usesAtomics: boolean;
  dispatcherFn: string;
}

const NATIVE_FP_THRESHOLD = 900;

async function runCompile(forceNativeFp = false) {
  mkdirSync(WGSL_DIR, { recursive: true });
  mkdirSync(SHADER_DIR, { recursive: true });
  mkdirSync(SPU_DIR, { recursive: true });

  const pipelines: CompiledPipelineMeta[] = [];
  const computes: CompiledComputeMeta[] = [];
  const cgCommands: string[] = [];
  const spuKernelChunks: string[] = [];
  const spuKernelNames: string[] = [];
  let nativeFpCount = 0;

  console.log("[pocket-typegpu] Transpiling 'use gpu' TypeScript -> WGSL -> RSX NV40 + Cell 6xSPU...\n");

  for (const ex of EXAMPLE_CATALOG) {
    for (const rp of ex.renderPipelines) {
      const absShader = join(ROOT, rp.shaderFile);
      const tsSrc = readFileSync(absShader, 'utf8');
      const stages = transpileTgslToWgsl(tsSrc, {
        slots: rp.slots,
        baseDir: dirname(absShader),
        vertexEntry: rp.vertexEntry,
        fragmentEntry: rp.fragmentEntry,
      });
      if (!stages.vertexWgsl || !stages.fragmentWgsl) {
        throw new Error(`Shader ${rp.shaderFile} (${rp.id}) missing @vertex or @fragment stage`);
      }

      writeFileSync(join(WGSL_DIR, `${rp.id}.vert.wgsl`), stages.vertexWgsl);
      writeFileSync(join(WGSL_DIR, `${rp.id}.frag.wgsl`), stages.fragmentWgsl);

      const vpRes = compileWgslToNv40(parseWgsl(stages.vertexWgsl), 'vertex', {
        maxLoopSteps: rp.maxLoopSteps,
      });
      const fpRes = compileWgslToNv40(parseWgsl(stages.fragmentWgsl), 'fragment', {
        maxLoopSteps: rp.maxLoopSteps,
      });

      writeFileSync(join(SHADER_DIR, `${rp.id}.vp`), vpRes.asm);
      writeFileSync(join(SHADER_DIR, `${rp.id}.fp`), fpRes.asm);

      cgCommands.push(
        `echo "  cgcomp -v ${rp.id}.vp" && cgcomp -a -v /work/generated/shaders/${rp.id}.vp /work/generated/shaders/${rp.id}.vpo`,
      );

      const useNativeFp = forceNativeFp || fpRes.instructionCount > NATIVE_FP_THRESHOLD;
      let fpAssembler: 'native-nv40' | 'cgcomp' = 'cgcomp';
      if (useNativeFp) {
        const assembled = assembleNv40FpToFpo(fpRes.asm);
        writeFileSync(join(SHADER_DIR, `${rp.id}.fpo`), assembled.fpo);
        fpAssembler = 'native-nv40';
        nativeFpCount++;
      } else {
        cgCommands.push(
          `echo "  cgcomp -f ${rp.id}.fp" && cgcomp -a -f /work/generated/shaders/${rp.id}.fp /work/generated/shaders/${rp.id}.fpo`,
        );
      }

      console.log(
        `  [TGSL->NV40] ${rp.id.padEnd(18)} VP: ${String(vpRes.instructionCount).padStart(3)}i/${String(vpRes.maxRegisterUsed).padStart(2)}r | ` +
        `FP: ${String(fpRes.instructionCount).padStart(4)}i/${String(fpRes.maxRegisterUsed).padStart(2)}r (${fpRes.uniformSlotsUsed}u, ${fpRes.constSlotsUsed}k${fpRes.hasLoops ? ', HW LOOP' : ''}${useNativeFp ? ', NATIVE-NV40' : ''})`,
      );

      pipelines.push({
        id: rp.id,
        exampleId: ex.id,
        vpBytes: 0,
        fpBytes: 0,
        vpInstr: vpRes.instructionCount,
        fpInstr: fpRes.instructionCount,
        vpRegs: vpRes.maxRegisterUsed,
        fpRegs: fpRes.maxRegisterUsed,
        vpUniformSlots: vpRes.uniformSlotsUsed,
        fpUniformSlots: fpRes.uniformSlotsUsed,
        vpHasLoops: vpRes.hasLoops,
        fpHasLoops: fpRes.hasLoops,
        vpUniforms: vpRes.uniforms,
        fpUniforms: fpRes.uniforms,
        textures: fpRes.textures,
        attributes: vpRes.attributes,
        vpPakKey: `shaders/${rp.id}.vpo`,
        fpPakKey: `shaders/${rp.id}.fpo`,
        fpAssembler,
      });
    }

    for (const ck of ex.computeKernels) {
      const absShader = join(ROOT, ck.shaderFile);
      const tsSrc = readFileSync(absShader, 'utf8');
      const stages = transpileTgslToWgsl(tsSrc, {
        baseDir: dirname(absShader),
        computeEntry: ck.computeEntry,
      });
      if (!stages.computeWgsl) {
        throw new Error(`Compute shader ${ck.shaderFile} (${ck.id}) missing @compute stage`);
      }
      writeFileSync(join(WGSL_DIR, `${ck.id}.comp.wgsl`), stages.computeWgsl);

      const spuRes = compileWgslToSpu(parseWgsl(stages.computeWgsl), ck.id);
      const kernelIndex = spuKernelNames.length;
      spuKernelNames.push(ck.id);
      spuKernelChunks.push(spuRes.cSource);

      writeFileSync(join(SPU_DIR, `${ck.id}.c.inc`), spuRes.cSource);
      const flags = [
        spuRes.usesWorkgroupMemory ? 'WG-MEM' : '',
        spuRes.hasWorkgroupBarrier ? 'BARRIER' : '',
        spuRes.usesAtomics ? 'ATOMIC' : '',
      ].filter(Boolean).join(',');
      console.log(
        `  [TGSL->6SPU] ${ck.id.padEnd(20)} id=${kernelIndex} wg=(${spuRes.workgroupSize.join(',')}) bufs=${spuRes.storages.length} u=${spuRes.uniformFloats}${flags ? ` [${flags}]` : ''}`,
      );

      computes.push({
        id: ck.id,
        exampleId: ex.id,
        kernelIndex,
        workgroupSize: spuRes.workgroupSize,
        storages: spuRes.storages,
        uniforms: spuRes.uniforms,
        uniformFloats: spuRes.uniformFloats,
        usesWorkgroupMemory: spuRes.usesWorkgroupMemory,
        hasWorkgroupBarrier: spuRes.hasWorkgroupBarrier,
        usesAtomics: spuRes.usesAtomics,
        dispatcherFn: spuRes.dispatcherFn,
      });
    }
  }

  const enumLines = [
    'typedef enum {',
    ...computes.map((c) => `  TGPU_SPU_KERNEL_${c.id.toUpperCase()} = ${c.kernelIndex}u,`),
    `  TGPU_SPU_KERNEL_COUNT = ${computes.length}u`,
    '} TgpuSpuKernelId;',
    '',
  ];
  const dispatchLines = [
    'static void tgpu_spu_dispatch_generated(const TgpuSpuJob *job) {',
    '  switch (job->kernel_id) {',
    ...computes.map(
      (c) => `    case TGPU_SPU_KERNEL_${c.id.toUpperCase()}: ${c.dispatcherFn}(job); break;`,
    ),
    '    default: break;',
    '  }',
    '}',
    '',
  ];

  writeFileSync(
    join(SPU_DIR, 'tgpu_generated_kernels.h'),
    [
      '/* Auto-generated by pocket-typegpu CLI from TGSL shader sources. */',
      '#pragma once',
      '',
      ...enumLines,
      ...spuKernelChunks,
      ...dispatchLines,
    ].join('\n'),
  );

  console.log(
    `\n[pocket-typegpu] Assembling ${cgCommands.length} NV40 microcode binaries via ${PS3_IMAGE} (cgcomp -a)` +
    (nativeFpCount > 0 ? ` + ${nativeFpCount} native TypeScript NV40 FP2.0 (.fpo) binaries...` : '...'),
  );
  const script = ['set -euo pipefail', ...cgCommands].join('\n');
  const proc = Bun.spawn(
    ['docker', 'run', '--rm', '-v', `${ROOT}:/work`, PS3_IMAGE, 'sh', '-c', script],
    { stdout: 'inherit', stderr: 'inherit' },
  );
  const code = await proc.exited;
  if (code !== 0) {
    throw new Error(`cgcomp assembly failed with exit code ${code}`);
  }

  for (const p of pipelines) {
    p.vpBytes = readFileSync(join(SHADER_DIR, `${p.id}.vpo`)).length;
    p.fpBytes = readFileSync(join(SHADER_DIR, `${p.id}.fpo`)).length;
  }

  const manifest = {
    generatedAt: new Date().toISOString(),
    target: 'ps3-rsx-spu',
    pipelines,
    computes,
  };
  writeFileSync(join(GEN_DIR, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
  writeFileSync(
    join(GEN_DIR, 'manifest.ts'),
    `/* Auto-generated by pocket-typegpu CLI. */\nexport const TGPU_MANIFEST = ${JSON.stringify(manifest, null, 2)} as const;\n`,
  );

  // Sync app/pak.json automatically with all compiled RSX shader microcode
  const pakEntries = pipelines.flatMap((p) => [
    { key: p.vpPakKey, file: `../generated/shaders/${p.id}.vpo` },
    { key: p.fpPakKey, file: `../generated/shaders/${p.id}.fpo` },
  ]);
  writeFileSync(join(ROOT, 'app/pak.json'), JSON.stringify(pakEntries, null, 2) + '\n');

  console.log('\n[pocket-typegpu] Build Summary:');
  for (const p of pipelines) {
    const asmTag = p.fpAssembler === 'native-nv40' ? ' [NAT4K]' : '';
    console.log(
      `  ✓ ${p.id.padEnd(18)} .vpo=${String(p.vpBytes).padStart(4)} B (${String(p.vpInstr).padStart(2)}i)  .fpo=${String(p.fpBytes).padStart(5)} B (${String(p.fpInstr).padStart(4)}i, ${String(p.fpRegs).padStart(2)}r)${asmTag}`,
    );
  }
  console.log(`  ✓ ${computes.length} Cell 6xSPU compute kernels emitted -> generated/spu/tgpu_generated_kernels.h`);
  console.log(`  ✓ app/pak.json synced with ${pakEntries.length} RSX shader binaries`);
}

function runAudit() {
  const targets: PocketTargetId[] = ['ps3-rsx-spu', 'vita-gxm', '3ds-pica200', 'psp-gu-vfpu'];
  console.log('=== pocket-typegpu Multi-Target Compatibility Audit ===\n');
  for (const t of targets) {
    const cap = TARGET_CAPABILITIES[t];
    console.log(`Target: ${cap.displayName} (${cap.id})`);
    console.log(`  Notes: ${cap.notes}`);
  }
  console.log('');
  for (const ex of EXAMPLE_CATALOG) {
    console.log(`Example: ${ex.officialPath} (${ex.title})`);
    for (const t of targets) {
      const res = auditShaderForTarget(t, ex.features);
      console.log(`  [${res.compatible ? 'OK  ' : 'FALL'}] ${t.padEnd(12)} -> ${res.strategy}`);
    }
  }
}

const cmd = process.argv[2] ?? 'compile';
const forceNativeFp = process.argv.includes('--native-fp');
if (cmd === 'compile') {
  await runCompile(forceNativeFp);
} else if (cmd === 'audit') {
  runAudit();
} else {
  console.error(`Unknown command '${cmd}'. Use 'compile' or 'audit'.`);
  process.exit(1);
}
