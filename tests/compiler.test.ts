import { describe, expect, test } from 'bun:test';
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import {
  auditShaderForTarget,
  compileWgslToNv40,
  compileWgslToSpu,
  parseWgsl,
  transpileTgslToWgsl,
} from '../packages/pocket-typegpu/src/compiler/index.ts';
import { EXAMPLE_CATALOG } from '../examples/catalog.ts';

const ROOT = resolve(import.meta.dir, '..');

describe('pocket-typegpu TGSL (use gpu) -> WGSL -> PS3 NV40 & Cell 6xSPU compiler', () => {
  test('transpiles and compiles all 11 official TypeGPU examples cleanly', () => {
    expect(EXAMPLE_CATALOG.length).toBe(11);

    for (const ex of EXAMPLE_CATALOG) {
      for (const rp of ex.renderPipelines) {
        const tsSrc = readFileSync(join(ROOT, rp.shaderFile), 'utf8');
        const stages = transpileTgslToWgsl(tsSrc, { slots: rp.slots });
        expect(stages.vertexWgsl).toBeDefined();
        expect(stages.fragmentWgsl).toBeDefined();

        const vp = compileWgslToNv40(parseWgsl(stages.vertexWgsl!), 'vertex', {
          maxLoopSteps: rp.maxLoopSteps,
        });
        const fp = compileWgslToNv40(parseWgsl(stages.fragmentWgsl!), 'fragment', {
          maxLoopSteps: rp.maxLoopSteps,
        });

        expect(vp.asm.startsWith('!!VP2.0')).toBe(true);
        expect(fp.asm.startsWith('!!FP2.0')).toBe(true);
        expect(vp.maxRegisterUsed).toBeLessThanOrEqual(32);
        expect(fp.maxRegisterUsed).toBeLessThanOrEqual(32);
        // Never emit invalid SUBC opcode (cgcomp silently drops SUBC!)
        expect(fp.asm).not.toContain('SUBC ');
        // Keep FP instruction count safely below cgcomp's 1024-instruction table cap
        expect(fp.instructionCount).toBeLessThan(1024);
      }

      for (const ck of ex.computeKernels) {
        const tsSrc = readFileSync(join(ROOT, ck.shaderFile), 'utf8');
        const stages = transpileTgslToWgsl(tsSrc);
        expect(stages.computeWgsl).toBeDefined();

        const spu = compileWgslToSpu(parseWgsl(stages.computeWgsl!), ck.id);
        expect(spu.cSource).toContain(`tg_kernel_${ck.id}_item`);
        expect(spu.storages.length).toBeGreaterThanOrEqual(2);
      }
    }
  });

  test('specializes tgpu.slot variants for simple/vaporrave', () => {
    const src = readFileSync(join(ROOT, 'examples/shaders/vaporrave.tgpu.ts'), 'utf8');
    const cWgsl = transpileTgslToWgsl(src, { slots: { floorPatternSlot: 'floorCircles' } }).fragmentWgsl!;
    const gWgsl = transpileTgslToWgsl(src, { slots: { floorPatternSlot: 'floorGrid' } }).fragmentWgsl!;
    expect(cWgsl).toContain('floorCircles(');
    expect(gWgsl).toContain('floorGrid(');
  });

  test('emits hardware LOOP + ADDC + BRK for raymarching examples', () => {
    const cent = EXAMPLE_CATALOG.find((e) => e.id === 'centrifuge')!;
    const src = readFileSync(join(ROOT, cent.renderPipelines[0]!.shaderFile), 'utf8');
    const frag = transpileTgslToWgsl(src).fragmentWgsl!;
    const fp = compileWgslToNv40(parseWgsl(frag), 'fragment', { maxLoopSteps: 64 });
    expect(fp.hasLoops).toBe(true);
    expect(fp.asm).toContain('LOOP c[');
    expect(fp.asm).toContain('ADDC RC.x,');
    expect(fp.asm).toContain('BRK (TR);');
    expect(fp.asm).toContain('ENDLOOP;');
  });

  test('produces multi-target compatibility audits for PS3, Vita, 3DS, and PSP', () => {
    const slime = EXAMPLE_CATALOG.find((e) => e.id === 'slime')!;
    expect(auditShaderForTarget('ps3-rsx-spu', slime.features).compatible).toBe(true);
    expect(auditShaderForTarget('vita-gxm', slime.features).compatible).toBe(true);
    expect(auditShaderForTarget('psp-gu-vfpu', slime.features).compatible).toBe(true);

    const jelly = EXAMPLE_CATALOG.find((e) => e.id === 'jelly')!;
    expect(auditShaderForTarget('ps3-rsx-spu', jelly.features).compatible).toBe(true);
    expect(auditShaderForTarget('3ds-pica200', jelly.features).compatible).toBe(false);
    expect(auditShaderForTarget('psp-gu-vfpu', jelly.features).strategy).toContain('VFPU Soft-Tile');
  });
});
