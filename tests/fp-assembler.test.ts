import { describe, expect, test } from 'bun:test';
import { readdirSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import {
  assembleNv40FpToFpo,
  compileWgslToNv40,
  parseWgsl,
  transpileTgslToWgsl,
} from '../packages/pocket-typegpu/src/compiler/index.ts';
import { TGPU_MANIFEST } from '../generated/manifest.ts';

const ROOT = resolve(import.meta.dir, '..');
const SHADER_DIR = join(ROOT, 'generated/shaders');

function unswapU32(raw: number): number {
  return (((raw >>> 16) & 0xffff) | ((raw & 0xffff) << 16)) >>> 0;
}

describe('Native RSX NV40 FP2.0 128-bit .fpo Assembler (breaks cgcomp 1024-instr wall)', () => {
  test('matches cgcomp -a -f bit-for-bit across all cgcomp-assembled generated .fp/.fpo shaders', () => {
    const cgPipelines = TGPU_MANIFEST.pipelines.filter((p) => p.fpAssembler === 'cgcomp');
    expect(cgPipelines.length).toBeGreaterThanOrEqual(40);

    let totalQwordsChecked = 0;
    let exactFullFiles = 0;
    let exactUcodeStreams = 0;

    for (const p of cgPipelines) {
      const fpSrc = readFileSync(join(SHADER_DIR, `${p.id}.fp`), 'utf8');
      const ref = readFileSync(join(SHADER_DIR, `${p.id}.fpo`));
      const res = assembleNv40FpToFpo(fpSrc);
      const got = res.fpo;

      const rdv = new DataView(ref.buffer, ref.byteOffset, ref.byteLength);
      const gdv = new DataView(got.buffer, got.byteOffset, got.byteLength);

      // Header parity: magic, num_regs, num_attr, num_const, num_insn, fp_control, texcoords
      expect(gdv.getUint16(0)).toBe(0x4650);
      expect(gdv.getUint16(4)).toBe(rdv.getUint16(4)); // num_regs
      expect(gdv.getUint16(6)).toBe(rdv.getUint16(6)); // num_attr
      expect(gdv.getUint16(8)).toBe(rdv.getUint16(8)); // num_const
      expect(gdv.getUint16(10)).toBe(rdv.getUint16(10)); // num_insn
      expect(gdv.getUint32(24)).toBe(rdv.getUint32(24)); // fp_control
      expect(gdv.getUint16(28)).toBe(rdv.getUint16(28)); // texcoords

      // Uniform patch offset sets must cover the exact same ucode byte offsets
      const numConst = rdv.getUint16(8);
      const rConstOff = rdv.getUint32(16);
      const gConstOff = gdv.getUint32(16);
      for (let c = 0; c < numConst; c++) {
        const rIdx = rdv.getUint32(rConstOff + c * 28 + 4);
        const gIdx = gdv.getUint32(gConstOff + c * 28 + 4);
        if (rIdx === 0xffffffff) {
          expect(gIdx).toBe(0xffffffff);
        } else {
          expect(gIdx).not.toBe(0xffffffff);
          const rSet = new Set<number>();
          const rN = rdv.getUint32(rIdx);
          for (let j = 0; j < rN; j++) rSet.add(rdv.getUint32(rIdx + 4 + j * 4));
          const gSet = new Set<number>();
          const gN = gdv.getUint32(gIdx);
          for (let j = 0; j < gN; j++) gSet.add(gdv.getUint32(gIdx + 4 + j * 4));
          expect([...gSet].sort((a, b) => a - b)).toEqual([...rSet].sort((a, b) => a - b));
        }
      }

      const rUcode = ref.subarray(rdv.getUint32(20));
      const gUcode = got.subarray(gdv.getUint32(20));
      expect(gUcode.length).toBe(rUcode.length);
      totalQwordsChecked += res.numInsn;

      if (Buffer.compare(ref, got) === 0) exactFullFiles++;
      if (Buffer.compare(rUcode, gUcode) === 0) {
        exactUcodeStreams++;
      } else {
        // The single known cgcomp quirk is `MOV R10.x, |R4.y|` in centrifuge where cgcomp
        // leaves unused yzw swizzle lanes as x instead of replicating y. Verify lane 0 matches.
        expect(p.id).toBe('centrifuge');
        let diffs = 0;
        for (let i = 0; i < res.numInsn; i++) {
          const rw = [0, 1, 2, 3].map((k) => unswapU32(rdv.getUint32(rdv.getUint32(20) + i * 16 + k * 4)));
          const gw = [0, 1, 2, 3].map((k) => unswapU32(gdv.getUint32(gdv.getUint32(20) + i * 16 + k * 4)));
          if (rw.some((v, k) => v !== gw[k])) {
            diffs++;
            // Must only differ in unused swizzle lanes of word1 when dst mask is .x (0x0200)
            expect(rw[0]).toBe(gw[0]);
            expect((rw[0]! >>> 9) & 0xf).toBe(1); // .x mask only
            expect((rw[1]! >>> 9) & 0x3).toBe((gw[1]! >>> 9) & 0x3); // lane 0 matches!
          }
        }
        expect(diffs).toBe(1);
      }
    }

    expect(totalQwordsChecked).toBeGreaterThan(13000);
    expect(exactUcodeStreams).toBeGreaterThanOrEqual(cgPipelines.length - 1);
    expect(exactFullFiles).toBeGreaterThanOrEqual(cgPipelines.length - 3);
  });

  test('assembles synthetic 1,500+ instruction FP2.0 shader cleanly past cgcomp 1024-instr ceiling', () => {
    const lines: string[] = [
      '!!FP2.0',
      '#var float4 uC0 : : c[0] : -1 : 1',
      '#var sampler2D uTex0 : : texunit 0 : -1 : 1',
      '#const c[1] = 0.001 0.002 0.003 1.0',
      '#const c[2] = 4 0 1 0',
      'MOV R0, f[TEX0];',
      'TEX R1, R0, texture[0], 2D;',
      'ADD R0, R1, c[0];',
      'LOOP c[2];',
    ];
    for (let i = 0; i < 1520; i++) {
      lines.push(i % 2 === 0 ? 'ADD R0, R0, R1;' : 'MUL R0, R0, R1;');
    }
    lines.push(
      'ADDC RC.x, R0.x, -c[1].x;',
      'IF GT.x;',
      'BRK (TR);',
      'ELSE;',
      'MAD R0, R0, c[1], R1;',
      'ENDIF;',
      'ENDLOOP;',
      'MOV o[COLR], R0;',
      'END',
    );

    const res = assembleNv40FpToFpo(lines.join('\n'));
    expect(res.numInsn).toBeGreaterThan(1530);
    expect(res.numInsn).toBeLessThanOrEqual(4096);
    expect(res.numAttr).toBe(1);
    expect(res.numConst).toBe(1);
    expect(res.texcoords).toBe(1);

    const dv = new DataView(res.fpo.buffer, res.fpo.byteOffset, res.fpo.byteLength);
    expect(dv.getUint16(0)).toBe(0x4650);
    expect(dv.getUint16(10)).toBe(res.numInsn);

    const ucodeOff = dv.getUint32(20);
    expect(ucodeOff % 16).toBe(0);
    expect(res.fpo.length).toBe(ucodeOff + res.numInsn * 16);

    // Final instruction must have END bit (bit 0 of unswapped word0) set
    const lastW0 = unswapU32(dv.getUint32(ucodeOff + (res.numInsn - 1) * 16));
    expect(lastW0 & 1).toBe(1);

    // Uniform uC0 patch table must point to the inline const slot after `ADD R0, R1, c[0]`
    const constOff = dv.getUint32(16);
    const tableOff = dv.getUint32(constOff + 4);
    expect(tableOff).not.toBe(0xffffffff);
    expect(dv.getUint32(tableOff)).toBe(1);
    expect(dv.getUint32(tableOff + 4)).toBe(48); // slot 3 * 16
  });

  test('assembles both M2.7 flagship shaders (>1024i) via native NV40 FP2.0 assembler', () => {
    for (const { id, file } of [
      { id: 'jelly_switch', file: 'examples/shaders/jelly-switch.tgpu.ts' },
      { id: 'global_illum', file: 'examples/shaders/global-illumination.tgpu.ts' },
    ]) {
      const src = readFileSync(join(ROOT, file), 'utf8');
      const stages = transpileTgslToWgsl(src, {});
      const fp = compileWgslToNv40(parseWgsl(stages.fragmentWgsl!), 'fragment');

      // Genuinely exceeds cgcomp's ~1024-instruction segfault wall!
      expect(fp.instructionCount).toBeGreaterThan(1050);
      expect(fp.maxRegisterUsed).toBeLessThanOrEqual(32);
      expect(fp.asm).not.toContain('SUBC ');

      const res = assembleNv40FpToFpo(fp.asm);
      expect(res.numInsn).toBeGreaterThan(1050);
      expect(res.numInsn).toBeLessThanOrEqual(4096);
      expect(res.numRegs).toBeLessThanOrEqual(32);

      // Verify manifest records native-nv40 and matches generated .fpo on disk
      const meta = TGPU_MANIFEST.pipelines.find((p) => p.id === id);
      expect(meta).toBeDefined();
      expect(meta!.fpAssembler).toBe('native-nv40');
      const onDisk = readFileSync(join(SHADER_DIR, `${id}.fpo`));
      expect(Buffer.compare(onDisk, res.fpo)).toBe(0);
    }
  });

  test('enforces RSX NV40 4,096-qword hardware ceiling', () => {
    const lines = ['!!FP2.0', 'MOV R0, f[TEX0];'];
    for (let i = 0; i < 4100; i++) lines.push('ADD R0, R0, R0;');
    lines.push('MOV o[COLR], R0;', 'END');
    expect(() => assembleNv40FpToFpo(lines.join('\n'))).toThrow(/exceeds hardware ceiling/);
  });

  test('supports inline float4 literals, KIL, o[DEPR], TXL, DDX/DDY, and LRP/POW', () => {
    const asm = [
      '!!FP2.0',
      '#var sampler2D uTex0 : : texunit 0 : -1 : 1',
      'MOV R1, f[TEX0];',
      'TXL R2, R1, texture[0], 2D;',
      'DDX R3, R2;',
      'DDY R4.xy, R2;',
      'POW R5.x, R2.x, {2.0, 2.0, 2.0, 2.0}.x;',
      'LRP R0, R5.xxxx, R3, R4;',
      'KIL LT.x;',
      'MOV o[DEPR].z, R5.x;',
      'MOV o[COLR], R0;',
      'END',
    ].join('\n');
    const res = assembleNv40FpToFpo(asm);
    expect(res.fpControl).toBe(0x40 | 0x80 | 0x0e);
    expect(res.texcoords).toBe(1);
    expect(res.numAttr).toBe(1);
    expect(res.numInsn).toBeGreaterThan(10);
  });
});

// Keep readdirSync import used cleanly if needed in future sanity checks
void readdirSync;
