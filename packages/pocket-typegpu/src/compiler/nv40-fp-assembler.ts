/**
 * Native TypeScript RSX NV40 FP2.0 128-bit Microcode -> PSL1GHT `.fpo` Assembler.
 *
 * Breaks `cgcomp -a -f`'s hardcoded ~1024-instruction parser table segfault and
 * unlocks RSX NV40's true 4,096-instruction fragment shader ceiling while remaining
 * bit-for-bit compatible with `cgcomp -a -f` and PSL1GHT `rsxFragmentProgram`.
 */

export interface Nv40FpAssembleResult {
  fpo: Uint8Array;
  numInsn: number;
  numRegs: number;
  numAttr: number;
  numConst: number;
  fpControl: number;
  texcoords: number;
}

const NV40_FP_MAX_INSN = 4096;

// PSL1GHT rsx_program.h PARAM_* constants
const PARAM_TYPE: Record<string, number> = {
  bool: 0,
  bool1: 1,
  bool2: 2,
  bool3: 3,
  bool4: 4,
  float: 5,
  float1: 6,
  float2: 7,
  float3: 8,
  float4: 9,
  float3x4: 10,
  float4x4: 11,
  float3x3: 12,
  float4x3: 13,
  sampler1D: 14,
  sampler2D: 15,
  sampler3D: 16,
  samplerCUBE: 17,
  samplerRECT: 18,
};

// NV40 FP2.0 primary ALU/TEX opcodes (word0 bits 29:24)
const FP_OP: Record<string, number> = {
  NOP: 0x00,
  MOV: 0x01,
  MUL: 0x02,
  ADD: 0x03,
  MAD: 0x04,
  DP3: 0x05,
  DP4: 0x06,
  MIN: 0x08,
  MAX: 0x09,
  SLT: 0x0a,
  SGE: 0x0b,
  SLE: 0x0c,
  SGT: 0x0d,
  SNE: 0x0e,
  SEQ: 0x0f,
  FRC: 0x10,
  FLR: 0x11,
  KIL: 0x12,
  DDX: 0x15,
  DDY: 0x16,
  TEX: 0x17,
  TXP: 0x18,
  RCP: 0x1a,
  RSQ: 0x1b,
  EX2: 0x1c,
  LG2: 0x1d,
  COS: 0x22,
  SIN: 0x23,
  TXL: 0x2f,
  TXB: 0x31,
};

// NV40 FP2.0 branch opcodes (word0 bits 31:24)
const FP_BR_BRK = 0x40;
const FP_BR_IF = 0x42;
const FP_BR_LOOP = 0x43;

// NV40 condition codes (word1 bits 20:18)
const COND_CODE: Record<string, number> = {
  FL: 0,
  LT: 1,
  EQ: 2,
  LE: 3,
  GT: 4,
  NE: 5,
  GE: 6,
  TR: 7,
};

// NV40 FP2.0 input register indices (word0 bits 16:13)
const INPUT_REG: Record<string, number> = {
  WPOS: 0,
  COL0: 1,
  COL1: 2,
  FOGC: 3,
  TEX0: 4,
  TEX1: 5,
  TEX2: 6,
  TEX3: 7,
  TEX4: 8,
  TEX5: 9,
  TEX6: 10,
  TEX7: 11,
};

const SWZ_CH: Record<string, number> = {
  x: 0,
  y: 1,
  z: 2,
  w: 3,
  r: 0,
  g: 1,
  b: 2,
  a: 3,
};

const SWZ_XYZW = 0xe4; // 0 | (1<<2) | (2<<4) | (3<<6)

interface UniformVar {
  name: string;
  type: number;
  slot: number;
  offsets: number[]; // byte offsets in ucode stream to patch
}

interface SamplerAttr {
  name: string;
  type: number;
  unit: number;
}

interface DstOperand {
  reg: number;
  half: boolean;
  noDest: boolean;
  mask: number; // bitmask x=1,y=2,z=4,w=8
  isDepth: boolean;
}

interface SrcOperand {
  kind: 'temp' | 'input' | 'const';
  reg: number; // temp reg idx, or input idx (0..11), or const slot idx (-1 if inline literal)
  half: boolean;
  swz: number; // packed 8-bit swizzle (x | y<<2 | z<<4 | w<<6)
  neg: boolean;
  abs: boolean;
  inlineValues?: [number, number, number, number];
}

interface CondSpec {
  cond: number;
  swz: number;
}

interface EncodedSlot {
  w0: number;
  w1: number;
  w2: number;
  w3: number;
  isConstData: boolean;
}

const f32Buf = new ArrayBuffer(4);
const f32View = new Float32Array(f32Buf);
const u32View = new Uint32Array(f32Buf);

function floatToU32(v: number): number {
  f32View[0] = v;
  return u32View[0]!;
}

function swapHalfwords(w: number): number {
  return (((w >>> 16) & 0xffff) | ((w & 0xffff) << 16)) >>> 0;
}

function encodeSwizzle(s: string | undefined): number {
  if (!s || s.length === 0) return SWZ_XYZW;
  const lanes: number[] = [];
  for (let i = 0; i < s.length && i < 4; i++) {
    const ch = SWZ_CH[s[i]!];
    if (ch === undefined) {
      throw new Error(`Invalid NV40 FP swizzle component '${s[i]}' in '.${s}'`);
    }
    lanes.push(ch);
  }
  while (lanes.length < 4) {
    lanes.push(lanes[lanes.length - 1]!);
  }
  return (lanes[0]! | (lanes[1]! << 2) | (lanes[2]! << 4) | (lanes[3]! << 6)) & 0xff;
}

function swizzleOfSwizzle(baseSwz: number, selector: [number, number, number, number]): number {
  const b = [
    baseSwz & 3,
    (baseSwz >>> 2) & 3,
    (baseSwz >>> 4) & 3,
    (baseSwz >>> 6) & 3,
  ];
  return (
    b[selector[0]]! |
    (b[selector[1]]! << 2) |
    (b[selector[2]]! << 4) |
    (b[selector[3]]! << 6)
  );
}

function encodeWritemask(s: string | undefined): number {
  if (!s || s.length === 0) return 0xf;
  let mask = 0;
  for (let i = 0; i < s.length; i++) {
    const ch = SWZ_CH[s[i]!];
    if (ch === undefined) {
      throw new Error(`Invalid NV40 FP writemask component '${s[i]}' in '.${s}'`);
    }
    mask |= 1 << ch;
  }
  return mask;
}

function parseCondSpec(raw: string): CondSpec {
  const cleaned = raw.trim().replace(/^\(/, '').replace(/\)$/, '').trim();
  const dot = cleaned.indexOf('.');
  const name = (dot >= 0 ? cleaned.slice(0, dot) : cleaned).toUpperCase();
  const swzStr = dot >= 0 ? cleaned.slice(dot + 1) : undefined;
  const cond = COND_CODE[name];
  if (cond === undefined) {
    throw new Error(`Unknown NV40 FP condition code '${raw}'`);
  }
  return { cond, swz: encodeSwizzle(swzStr) };
}

function parseDst(raw: string): DstOperand {
  const s = raw.trim();
  // Strip optional conditional write suffix like "R0 (GT.x)" if ever present
  const sp = s.indexOf(' ');
  const base = sp >= 0 ? s.slice(0, sp) : s;
  const dot = base.indexOf('.');
  const regPart = dot >= 0 ? base.slice(0, dot) : base;
  const maskPart = dot >= 0 ? base.slice(dot + 1) : undefined;
  const mask = encodeWritemask(maskPart);

  if (regPart === 'o[COLR]') {
    return { reg: 0, half: false, noDest: false, mask, isDepth: false };
  }
  if (regPart === 'o[COLH]') {
    return { reg: 0, half: true, noDest: false, mask, isDepth: false };
  }
  if (regPart === 'o[DEPR]') {
    return { reg: 1, half: false, noDest: false, mask, isDepth: true };
  }
  if (regPart === 'RC') {
    return { reg: 63, half: false, noDest: true, mask, isDepth: false };
  }
  const m = /^([RH])(\d+)$/.exec(regPart);
  if (m) {
    const reg = Number(m[2]);
    if (reg < 0 || reg > 47) throw new Error(`NV40 FP dst register out of range: ${regPart}`);
    return { reg, half: m[1] === 'H', noDest: false, mask, isDepth: false };
  }
  throw new Error(`Unsupported NV40 FP destination operand: '${raw}'`);
}

function parseSrc(raw: string): SrcOperand {
  let s = raw.trim();
  let neg = false;
  let abs = false;

  if (s.startsWith('-')) {
    neg = true;
    s = s.slice(1).trim();
  }
  if (s.startsWith('|')) {
    const endPipe = s.lastIndexOf('|');
    if (endPipe <= 0) throw new Error(`Malformed abs operand: '${raw}'`);
    abs = true;
    const inner = s.slice(1, endPipe).trim();
    const trailing = s.slice(endPipe + 1).trim();
    s = inner + trailing;
  }

  // Inline literal {a, b, c, d}
  if (s.startsWith('{')) {
    const endBrace = s.indexOf('}');
    if (endBrace < 0) throw new Error(`Malformed inline constant: '${raw}'`);
    const parts = s
      .slice(1, endBrace)
      .split(',')
      .map((x) => Number(x.trim()));
    const v0 = parts[0] ?? 0;
    const v1 = parts[1] ?? v0;
    const v2 = parts[2] ?? v1;
    const v3 = parts[3] ?? v2;
    const tail = s.slice(endBrace + 1).trim();
    const swz = tail.startsWith('.') ? encodeSwizzle(tail.slice(1)) : SWZ_XYZW;
    return {
      kind: 'const',
      reg: -1,
      half: false,
      swz,
      neg,
      abs,
      inlineValues: [v0, v1, v2, v3],
    };
  }

  const dot = s.indexOf('.');
  const regPart = dot >= 0 ? s.slice(0, dot) : s;
  const swzPart = dot >= 0 ? s.slice(dot + 1) : undefined;
  const swz = encodeSwizzle(swzPart);

  // Fragment input f[TEX0], f[WPOS], etc.
  const fm = /^f\[([A-Z0-9]+)\]$/.exec(regPart);
  if (fm) {
    const idx = INPUT_REG[fm[1]!];
    if (idx === undefined) throw new Error(`Unknown NV40 FP input register: '${regPart}'`);
    return { kind: 'input', reg: idx, half: false, swz, neg, abs };
  }

  // Constant c[N]
  const cm = /^c\[(\d+)\]$/.exec(regPart);
  if (cm) {
    return { kind: 'const', reg: Number(cm[1]), half: false, swz, neg, abs };
  }

  // Temp register R0..R31 / H0..H31
  const rm = /^([RH])(\d+)$/.exec(regPart);
  if (rm) {
    return { kind: 'temp', reg: Number(rm[2]), half: rm[1] === 'H', swz, neg, abs };
  }

  throw new Error(`Unsupported NV40 FP source operand: '${raw}'`);
}

function splitOperands(rest: string): string[] {
  const out: string[] = [];
  let depth = 0;
  let cur = '';
  for (let i = 0; i < rest.length; i++) {
    const ch = rest[i]!;
    if (ch === '{' || ch === '(' || ch === '[') depth++;
    else if (ch === '}' || ch === ')' || ch === ']') depth--;
    if (ch === ',' && depth === 0) {
      out.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  if (cur.trim().length > 0) out.push(cur.trim());
  return out;
}

function encodeSrcWord(src: SrcOperand | null, isSrc0: boolean): number {
  if (!src) {
    // Default unused source: temp R0.xyzw
    return SWZ_XYZW << 9;
  }
  let w = 0;
  const typeBits = src.kind === 'temp' ? 0 : src.kind === 'input' ? 1 : 2;
  const regBits = src.kind === 'temp' ? src.reg & 0x3f : 0;
  w |= typeBits;
  w |= regBits << 2;
  if (src.half) w |= 1 << 8;
  w |= (src.swz & 0xff) << 9;
  if (src.neg) w |= 1 << 17;
  if (src.abs) {
    // In NV40 FP2.0, src0 ABS is bit 29 (0x20000000); src1/src2 ABS is bit 18 (0x00040000)
    w |= isSrc0 ? 1 << 29 : 1 << 18;
  }
  return w >>> 0;
}

/**
 * Assemble NV40 FP2.0 text assembly (`!!FP2.0`) directly into a PSL1GHT `.fpo` binary.
 */
export function assembleNv40FpToFpo(fpAsm: string): Nv40FpAssembleResult {
  const lines = fpAsm.split(/\r?\n/);

  const uniforms: UniformVar[] = [];
  const uniformBySlot = new Map<number, UniformVar>();
  const attrs: SamplerAttr[] = [];
  const constDefs = new Map<number, [number, number, number, number]>();

  const rawInsns: string[] = [];

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith('!!')) continue;

    if (line.startsWith('#var ')) {
      // #var float4 uC0 : : c[0] : -1 : 1
      // #var sampler2D uTex0 : : texunit 0 : -1 : 1
      const parts = line
        .slice(5)
        .split(':')
        .map((p) => p.trim());
      const decl = parts[0]!.split(/\s+/);
      const typeName = decl[0]!;
      const varName = decl[1]!;
      const binding = parts[2] ?? '';
      const pType = PARAM_TYPE[typeName] ?? 0xff;

      const cMatch = /^c\[(\d+)\]$/.exec(binding);
      const tMatch = /^texunit\s+(\d+)$/.exec(binding);
      if (cMatch) {
        const slot = Number(cMatch[1]);
        const u: UniformVar = { name: varName, type: pType, slot, offsets: [] };
        uniforms.push(u);
        uniformBySlot.set(slot, u);
      } else if (tMatch) {
        attrs.push({ name: varName, type: pType, unit: Number(tMatch[1]) });
      }
      continue;
    }

    if (line.startsWith('#const ')) {
      // #const c[2] = 0.0 0.5 1.0 2.0
      const m = /^#const\s+c\[(\d+)\]\s*=\s*(.+)$/.exec(line);
      if (m) {
        const slot = Number(m[1]);
        const nums = m[2]!
          .trim()
          .split(/\s+/)
          .map((x) => Number(x));
        constDefs.set(slot, [nums[0] ?? 0, nums[1] ?? 0, nums[2] ?? 0, nums[3] ?? 0]);
      }
      continue;
    }

    if (line.startsWith('#')) continue;

    // Strip trailing inline comments and semicolon
    const noComment = line.replace(/#.*$/, '').trim();
    if (!noComment) continue;
    rawInsns.push(noComment.replace(/;$/, '').trim());
  }

  // Pass 1: find all used user R registers & whether a scratch register is needed (LRP / POW / 4-comp DDX/DDY)
  const usedUserRegs = new Set<number>([0]); // R0 is reserved for o[COLR]
  let maxUserReg = 0;
  let needsScratchReg = false;

  for (const insn of rawInsns) {
    if (insn === 'END' || insn === 'ELSE' || insn === 'ENDIF' || insn === 'ENDLOOP' || insn === 'NOP') {
      continue;
    }
    const spaceIdx = insn.search(/\s/);
    const mnemRaw = (spaceIdx >= 0 ? insn.slice(0, spaceIdx) : insn).toUpperCase();
    const rest = spaceIdx >= 0 ? insn.slice(spaceIdx + 1).trim() : '';

    // Scan all R<n> references
    for (const m of rest.matchAll(/\bR(\d+)\b/g)) {
      const r = Number(m[1]);
      usedUserRegs.add(r);
      if (r > maxUserReg) maxUserReg = r;
    }
    if (rest.includes('o[DEPR]')) {
      usedUserRegs.add(1);
      if (1 > maxUserReg) maxUserReg = 1;
    }

    const baseOp = mnemRaw.replace(/_SAT$/, '').replace(/C$/, '');
    if (baseOp === 'LRP' || baseOp === 'POW') {
      needsScratchReg = true;
    } else if (baseOp === 'DDX' || baseOp === 'DDY') {
      const ops = splitOperands(rest);
      if (ops[0]) {
        const d = parseDst(ops[0]);
        if ((d.mask & 0xc) !== 0) needsScratchReg = true;
      }
    }
  }

  // Pick the lowest unused register >= 1 for scratch (matching cgcomp's allocator & saving regs!)
  let scratchReg = 1;
  while (usedUserRegs.has(scratchReg)) scratchReg++;
  const maxRegUsed = needsScratchReg ? Math.max(maxUserReg, scratchReg) : maxUserReg;
  const numRegs = Math.max(maxRegUsed + 1, 2);

  // Pass 2: emit NV40 FP2.0 128-bit microcode slots
  const slots: EncodedSlot[] = [];
  let usesKil = false;
  let writesDepth = false;
  let texcoords = 0;

  interface IfPatch {
    slotIdx: number;
    elseIdx: number | null;
  }
  const ifStack: IfPatch[] = [];
  const loopStack: number[] = [];

  const emitAlu = (
    opCode: number,
    dst: DstOperand,
    s0: SrcOperand | null,
    s1: SrcOperand | null,
    s2: SrcOperand | null,
    opts?: {
      condWrite?: boolean;
      saturate?: boolean;
      texUnit?: number;
      cond?: CondSpec;
    },
  ) => {
    if (dst.isDepth) writesDepth = true;

    // Determine input source register (at most one f[...] per NV40 instruction)
    let inputIdx = 0;
    let hasTexInput = false;
    for (const s of [s0, s1, s2]) {
      if (s && s.kind === 'input') {
        inputIdx = s.reg;
        if (s.reg >= 4 && s.reg <= 11) {
          hasTexInput = true;
          texcoords |= 1 << (s.reg - 4);
        }
      }
    }

    let w0 = 0;
    w0 |= (dst.reg & 0x3f) << 1;
    if (dst.half) w0 |= 1 << 7;
    if (dst.noDest) w0 |= 1 << 8;
    w0 |= (dst.mask & 0xf) << 9;
    w0 |= (inputIdx & 0xf) << 13;
    if (opts?.texUnit !== undefined) {
      w0 |= (opts.texUnit & 0xf) << 17;
    }
    w0 |= (opCode & 0x3f) << 24;
    if (opts?.condWrite) w0 |= 1 << 30;
    if (opts?.saturate) w0 |= 1 << 31;

    const condCode = opts?.cond ? opts.cond.cond : COND_CODE.TR!;
    const condSwz = opts?.cond ? opts.cond.swz : SWZ_XYZW;

    let w1 = encodeSrcWord(s0, true);
    w1 |= (condCode & 0x7) << 18;
    w1 |= (condSwz & 0xff) << 21;

    const w2 = encodeSrcWord(s1, false);
    let w3 = encodeSrcWord(s2, false);

    if (hasTexInput) {
      w3 |= 0x3fe00000;
      if (opCode === FP_OP.MUL || opCode === FP_OP.DP3 || opCode === FP_OP.DP4) {
        w3 |= 0x80000000;
      }
    }

    slots.push({
      w0: w0 >>> 0,
      w1: w1 >>> 0,
      w2: w2 >>> 0,
      w3: w3 >>> 0,
      isConstData: false,
    });

    // Check if any operand references a constant (c[N] or inline literal)
    let constSrc: SrcOperand | null = null;
    for (const s of [s0, s1, s2]) {
      if (s && s.kind === 'const') {
        if (constSrc && constSrc.reg !== s.reg) {
          throw new Error(
            `NV40 FP2.0 instruction cannot reference two distinct constants c[${constSrc.reg}] and c[${s.reg}]`,
          );
        }
        constSrc = s;
      }
    }

    if (constSrc) {
      const constByteOffset = slots.length * 16;
      if (constSrc.inlineValues) {
        const [v0, v1, v2, v3] = constSrc.inlineValues;
        slots.push({
          w0: floatToU32(v0),
          w1: floatToU32(v1),
          w2: floatToU32(v2),
          w3: floatToU32(v3),
          isConstData: true,
        });
      } else {
        const u = uniformBySlot.get(constSrc.reg);
        if (u) {
          u.offsets.push(constByteOffset);
          slots.push({ w0: 0, w1: 0, w2: 0, w3: 0, isConstData: true });
        } else {
          const vals = constDefs.get(constSrc.reg) ?? [0, 0, 0, 0];
          slots.push({
            w0: floatToU32(vals[0]),
            w1: floatToU32(vals[1]),
            w2: floatToU32(vals[2]),
            w3: floatToU32(vals[3]),
            isConstData: true,
          });
        }
      }
    }
  };

  for (const insn of rawInsns) {
    if (insn === 'END') break;
    if (insn === 'NOP') {
      emitAlu(FP_OP.NOP!, { reg: 0, half: false, noDest: false, mask: 0, isDepth: false }, null, null, null);
      continue;
    }

    const spaceIdx = insn.search(/\s/);
    const mnemRaw = (spaceIdx >= 0 ? insn.slice(0, spaceIdx) : insn).toUpperCase();
    const rest = spaceIdx >= 0 ? insn.slice(spaceIdx + 1).trim() : '';

    // Control flow instructions
    if (mnemRaw === 'LOOP') {
      const cm = /^c\[(\d+)\]$/.exec(rest);
      if (!cm) throw new Error(`LOOP expects c[N] constant, got '${rest}'`);
      const vals = constDefs.get(Number(cm[1]));
      if (!vals) throw new Error(`LOOP constant c[${cm[1]}] not defined via #const`);
      const count = Math.round(vals[0]) & 0xff;
      const init = Math.round(vals[1]) & 0xff;
      const step = Math.round(vals[2]) & 0xff;
      const w0 = ((FP_BR_LOOP << 24) | 0x00400000) >>> 0;
      const w1 = ((COND_CODE.TR! << 18) | (SWZ_XYZW << 21)) >>> 0;
      const w2 = (0x80000000 | (count << 2) | (init << 10) | (step << 19)) >>> 0;
      loopStack.push(slots.length);
      slots.push({ w0, w1, w2, w3: 0, isConstData: false });
      continue;
    }

    if (mnemRaw === 'ENDLOOP') {
      const loopIdx = loopStack.pop();
      if (loopIdx === undefined) throw new Error('Unmatched ENDLOOP');
      slots[loopIdx]!.w3 = (slots.length << 2) >>> 0;
      continue;
    }

    if (mnemRaw === 'IF') {
      const condSpec = parseCondSpec(rest);
      const w0 = ((FP_BR_IF << 24) | 0x00400000) >>> 0;
      const w1 = (((condSpec.cond & 7) << 18) | ((condSpec.swz & 0xff) << 21)) >>> 0;
      ifStack.push({ slotIdx: slots.length, elseIdx: null });
      slots.push({ w0, w1, w2: 0x80000000, w3: 0, isConstData: false });
      continue;
    }

    if (mnemRaw === 'ELSE') {
      const top = ifStack[ifStack.length - 1];
      if (!top) throw new Error('Unmatched ELSE');
      top.elseIdx = slots.length;
      continue;
    }

    if (mnemRaw === 'ENDIF') {
      const top = ifStack.pop();
      if (!top) throw new Error('Unmatched ENDIF');
      const endTarget = (slots.length << 2) >>> 0;
      const elseTarget = ((top.elseIdx !== null ? top.elseIdx : slots.length) << 2) >>> 0;
      slots[top.slotIdx]!.w2 = (0x80000000 | elseTarget) >>> 0;
      slots[top.slotIdx]!.w3 = endTarget;
      continue;
    }

    if (mnemRaw === 'BRK') {
      const condSpec = rest.length > 0 ? parseCondSpec(rest) : { cond: COND_CODE.TR!, swz: SWZ_XYZW };
      const w0 = (FP_BR_BRK << 24) >>> 0;
      const w1 = (((condSpec.cond & 7) << 18) | ((condSpec.swz & 0xff) << 21)) >>> 0;
      slots.push({ w0, w1, w2: 0x80000000, w3: 0, isConstData: false });
      continue;
    }

    if (mnemRaw === 'KIL') {
      usesKil = true;
      const condSpec = parseCondSpec(rest);
      emitAlu(
        FP_OP.KIL!,
        { reg: 63, half: false, noDest: false, mask: 0xf, isDepth: false },
        null,
        null,
        null,
        { condWrite: true, cond: condSpec },
      );
      continue;
    }

    // Parse optional _SAT and C (cond-write) suffixes
    let mnem = mnemRaw;
    let saturate = false;
    let condWrite = false;
    if (mnem.endsWith('_SAT')) {
      saturate = true;
      mnem = mnem.slice(0, -4);
    }
    if (mnem.endsWith('C') && mnem !== 'FRC' && !FP_OP[mnem]) {
      const candidate = mnem.slice(0, -1);
      if (FP_OP[candidate] !== undefined || candidate === 'LRP' || candidate === 'SUB') {
        condWrite = true;
        mnem = candidate;
      }
    }

    const ops = splitOperands(rest);

    // Pseudo-instructions lowered identically to `cgcomp -a -f`
    if (mnem === 'LRP') {
      if (ops.length !== 4) throw new Error(`LRP expects 4 operands: ${insn}`);
      const dst = parseDst(ops[0]!);
      const s0 = parseSrc(ops[1]!);
      const s1 = parseSrc(ops[2]!);
      const s2 = parseSrc(ops[3]!);
      const tmpDst: DstOperand = { reg: scratchReg, half: false, noDest: false, mask: dst.mask, isDepth: false };
      const tmpSrc: SrcOperand = { kind: 'temp', reg: scratchReg, half: false, swz: SWZ_XYZW, neg: false, abs: false };
      const negS0: SrcOperand = { ...s0, neg: !s0.neg };
      emitAlu(FP_OP.MAD!, tmpDst, negS0, s2, s2);
      emitAlu(FP_OP.MAD!, dst, s0, s1, tmpSrc, { condWrite, saturate });
      continue;
    }

    if (mnem === 'POW') {
      if (ops.length !== 3) throw new Error(`POW expects 3 operands: ${insn}`);
      const dst = parseDst(ops[0]!);
      const s0 = parseSrc(ops[1]!);
      const s1 = parseSrc(ops[2]!);
      const tmpDstX: DstOperand = { reg: scratchReg, half: false, noDest: false, mask: 0x1, isDepth: false };
      const tmpSrcX: SrcOperand = { kind: 'temp', reg: scratchReg, half: false, swz: 0x00, neg: false, abs: false };
      emitAlu(FP_OP.LG2!, tmpDstX, s0, null, null);
      emitAlu(FP_OP.MUL!, tmpDstX, tmpSrcX, s1, null);
      emitAlu(FP_OP.EX2!, dst, tmpSrcX, null, null, { condWrite, saturate });
      continue;
    }

    if (mnem === 'DDX' || mnem === 'DDY') {
      if (ops.length !== 2) throw new Error(`${mnem} expects 2 operands: ${insn}`);
      const dst = parseDst(ops[0]!);
      const s0 = parseSrc(ops[1]!);
      const opCode = FP_OP[mnem]!;
      if ((dst.mask & 0xc) === 0) {
        emitAlu(opCode, dst, s0, null, null, { condWrite, saturate });
      } else {
        // NV40 DDX/DDY computes xy lanes at a time; expand zw identically to cgcomp
        const tmpXY: DstOperand = { reg: scratchReg, half: false, noDest: false, mask: 0x3, isDepth: false };
        const tmpZW: DstOperand = { reg: scratchReg, half: false, noDest: false, mask: 0xc, isDepth: false };
        const s0ZW: SrcOperand = { ...s0, swz: swizzleOfSwizzle(s0.swz, [2, 3, 2, 3]) };
        const tmpSrcXYXY: SrcOperand = {
          kind: 'temp',
          reg: scratchReg,
          half: false,
          swz: encodeSwizzle('xyxy'),
          neg: false,
          abs: false,
        };
        const tmpSrcAll: SrcOperand = {
          kind: 'temp',
          reg: scratchReg,
          half: false,
          swz: SWZ_XYZW,
          neg: false,
          abs: false,
        };
        emitAlu(opCode, tmpXY, s0ZW, null, null);
        emitAlu(FP_OP.MOV!, tmpZW, tmpSrcXYXY, null, null);
        emitAlu(opCode, tmpXY, s0, null, null);
        emitAlu(FP_OP.MOV!, dst, tmpSrcAll, null, null, { condWrite, saturate });
      }
      continue;
    }

    if (mnem === 'SUB') {
      if (ops.length !== 3) throw new Error(`SUB expects 3 operands: ${insn}`);
      const dst = parseDst(ops[0]!);
      const s0 = parseSrc(ops[1]!);
      const s1 = parseSrc(ops[2]!);
      emitAlu(FP_OP.ADD!, dst, s0, { ...s1, neg: !s1.neg }, null, { condWrite, saturate });
      continue;
    }

    // Texture sampling ops: TEX / TXP / TXB / TXL dst, coord, texture[N], target
    if (mnem === 'TEX' || mnem === 'TXP' || mnem === 'TXB' || mnem === 'TXL') {
      if (ops.length !== 4) throw new Error(`${mnem} expects 4 operands: ${insn}`);
      const dst = parseDst(ops[0]!);
      const coord = parseSrc(ops[1]!);
      const tm = /^texture\[(\d+)\]$/.exec(ops[2]!);
      if (!tm) throw new Error(`Invalid texture unit '${ops[2]}' in: ${insn}`);
      const texUnit = Number(tm[1]);
      if (mnem === 'TXL') {
        const lodSrc: SrcOperand = { ...coord, swz: encodeSwizzle('wwww') };
        emitAlu(FP_OP.TXL!, dst, coord, lodSrc, null, { texUnit, condWrite, saturate });
      } else {
        emitAlu(FP_OP[mnem]!, dst, coord, null, null, { texUnit, condWrite, saturate });
      }
      continue;
    }

    // Standard 1/2/3-operand ALU instructions
    const opCode = FP_OP[mnem];
    if (opCode === undefined) {
      throw new Error(`Unsupported NV40 FP2.0 mnemonic '${mnemRaw}' in: ${insn}`);
    }
    if (ops.length < 2 || ops.length > 4) {
      throw new Error(`Unexpected operand count (${ops.length}) for '${mnemRaw}': ${insn}`);
    }
    const dst = parseDst(ops[0]!);
    const s0 = parseSrc(ops[1]!);
    const s1 = ops.length >= 3 ? parseSrc(ops[2]!) : null;
    const s2 = ops.length >= 4 ? parseSrc(ops[3]!) : null;
    emitAlu(opCode, dst, s0, s1, s2, { condWrite, saturate });
  }

  if (ifStack.length > 0) throw new Error(`Unclosed IF block(s): ${ifStack.length}`);
  if (loopStack.length > 0) throw new Error(`Unclosed LOOP block(s): ${loopStack.length}`);

  if (slots.length === 0) {
    emitAlu(FP_OP.NOP!, { reg: 0, half: false, noDest: false, mask: 0, isDepth: false }, null, null, null);
  }

  if (slots.length > NV40_FP_MAX_INSN) {
    throw new Error(
      `NV40 FP2.0 microcode exceeds hardware ceiling (${slots.length} > ${NV40_FP_MAX_INSN} qwords)`,
    );
  }

  // Mark END bit (word0 bit 0) on the final non-const instruction
  let lastInsnIdx = slots.length - 1;
  while (lastInsnIdx > 0 && slots[lastInsnIdx]!.isConstData) {
    lastInsnIdx--;
  }
  slots[lastInsnIdx]!.w0 = (slots[lastInsnIdx]!.w0 | 1) >>> 0;

  // Build PSL1GHT `.fpo` binary layout (byte-for-byte compatible with cgcomp)
  const HEADER_SIZE = 36;
  const ATTR_SIZE = 12;
  const CONST_SIZE = 28;

  const attrOff = HEADER_SIZE;
  const coTableStart = attrOff + attrs.length * ATTR_SIZE;

  // Compute const offset table addresses
  let cursor = coTableStart;
  const coTableOffsets: number[] = [];
  for (const u of uniforms) {
    if (u.offsets.length > 0) {
      coTableOffsets.push(cursor);
      cursor += 4 + u.offsets.length * 4;
    } else {
      coTableOffsets.push(0xffffffff);
      cursor += 4; // cgcomp emits a 4-byte 0 word for unused const tables
    }
  }

  const constOff = cursor;
  cursor += uniforms.length * CONST_SIZE;

  // String table: uniform names followed by attribute names (NUL-terminated)
  const constNameOffs: number[] = [];
  const attrNameOffs: number[] = [];
  const strChunks: Uint8Array[] = [];
  const enc = new TextEncoder();

  for (const u of uniforms) {
    constNameOffs.push(cursor);
    const bytes = enc.encode(u.name + '\0');
    strChunks.push(bytes);
    cursor += bytes.length;
  }
  for (const a of attrs) {
    attrNameOffs.push(cursor);
    const bytes = enc.encode(a.name + '\0');
    strChunks.push(bytes);
    cursor += bytes.length;
  }

  // Align ucode_off to 16 bytes
  const ucodeOff = (cursor + 15) & ~15;
  const totalBytes = ucodeOff + slots.length * 16;

  const out = new Uint8Array(totalBytes);
  const dv = new DataView(out.buffer);

  const fpControl = (0x40 | (usesKil ? 0x80 : 0) | (writesDepth ? 0x0e : 0)) >>> 0;

  // Write rsxFragmentProgram header (big-endian)
  dv.setUint16(0, 0x4650, false); // "FP"
  dv.setUint16(2, 0, false);
  dv.setUint16(4, numRegs, false);
  dv.setUint16(6, attrs.length, false);
  dv.setUint16(8, uniforms.length, false);
  dv.setUint16(10, slots.length, false);
  dv.setUint32(12, attrOff, false);
  dv.setUint32(16, constOff, false);
  dv.setUint32(20, ucodeOff, false);
  dv.setUint32(24, fpControl, false);
  dv.setUint16(28, texcoords, false);
  dv.setUint16(30, 0, false); // texcoord2D
  dv.setUint16(32, 0, false); // texcoord3D
  dv.setUint16(34, 0, false); // _pad1

  // Write rsxProgramAttrib[]
  for (let i = 0; i < attrs.length; i++) {
    const o = attrOff + i * ATTR_SIZE;
    dv.setUint32(o, attrNameOffs[i]!, false);
    dv.setUint32(o + 4, attrs[i]!.unit, false);
    dv.setUint8(o + 8, attrs[i]!.type);
  }

  // Write rsxConstOffsetTable[]
  let coCur = coTableStart;
  for (const u of uniforms) {
    dv.setUint32(coCur, u.offsets.length, false);
    coCur += 4;
    for (const off of u.offsets) {
      dv.setUint32(coCur, off, false);
      coCur += 4;
    }
  }

  // Write rsxProgramConst[]
  for (let i = 0; i < uniforms.length; i++) {
    const o = constOff + i * CONST_SIZE;
    dv.setUint32(o, constNameOffs[i]!, false);
    dv.setUint32(o + 4, coTableOffsets[i]!, false);
    dv.setUint8(o + 8, uniforms[i]!.type);
    dv.setUint8(o + 9, 0); // is_internal
    dv.setUint8(o + 10, 1); // count
    dv.setUint8(o + 11, 0); // _pad0
    // values[4] default to 0.0f
  }

  // Write string table
  let strCur = constOff + uniforms.length * CONST_SIZE;
  for (const chunk of strChunks) {
    out.set(chunk, strCur);
    strCur += chunk.length;
  }

  // Write halfword-swapped 128-bit microcode
  for (let i = 0; i < slots.length; i++) {
    const s = slots[i]!;
    const o = ucodeOff + i * 16;
    dv.setUint32(o + 0, swapHalfwords(s.w0), false);
    dv.setUint32(o + 4, swapHalfwords(s.w1), false);
    dv.setUint32(o + 8, swapHalfwords(s.w2), false);
    dv.setUint32(o + 12, swapHalfwords(s.w3), false);
  }

  return {
    fpo: out,
    numInsn: slots.length,
    numRegs,
    numAttr: attrs.length,
    numConst: uniforms.length,
    fpControl,
    texcoords,
  };
}
