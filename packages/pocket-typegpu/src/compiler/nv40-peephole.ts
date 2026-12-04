/**
 * NV40 (PS3 RSX VP2.0 / FP2.0) Code-Density Peephole Optimizer.
 *
 * Performs sound, fixed-point basic-block & whole-program liveness optimizations:
 * 1. Exact 4-channel (x,y,z,w) register liveness over structured IF/ELSE/ENDIF & LOOP/ENDLOOP/BRK CFG
 * 2. Self-MOV elimination (`MOV R0, R0;`)
 * 3. Channel-aware Dead Store Elimination (DSE)
 * 4. Forward MOV copy propagation (preserving NV40's 1-const/input-per-instruction limit & scalar swizzles)
 * 5. Redundant scalar broadcast elimination (`OP Rn.x, ...; MOV Rn, Rn.xxxx;` when only .x/.xxxx is read)
 * 6. Basic-block Common Subexpression Elimination (CSE) with commutative canonicalization
 * 7. Backward write-coalescing + copy-rename (`OP Rtmp, ...; MOV Rdst, Rtmp; ... uses of Rtmp ...`)
 * 8. Non-adjacent MUL + ADD -> MAD instruction fusion within basic blocks
 * 9. Loop-Invariant Code Motion (LICM) for pure top-level loop expressions
 */

interface Operand {
  neg: boolean;
  abs: boolean;
  kind: 'reg' | 'const' | 'input' | 'output' | 'rc' | 'other';
  regNum: number;
  base: string;
  swizzle: string;
}

interface ParsedInstr {
  op: string;
  isControl: boolean;
  dst: Operand | null;
  dstMask: string; // '' (full xyzw), 'x', 'xy', 'xyz', 'xyzw', etc.
  srcs: Operand[];
  extraArgs: string[]; // e.g. ['texture[0]', '2D'] for TEX/TXL
  raw: string;
}

const CONTROL_OPS = new Set([
  'IF', 'ELSE', 'ENDIF', 'LOOP', 'ENDLOOP', 'BRK', 'KIL', 'REP', 'ENDREP', 'CAL', 'RET',
]);

const SCALAR_SRC_OPS = new Set(['SIN', 'COS', 'EX2', 'LG2', 'RCP', 'RSQ', 'POW']);
const REG_ONLY_SRC_OPS = new Set(['TEX', 'TXL', 'DDX', 'DDY']);
const COMPONENTWISE_OPS = new Set([
  'MOV', 'ADD', 'MUL', 'MAD', 'LRP', 'MAX', 'MIN', 'SLT', 'SGE', 'SEQ', 'SNE', 'FLR', 'FRC',
]);
const SAFE_OUTPUT_COALESCE_OPS = new Set([
  'MOV', 'ADD', 'MUL', 'MAD', 'LRP', 'MAX', 'MIN', 'FLR', 'FRC',
]);
const PURE_CSE_OPS = new Set([
  'MOV', 'ADD', 'MUL', 'MAD', 'LRP', 'MAX', 'MIN', 'DP3', 'DP4',
  'FLR', 'FRC', 'SLT', 'SGE', 'SEQ', 'SNE', 'SIN', 'COS', 'RCP', 'RSQ', 'EX2', 'LG2', 'POW',
]);
const COMMUTATIVE_OPS = new Set(['ADD', 'MUL', 'MAX', 'MIN', 'DP3', 'DP4', 'SEQ', 'SNE']);

const CH_IDX: Record<string, number> = { x: 0, y: 1, z: 2, w: 3 };

function pad4(sw: string): string {
  if (!sw) return 'xyzw';
  if (sw.length === 1) return sw + sw + sw + sw;
  if (sw.length === 2) return sw + sw[1] + sw[1];
  if (sw.length === 3) return sw + sw[2];
  return sw.slice(0, 4);
}

function isBroadcastSwizzle(sw: string): boolean {
  if (sw.length !== 4) return false;
  return sw[0] === sw[1] && sw[1] === sw[2] && sw[2] === sw[3];
}

function composeSwizzle(srcSw: string, useSw: string): string {
  if (!useSw) return srcSw;
  const base = pad4(srcSw);
  let out = '';
  for (let i = 0; i < useSw.length; i++) {
    const idx = CH_IDX[useSw[i]!];
    if (idx === undefined) return useSw;
    out += base[idx]!;
  }
  return out;
}

function parseOperand(raw: string): Operand {
  let s = raw.trim();
  let neg = false;
  let abs = false;
  if (s.startsWith('-')) {
    neg = true;
    s = s.slice(1).trim();
  }
  if (s.startsWith('|') && s.endsWith('|')) {
    abs = true;
    s = s.slice(1, -1).trim();
  }
  const dot = s.indexOf('.');
  const base = dot >= 0 ? s.slice(0, dot) : s;
  const swizzle = dot >= 0 ? s.slice(dot + 1) : '';

  if (/^R\d+$/.test(base)) {
    return { neg, abs, kind: 'reg', regNum: parseInt(base.slice(1), 10), base, swizzle };
  }
  if (base.startsWith('c[') || base.startsWith('__K')) {
    return { neg, abs, kind: 'const', regNum: -1, base, swizzle };
  }
  if (base.startsWith('f[') || base.startsWith('v[')) {
    return { neg, abs, kind: 'input', regNum: -1, base, swizzle };
  }
  if (base.startsWith('o[')) {
    return { neg, abs, kind: 'output', regNum: -1, base, swizzle };
  }
  if (base === 'RC') {
    return { neg, abs, kind: 'rc', regNum: -1, base, swizzle };
  }
  return { neg, abs, kind: 'other', regNum: -1, base, swizzle };
}

function formatOperand(op: Operand): string {
  let core = op.swizzle ? `${op.base}.${op.swizzle}` : op.base;
  if (op.abs) core = `|${core}|`;
  if (op.neg) core = `-${core}`;
  return core;
}

function parseLine(rawLine: string): ParsedInstr {
  const trimmed = rawLine.trim();
  const noSemi = trimmed.endsWith(';') ? trimmed.slice(0, -1).trim() : trimmed;
  const sp = noSemi.indexOf(' ');
  const op = sp >= 0 ? noSemi.slice(0, sp) : noSemi;

  if (CONTROL_OPS.has(op) || sp < 0) {
    return { op, isControl: true, dst: null, dstMask: '', srcs: [], extraArgs: [], raw: trimmed };
  }

  const rest = noSemi.slice(sp + 1);
  const parts = rest.split(',').map((p) => p.trim()).filter(Boolean);
  if (parts.length === 0) {
    return { op, isControl: true, dst: null, dstMask: '', srcs: [], extraArgs: [], raw: trimmed };
  }

  const dst = parseOperand(parts[0]!);
  const dstMask = dst.swizzle;
  dst.swizzle = '';

  if (op === 'TEX' || op === 'TXL') {
    const srcs = parts[1] ? [parseOperand(parts[1])] : [];
    const extraArgs = parts.slice(2);
    return { op, isControl: false, dst, dstMask, srcs, extraArgs, raw: trimmed };
  }

  const srcs = parts.slice(1).map(parseOperand);
  return { op, isControl: false, dst, dstMask, srcs, extraArgs: [], raw: trimmed };
}

function formatInstr(ins: ParsedInstr): string {
  if (ins.isControl || !ins.dst) return ins.raw;
  const dstStr = ins.dstMask ? `${ins.dst.base}.${ins.dstMask}` : ins.dst.base;
  const args = [dstStr, ...ins.srcs.map(formatOperand), ...ins.extraArgs];
  return `${ins.op} ${args.join(', ')};`;
}

function isFullMask(mask: string): boolean {
  return mask === '' || mask === 'xyzw';
}

function dstWriteChannelBits(mask: string): number {
  if (isFullMask(mask)) return 0b1111;
  let bits = 0;
  for (let i = 0; i < mask.length; i++) {
    const idx = CH_IDX[mask[i]!];
    if (idx !== undefined) bits |= 1 << idx;
  }
  return bits || 0b1111;
}

function srcReadChannelBits(ins: ParsedInstr, opnd: Operand): number {
  const sw = pad4(opnd.swizzle);
  let lanes = 0b1111;
  if (SCALAR_SRC_OPS.has(ins.op)) {
    lanes = 0b0001;
  } else if (ins.op === 'DP3') {
    lanes = 0b0111;
  } else if (ins.op === 'DP4') {
    lanes = 0b1111;
  } else if (ins.op === 'TEX') {
    const dim = ins.extraArgs[1];
    lanes = dim === '2D' ? 0b0011 : dim === '3D' || dim === 'CUBE' ? 0b0111 : 0b1111;
  } else if (ins.op === 'TXL') {
    lanes = 0b1111;
  } else if (COMPONENTWISE_OPS.has(ins.op) || ins.op === 'ADDC' || ins.op === 'DDX' || ins.op === 'DDY') {
    lanes = dstWriteChannelBits(ins.dstMask);
  }
  let readBits = 0;
  for (let lane = 0; lane < 4; lane++) {
    if ((lanes & (1 << lane)) !== 0) {
      const ch = CH_IDX[sw[lane]!];
      if (ch !== undefined) readBits |= 1 << ch;
    }
  }
  return readBits || 0b1111;
}

function isConstOrInput(op: Operand): boolean {
  return op.kind === 'const' || op.kind === 'input';
}

function countConstOrInput(srcs: Operand[]): number {
  let n = 0;
  for (const s of srcs) {
    if (isConstOrInput(s)) n++;
  }
  return n;
}

function regBit(r: number): number {
  return r >= 0 && r < 32 ? (1 << r) : 0;
}

interface ChannelLiveness {
  liveIn: [Int32Array, Int32Array, Int32Array, Int32Array];
  liveOut: [Int32Array, Int32Array, Int32Array, Int32Array];
}

function isRegChannelsDeadAt(
  liveOut: ChannelLiveness['liveOut'],
  idx: number,
  regNum: number,
  chBits = 0b1111,
): boolean {
  const bit = regBit(regNum);
  for (let ch = 0; ch < 4; ch++) {
    if ((chBits & (1 << ch)) !== 0 && (liveOut[ch]![idx]! & bit) !== 0) {
      return false;
    }
  }
  return true;
}

function regLiveAnyAt(liveArr: ChannelLiveness['liveIn'], idx: number): number {
  return liveArr[0]![idx]! | liveArr[1]![idx]! | liveArr[2]![idx]! | liveArr[3]![idx]!;
}

/**
 * Exact 4-channel (x,y,z,w) backward fixed-point register liveness across structured NV40 control flow.
 */
function computeChannelLiveness(instrs: ParsedInstr[]): ChannelLiveness {
  const n = instrs.length;
  const succ: number[][] = Array.from({ length: n }, () => []);

  const ifStack: { ifIdx: number; elseIdx: number }[] = [];
  const loopStack: number[] = [];
  const brkAt: { idx: number; loopIdx: number }[] = [];

  const ifElseMap = new Map<number, number>();
  const ifEndMap = new Map<number, number>();
  const elseEndMap = new Map<number, number>();
  const loopEndMap = new Map<number, number>();
  const endLoopStartMap = new Map<number, number>();

  for (let i = 0; i < n; i++) {
    const op = instrs[i]!.op;
    if (op === 'IF') {
      ifStack.push({ ifIdx: i, elseIdx: -1 });
    } else if (op === 'ELSE') {
      const top = ifStack[ifStack.length - 1];
      if (top) {
        top.elseIdx = i;
        ifElseMap.set(top.ifIdx, i);
      }
    } else if (op === 'ENDIF') {
      const top = ifStack.pop();
      if (top) {
        ifEndMap.set(top.ifIdx, i);
        if (top.elseIdx >= 0) elseEndMap.set(top.elseIdx, i);
      }
    } else if (op === 'LOOP' || op === 'REP') {
      loopStack.push(i);
    } else if (op === 'ENDLOOP' || op === 'ENDREP') {
      const start = loopStack.pop();
      if (start !== undefined) {
        loopEndMap.set(start, i);
        endLoopStartMap.set(i, start);
      }
    } else if (op === 'BRK') {
      const curLoop = loopStack[loopStack.length - 1];
      if (curLoop !== undefined) brkAt.push({ idx: i, loopIdx: curLoop });
    }
  }

  const brkTarget = new Map<number, number>();
  for (const b of brkAt) {
    const endIdx = loopEndMap.get(b.loopIdx);
    if (endIdx !== undefined) brkTarget.set(b.idx, endIdx + 1);
  }

  for (let i = 0; i < n; i++) {
    const op = instrs[i]!.op;
    if (op === 'IF') {
      if (i + 1 < n) succ[i]!.push(i + 1);
      const elseIdx = ifElseMap.get(i);
      const endIdx = ifEndMap.get(i);
      if (elseIdx !== undefined && elseIdx + 1 < n) succ[i]!.push(elseIdx + 1);
      else if (endIdx !== undefined && endIdx + 1 < n) succ[i]!.push(endIdx + 1);
    } else if (op === 'ELSE') {
      if (i + 1 < n) succ[i]!.push(i + 1);
    } else if (op === 'LOOP' || op === 'REP') {
      if (i + 1 < n) succ[i]!.push(i + 1);
      const endIdx = loopEndMap.get(i);
      if (endIdx !== undefined && endIdx + 1 < n) succ[i]!.push(endIdx + 1);
    } else if (op === 'ENDLOOP' || op === 'ENDREP') {
      const start = endLoopStartMap.get(i);
      if (start !== undefined && start + 1 < n) succ[i]!.push(start + 1);
      if (i + 1 < n) succ[i]!.push(i + 1);
    } else if (op === 'BRK') {
      const tgt = brkTarget.get(i);
      if (tgt !== undefined && tgt < n) succ[i]!.push(tgt);
      else if (i + 1 < n) succ[i]!.push(i + 1);
    } else if (op === 'KIL') {
      if (i + 1 < n) succ[i]!.push(i + 1);
    } else {
      if (i + 1 < n && instrs[i + 1]!.op === 'ELSE') {
        const endIdx = elseEndMap.get(i + 1);
        if (endIdx !== undefined) succ[i]!.push(endIdx);
        else if (i + 1 < n) succ[i]!.push(i + 1);
      } else if (i + 1 < n) {
        succ[i]!.push(i + 1);
      }
    }
  }

  const use: [Int32Array, Int32Array, Int32Array, Int32Array] = [
    new Int32Array(n), new Int32Array(n), new Int32Array(n), new Int32Array(n),
  ];
  const def: [Int32Array, Int32Array, Int32Array, Int32Array] = [
    new Int32Array(n), new Int32Array(n), new Int32Array(n), new Int32Array(n),
  ];

  for (let i = 0; i < n; i++) {
    const ins = instrs[i]!;
    for (const s of ins.srcs) {
      if (s.kind === 'reg') {
        const bit = regBit(s.regNum);
        const rch = srcReadChannelBits(ins, s);
        for (let ch = 0; ch < 4; ch++) {
          if ((rch & (1 << ch)) !== 0) use[ch]![i] |= bit;
        }
      }
    }
    if (!ins.isControl && ins.dst && ins.dst.kind === 'reg') {
      const bit = regBit(ins.dst.regNum);
      const wch = dstWriteChannelBits(ins.dstMask);
      for (let ch = 0; ch < 4; ch++) {
        if ((wch & (1 << ch)) !== 0) def[ch]![i] |= bit;
      }
    }
  }

  const liveIn: [Int32Array, Int32Array, Int32Array, Int32Array] = [
    new Int32Array(n), new Int32Array(n), new Int32Array(n), new Int32Array(n),
  ];
  const liveOut: [Int32Array, Int32Array, Int32Array, Int32Array] = [
    new Int32Array(n), new Int32Array(n), new Int32Array(n), new Int32Array(n),
  ];

  let changed = true;
  let guard = 0;
  while (changed && guard++ < 64) {
    changed = false;
    for (let i = n - 1; i >= 0; i--) {
      const sList = succ[i]!;
      for (let ch = 0; ch < 4; ch++) {
        let out = 0;
        for (let si = 0; si < sList.length; si++) {
          out |= liveIn[ch]![sList[si]!]!;
        }
        const inVal = use[ch]![i]! | (out & ~def[ch]![i]!);
        if (out !== liveOut[ch]![i] || inVal !== liveIn[ch]![i]) {
          liveOut[ch]![i] = out;
          liveIn[ch]![i] = inVal;
          changed = true;
        }
      }
    }
  }

  return { liveIn, liveOut };
}

function trySubstituteOperand(
  useOp: Operand,
  movSrc: Operand,
  targetIns: ParsedInstr,
  srcIdx: number,
): Operand | null {
  if (REG_ONLY_SRC_OPS.has(targetIns.op) && movSrc.kind !== 'reg') {
    return null;
  }
  if (REG_ONLY_SRC_OPS.has(targetIns.op) && (movSrc.neg || movSrc.abs)) {
    return null;
  }
  if (isConstOrInput(movSrc)) {
    for (let k = 0; k < targetIns.srcs.length; k++) {
      if (k !== srcIdx && isConstOrInput(targetIns.srcs[k]!)) {
        return null;
      }
    }
  }
  if (SCALAR_SRC_OPS.has(targetIns.op) && movSrc.kind === 'input') {
    return null;
  }

  let neg = false;
  let abs = false;
  if (useOp.abs) {
    neg = useOp.neg;
    abs = true;
  } else if (movSrc.abs) {
    neg = useOp.neg !== movSrc.neg;
    abs = true;
  } else {
    neg = useOp.neg !== movSrc.neg;
    abs = false;
  }
  if (neg && abs) return null;

  let swizzle = composeSwizzle(movSrc.swizzle, useOp.swizzle);
  if (SCALAR_SRC_OPS.has(targetIns.op) && swizzle.length !== 1) {
    swizzle = pad4(swizzle)[0]!;
  }

  return {
    neg,
    abs,
    kind: movSrc.kind,
    regNum: movSrc.regNum,
    base: movSrc.base,
    swizzle,
  };
}

function canonicalCseKey(ins: ParsedInstr): string | null {
  if (ins.isControl || !PURE_CSE_OPS.has(ins.op) || !ins.dst || ins.dst.kind !== 'reg') {
    return null;
  }
  if (!isFullMask(ins.dstMask) && ins.dstMask !== 'x') {
    return null;
  }
  const maskKey = isFullMask(ins.dstMask) ? 'full' : ins.dstMask;
  const sStrs = ins.srcs.map(formatOperand);
  if (COMMUTATIVE_OPS.has(ins.op) && sStrs.length === 2 && sStrs[0]! > sStrs[1]!) {
    const tmp = sStrs[0]!;
    sStrs[0] = sStrs[1]!;
    sStrs[1] = tmp;
  } else if (ins.op === 'MAD' && sStrs.length === 3 && sStrs[0]! > sStrs[1]!) {
    const tmp = sStrs[0]!;
    sStrs[0] = sStrs[1]!;
    sStrs[1] = tmp;
  }
  return `${ins.op}|${maskKey}|${sStrs.join(',')}`;
}

/**
 * Basic-block Common Subexpression Elimination (CSE).
 * Replaces duplicate pure ALU / constant-load computations within the same basic block
 * with a cheap `MOV Rdst, Rprev;` (which copy-propagation + DSE then remove).
 */
function runBasicBlockCse(instrs: ParsedInstr[]): boolean {
  let changed = false;
  interface CseEntry {
    reg: number;
    mask: string;
    srcRegMask: number;
  }
  const table = new Map<string, CseEntry>();

  const invalidateReg = (r: number) => {
    const bit = regBit(r);
    for (const [k, entry] of table) {
      if (entry.reg === r || (entry.srcRegMask & bit) !== 0) {
        table.delete(k);
      }
    }
  };

  for (let i = 0; i < instrs.length; i++) {
    const ins = instrs[i]!;
    if (ins.isControl || ins.op === 'ADDC') {
      table.clear();
      continue;
    }

    const key = canonicalCseKey(ins);
    if (key && ins.dst && ins.dst.kind === 'reg') {
      const dstReg = ins.dst.regNum;
      const existing = table.get(key);
      if (existing && existing.reg !== dstReg && existing.mask === ins.dstMask) {
        // Avoid replacing a plain reg-to-reg MOV with another reg-to-reg MOV
        const alreadyRegMov =
          ins.op === 'MOV' &&
          ins.srcs.length === 1 &&
          ins.srcs[0]!.kind === 'reg' &&
          !ins.srcs[0]!.neg &&
          !ins.srcs[0]!.abs &&
          (ins.srcs[0]!.swizzle === '' || ins.srcs[0]!.swizzle === 'xyzw');
        if (!alreadyRegMov) {
          const sw = ins.dstMask === 'x' ? 'x' : '';
          ins.op = 'MOV';
          ins.srcs = [{
            neg: false,
            abs: false,
            kind: 'reg',
            regNum: existing.reg,
            base: `R${existing.reg}`,
            swizzle: sw,
          }];
          ins.extraArgs = [];
          invalidateReg(dstReg);
          changed = true;
          continue;
        }
      }
    }

    // Invalidate entries clobbered by this instruction's destination
    if (ins.dst && ins.dst.kind === 'reg') {
      const dstReg = ins.dst.regNum;
      let srcMask = 0;
      for (const s of ins.srcs) {
        if (s.kind === 'reg') srcMask |= regBit(s.regNum);
      }
      invalidateReg(dstReg);
      if (key && (srcMask & regBit(dstReg)) === 0) {
        // Only record non-trivial reg MOVs or const/input MOVs or ALU ops
        const isPlainRegMov =
          ins.op === 'MOV' &&
          ins.srcs.length === 1 &&
          ins.srcs[0]!.kind === 'reg' &&
          !ins.srcs[0]!.neg &&
          !ins.srcs[0]!.abs &&
          (ins.srcs[0]!.swizzle === '' || ins.srcs[0]!.swizzle === 'xyzw');
        if (!isPlainRegMov) {
          table.set(key, { reg: dstReg, mask: ins.dstMask, srcRegMask: srcMask });
        }
      }
    }
  }

  return changed;
}

/**
 * Sound Loop-Invariant Code Motion (LICM) for pure top-level instructions in NV40 LOOP blocks.
 */
function runLoopInvariantCodeMotion(instrs: ParsedInstr[]): { instrs: ParsedInstr[]; changed: boolean } {
  const { liveIn, liveOut } = computeChannelLiveness(instrs);
  const loopPairs: { start: number; end: number }[] = [];
  const stack: number[] = [];
  for (let i = 0; i < instrs.length; i++) {
    const op = instrs[i]!.op;
    if (op === 'LOOP' || op === 'REP') stack.push(i);
    else if (op === 'ENDLOOP' || op === 'ENDREP') {
      const s = stack.pop();
      if (s !== undefined) loopPairs.push({ start: s, end: i });
    }
  }
  if (loopPairs.length === 0) return { instrs, changed: false };

  // Process innermost loops first (smallest span)
  loopPairs.sort((a, b) => (a.end - a.start) - (b.end - b.start));

  for (const lp of loopPairs) {
    let writtenMask = 0;
    const writeCount = new Int32Array(32);
    for (let k = lp.start + 1; k < lp.end; k++) {
      const ins = instrs[k]!;
      if (!ins.isControl && ins.dst && ins.dst.kind === 'reg') {
        const r = ins.dst.regNum;
        if (r >= 0 && r < 32) {
          writtenMask |= regBit(r);
          writeCount[r]++;
        }
      }
    }

    const liveInLoop = regLiveAnyAt(liveIn, lp.start);
    const liveOutEnd = regLiveAnyAt(liveOut, lp.end);

    let depth = 0;
    let readBeforeHere = 0;
    const toHoist: number[] = [];
    const hoistedMask = new Set<number>();

    for (let k = lp.start + 1; k < lp.end; k++) {
      const ins = instrs[k]!;
      if (ins.op === 'IF' || ins.op === 'LOOP' || ins.op === 'REP') {
        depth++;
      } else if (ins.op === 'ENDIF' || ins.op === 'ENDLOOP' || ins.op === 'ENDREP') {
        if (depth > 0) depth--;
      } else if (
        depth === 0 &&
        !ins.isControl &&
        ins.op !== 'ADDC' &&
        !REG_ONLY_SRC_OPS.has(ins.op) &&
        ins.dst &&
        ins.dst.kind === 'reg' &&
        isFullMask(ins.dstMask)
      ) {
        const r = ins.dst.regNum;
        const rBit = regBit(r);
        let srcsInvariant = true;
        for (const s of ins.srcs) {
          if (s.kind === 'reg') {
            if ((writtenMask & regBit(s.regNum)) !== 0 && !hoistedMask.has(s.regNum)) {
              srcsInvariant = false;
              break;
            }
          }
        }
        if (
          srcsInvariant &&
          r >= 0 &&
          r < 32 &&
          writeCount[r] === 1 &&
          (liveInLoop & rBit) === 0 &&
          (liveOutEnd & rBit) === 0 &&
          (readBeforeHere & rBit) === 0
        ) {
          toHoist.push(k);
          hoistedMask.add(r);
          continue;
        }
      }

      for (const s of ins.srcs) {
        if (s.kind === 'reg') readBeforeHere |= regBit(s.regNum);
      }
    }

    if (toHoist.length > 0) {
      const hoistSet = new Set(toHoist);
      const hoisted = toHoist.map((idx) => instrs[idx]!);
      const next: ParsedInstr[] = [];
      for (let i = 0; i < instrs.length; i++) {
        if (i === lp.start) {
          next.push(...hoisted);
        }
        if (!hoistSet.has(i)) {
          next.push(instrs[i]!);
        }
      }
      return { instrs: next, changed: true };
    }
  }

  return { instrs, changed: false };
}

/**
 * Run iterative NV40 peephole & code-density optimization passes on emitted assembly instructions.
 */
export function optimizeNv40Instructions(
  rawLines: string[],
  stage: 'vertex' | 'fragment',
): string[] {
  let instrs = rawLines.map(parseLine);

  for (let pass = 0; pass < 14; pass++) {
    let changed = false;

    // 1. Remove trivial self-MOVs: `MOV Rn, Rn;`
    const afterSelf: ParsedInstr[] = [];
    for (const ins of instrs) {
      if (
        ins.op === 'MOV' &&
        ins.dst &&
        ins.dst.kind === 'reg' &&
        ins.srcs.length === 1 &&
        ins.srcs[0]!.kind === 'reg' &&
        ins.srcs[0]!.regNum === ins.dst.regNum &&
        !ins.srcs[0]!.neg &&
        !ins.srcs[0]!.abs &&
        isFullMask(ins.dstMask) &&
        (ins.srcs[0]!.swizzle === '' || ins.srcs[0]!.swizzle === 'xyzw')
      ) {
        changed = true;
        continue;
      }
      afterSelf.push(ins);
    }
    instrs = afterSelf;

    // Compute exact 4-channel liveness for this pass
    const { liveOut } = computeChannelLiveness(instrs);

    // 2. Channel-aware Dead Store Elimination (DSE)
    const afterDse: ParsedInstr[] = [];
    for (let i = 0; i < instrs.length; i++) {
      const ins = instrs[i]!;
      if (
        !ins.isControl &&
        ins.op !== 'ADDC' &&
        ins.dst &&
        ins.dst.kind === 'reg' &&
        isRegChannelsDeadAt(liveOut, i, ins.dst.regNum, dstWriteChannelBits(ins.dstMask))
      ) {
        changed = true;
        continue;
      }
      afterDse.push(ins);
    }
    if (afterDse.length !== instrs.length) {
      instrs = afterDse;
      continue;
    }

    // 3. Forward MOV Copy Propagation within basic blocks
    for (let i = 0; i < instrs.length; i++) {
      const ins = instrs[i]!;
      if (
        ins.op !== 'MOV' ||
        !ins.dst ||
        ins.dst.kind !== 'reg' ||
        !isFullMask(ins.dstMask) ||
        ins.srcs.length !== 1
      ) {
        continue;
      }
      const dstReg = ins.dst.regNum;
      const src = ins.srcs[0]!;
      if (src.kind !== 'reg' && src.kind !== 'const' && src.kind !== 'input') continue;
      if (src.kind === 'reg' && src.regNum === dstReg) continue;

      for (let j = i + 1; j < instrs.length; j++) {
        const next = instrs[j]!;
        if (next.isControl) break;

        for (let k = 0; k < next.srcs.length; k++) {
          const opnd = next.srcs[k]!;
          if (opnd.kind === 'reg' && opnd.regNum === dstReg) {
            const sub = trySubstituteOperand(opnd, src, next, k);
            if (sub) {
              next.srcs[k] = sub;
              changed = true;
            }
          }
        }

        if (next.dst && next.dst.kind === 'reg') {
          if (next.dst.regNum === dstReg) break;
          if (src.kind === 'reg' && next.dst.regNum === src.regNum) break;
        }
      }
    }

    // 4. Scalar Broadcast Elimination: `OP Rn.x, ...; MOV Rn, Rn.xxxx;`
    const deadBroadcast = new Set<number>();
    for (let i = 0; i + 1 < instrs.length; i++) {
      const prod = instrs[i]!;
      const bcast = instrs[i + 1]!;
      if (
        prod.isControl ||
        bcast.op !== 'MOV' ||
        !prod.dst ||
        prod.dst.kind !== 'reg' ||
        prod.dstMask !== 'x' ||
        !bcast.dst ||
        bcast.dst.kind !== 'reg' ||
        bcast.dst.regNum !== prod.dst.regNum ||
        !isFullMask(bcast.dstMask) ||
        bcast.srcs.length !== 1 ||
        bcast.srcs[0]!.kind !== 'reg' ||
        bcast.srcs[0]!.regNum !== prod.dst.regNum ||
        bcast.srcs[0]!.swizzle !== 'xxxx' ||
        bcast.srcs[0]!.neg ||
        bcast.srcs[0]!.abs
      ) {
        continue;
      }

      const r = prod.dst.regNum;
      // With 4-channel liveness, if only .x is ever live after bcast, bcast is dead for .yzw!
      if (isRegChannelsDeadAt(liveOut, i + 1, r, 0b1110)) {
        deadBroadcast.add(i + 1);
        changed = true;
      }
    }
    if (deadBroadcast.size > 0) {
      instrs = instrs.filter((_, idx) => !deadBroadcast.has(idx));
      continue;
    }

    // 5. Backward Write-Coalescing + Copy-Rename
    const { liveOut: lo2 } = computeChannelLiveness(instrs);
    const removed = new Set<number>();

    for (let i = 0; i + 1 < instrs.length; i++) {
      if (removed.has(i)) continue;
      const a = instrs[i]!;
      const b = instrs[i + 1]!;
      if (a.isControl || b.isControl) continue;
      if (a.op === 'ADDC') continue;
      if (!a.dst || a.dst.kind !== 'reg') continue;

      const tmpReg = a.dst.regNum;
      const tmpChs = dstWriteChannelBits(a.dstMask);
      const tmpDeadAfterB = isRegChannelsDeadAt(lo2, i + 1, tmpReg, tmpChs);

      if (
        b.op === 'MOV' &&
        b.dst &&
        b.srcs.length === 1 &&
        b.srcs[0]!.kind === 'reg' &&
        b.srcs[0]!.regNum === tmpReg &&
        !b.srcs[0]!.neg &&
        !b.srcs[0]!.abs
      ) {
        const srcSw = b.srcs[0]!.swizzle;

        // 5a. Adjacent dead-temp full-register coalesce: `OP Rtmp, ...; MOV Rdst, Rtmp;`
        if (
          tmpDeadAfterB &&
          isFullMask(a.dstMask) &&
          isFullMask(b.dstMask) &&
          (srcSw === '' || srcSw === 'xyzw') &&
          (b.dst.kind === 'reg' ||
            (b.dst.kind === 'output' && stage === 'fragment' && SAFE_OUTPUT_COALESCE_OPS.has(a.op)))
        ) {
          a.dst = { ...b.dst };
          a.dstMask = b.dstMask;
          removed.add(i + 1);
          changed = true;
          continue;
        }

        // 5b. Adjacent dead-temp single-component coalesce: `OP Rtmp[.x], ...; MOV Rdst.<ch>, Rtmp.x;`
        if (
          tmpDeadAfterB &&
          b.dst.kind === 'reg' &&
          b.dstMask.length === 1 &&
          (srcSw === 'x' || srcSw === 'xxxx')
        ) {
          const ch = b.dstMask;
          const scalarProd = SCALAR_SRC_OPS.has(a.op) && a.dstMask === 'x';
          const compProd =
            COMPONENTWISE_OPS.has(a.op) &&
            (isFullMask(a.dstMask) || a.dstMask === 'x') &&
            (ch === 'x' || a.srcs.every((s) => isBroadcastSwizzle(s.swizzle)));
          if (scalarProd || compProd) {
            a.dst = { ...b.dst };
            a.dstMask = ch;
            removed.add(i + 1);
            changed = true;
            continue;
          }
        }

        // 5c. Copy-Rename Coalescing when Rtmp is briefly reused after `MOV Rdst, Rtmp`
        // Example: `ADD R3, R0.xxxx, R7.xxxx; MOV R0, R3; SLT R4, c[10].wwww, R3.xxxx;`
        //       -> `ADD R0, R0.xxxx, R7.xxxx; SLT R4, c[10].wwww, R0.xxxx;`
        if (
          !tmpDeadAfterB &&
          isFullMask(a.dstMask) &&
          isFullMask(b.dstMask) &&
          b.dst.kind === 'reg' &&
          b.dst.regNum !== tmpReg &&
          (srcSw === '' || srcSw === 'xyzw')
        ) {
          const dstReg = b.dst.regNum;
          let endIdx = -1;
          for (let j = i + 2; j < instrs.length; j++) {
            const cur = instrs[j]!;
            if (cur.isControl) break;
            // Cannot rename tmpReg -> dstReg across a partial write to tmpReg
            if (cur.dst && cur.dst.kind === 'reg' && cur.dst.regNum === tmpReg && !isFullMask(cur.dstMask)) {
              break;
            }
            if (isRegChannelsDeadAt(lo2, j, tmpReg, 0b1111)) {
              endIdx = j;
              break;
            }
            // If tmpReg is fully overwritten at j, j's sources are the last possible reads of old tmpReg
            if (cur.dst && cur.dst.kind === 'reg' && cur.dst.regNum === tmpReg && isFullMask(cur.dstMask)) {
              endIdx = j;
              break;
            }
            // Cannot continue past a write to dstReg
            if (cur.dst && cur.dst.kind === 'reg' && cur.dst.regNum === dstReg) {
              break;
            }
          }
          if (endIdx >= i + 2) {
            // Double check dstReg wasn't modified strictly before endIdx
            let ok = true;
            for (let j = i + 2; j < endIdx; j++) {
              const cur = instrs[j]!;
              if (cur.dst && cur.dst.kind === 'reg' && cur.dst.regNum === dstReg) {
                ok = false;
                break;
              }
            }
            if (ok) {
              a.dst = { ...b.dst };
              a.dstMask = b.dstMask;
              for (let j = i + 2; j <= endIdx; j++) {
                const cur = instrs[j]!;
                for (let k = 0; k < cur.srcs.length; k++) {
                  const s = cur.srcs[k]!;
                  if (s.kind === 'reg' && s.regNum === tmpReg) {
                    cur.srcs[k] = { ...s, regNum: dstReg, base: `R${dstReg}` };
                  }
                }
              }
              removed.add(i + 1);
              changed = true;
              continue;
            }
          }
        }
      }
    }

    if (removed.size > 0) {
      instrs = instrs.filter((_, idx) => !removed.has(idx));
      continue;
    }

    // 6. Non-adjacent MUL + ADD -> MAD Fusion within basic blocks
    const { liveOut: lo3 } = computeChannelLiveness(instrs);
    const mulRemoved = new Set<number>();
    const fusedTargets = new Set<number>();

    for (let i = 0; i < instrs.length; i++) {
      if (mulRemoved.has(i) || fusedTargets.has(i)) continue;
      const a = instrs[i]!;
      if (
        a.isControl ||
        a.op !== 'MUL' ||
        !isFullMask(a.dstMask) ||
        a.srcs.length !== 2 ||
        !a.dst ||
        a.dst.kind !== 'reg'
      ) {
        continue;
      }

      const tmpReg = a.dst.regNum;
      let aSrcMask = 0;
      for (const s of a.srcs) {
        if (s.kind === 'reg') aSrcMask |= regBit(s.regNum);
      }

      for (let j = i + 1; j < instrs.length; j++) {
        const b = instrs[j]!;
        if (b.isControl) break;
        if (fusedTargets.has(j)) break;

        let usesTmp = false;
        for (const s of b.srcs) {
          if (s.kind === 'reg' && s.regNum === tmpReg) {
            usesTmp = true;
            break;
          }
        }

        if (usesTmp) {
          if (
            b.op === 'ADD' &&
            b.srcs.length === 2 &&
            b.dst &&
            (b.dst.kind === 'reg' || (b.dst.kind === 'output' && stage === 'fragment')) &&
            isRegChannelsDeadAt(lo3, j, tmpReg, 0b1111)
          ) {
            const b0 = b.srcs[0]!;
            const b1 = b.srcs[1]!;
            const allAIsBroadcast = a.srcs.every((s) => isBroadcastSwizzle(s.swizzle));
            const matchesTmp = (op: Operand) =>
              op.kind === 'reg' &&
              op.regNum === tmpReg &&
              !op.abs &&
              (op.swizzle === '' ||
                op.swizzle === 'xyzw' ||
                (op.swizzle === 'xxxx' && (allAIsBroadcast || b.dstMask === 'x')));

            let mulSide = -1;
            let other: Operand | null = null;
            let negMul = false;

            if (matchesTmp(b0) && !(b1.kind === 'reg' && b1.regNum === tmpReg)) {
              mulSide = 0;
              other = b1;
              negMul = b0.neg;
            } else if (matchesTmp(b1) && !(b0.kind === 'reg' && b0.regNum === tmpReg)) {
              mulSide = 1;
              other = b0;
              negMul = b1.neg;
            }

            if (mulSide >= 0 && other) {
              const s0 = { ...a.srcs[0]! };
              const s1 = { ...a.srcs[1]! };
              const s2 = { ...other };
              let ok = true;
              if (negMul) {
                if (!s0.abs) s0.neg = !s0.neg;
                else if (!s1.abs) s1.neg = !s1.neg;
                else ok = false;
              }
              if (ok && countConstOrInput([s0, s1, s2]) <= 1) {
                b.op = 'MAD';
                b.srcs = [s0, s1, s2];
                mulRemoved.add(i);
                fusedTargets.add(j);
                changed = true;
              }
            }
          }
          break; // tmpReg was read; stop scanning
        }

        // Stop if intermediate instruction clobbers tmpReg or any source of MUL
        if (b.dst && b.dst.kind === 'reg') {
          if (b.dst.regNum === tmpReg) break;
          if ((aSrcMask & regBit(b.dst.regNum)) !== 0) break;
        }
      }
    }

    if (mulRemoved.size > 0) {
      instrs = instrs.filter((_, idx) => !mulRemoved.has(idx));
      continue;
    }

    // 7. Basic-block CSE
    if (runBasicBlockCse(instrs)) {
      changed = true;
      continue;
    }

    // 8. Loop-Invariant Code Motion (LICM)
    const licm = runLoopInvariantCodeMotion(instrs);
    if (licm.changed) {
      instrs = licm.instrs;
      changed = true;
      continue;
    }

    if (!changed) break;
  }

  return instrs.map(formatInstr);
}
