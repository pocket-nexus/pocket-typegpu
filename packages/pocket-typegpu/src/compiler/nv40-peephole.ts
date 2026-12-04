/**
 * NV40 (PS3 RSX VP2.0 / FP2.0) Peephole Optimizer.
 *
 * Performs sound, fixed-point basic-block & whole-program liveness optimizations:
 * 1. Exact 32-bit register liveness analysis over structured IF/ELSE/ENDIF & LOOP/ENDLOOP/BRK CFG
 * 2. Self-MOV elimination (`MOV R0, R0;`)
 * 3. Forward MOV copy propagation (preserving NV40's 1-const/input-per-instruction limit & scalar swizzles)
 * 4. Redundant scalar broadcast elimination (`OP Rn.x, ...; MOV Rn, Rn.xxxx;` when only .x/.xxxx is read)
 * 5. Backward write-coalescing (`OP Rtmp, ...; MOV Rdst, Rtmp;` when Rtmp is dead)
 * 6. MUL + ADD -> MAD instruction fusion
 * 7. Dead store elimination (DSE)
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
  const idxMap: Record<string, number> = { x: 0, y: 1, z: 2, w: 3 };
  let out = '';
  for (let i = 0; i < useSw.length; i++) {
    const idx = idxMap[useSw[i]!];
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

/**
 * Exact backward fixed-point register liveness across structured NV40 control flow.
 */
function computeLiveness(instrs: ParsedInstr[]): { liveIn: Int32Array; liveOut: Int32Array } {
  const n = instrs.length;
  const succ: number[][] = Array.from({ length: n }, () => []);

  // Match IF/ELSE/ENDIF and LOOP/ENDLOOP blocks
  const ifStack: { ifIdx: number; elseIdx: number }[] = [];
  const loopStack: number[] = [];
  const brkAt: { idx: number; loopIdx: number }[] = [];

  const ifElseMap = new Map<number, number>(); // ifIdx -> elseIdx
  const ifEndMap = new Map<number, number>(); // ifIdx -> endifIdx
  const elseEndMap = new Map<number, number>(); // elseIdx -> endifIdx
  const loopEndMap = new Map<number, number>(); // loopIdx -> endloopIdx
  const endLoopStartMap = new Map<number, number>(); // endloopIdx -> loopIdx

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
      // Discards fragment; conservatively still falls through or terminates
      if (i + 1 < n) succ[i]!.push(i + 1);
    } else {
      // If next instruction is ELSE, jump over ELSE body to ENDIF!
      if (i + 1 < n && instrs[i + 1]!.op === 'ELSE') {
        const endIdx = elseEndMap.get(i + 1);
        if (endIdx !== undefined) succ[i]!.push(endIdx);
        else if (i + 1 < n) succ[i]!.push(i + 1);
      } else if (i + 1 < n) {
        succ[i]!.push(i + 1);
      }
    }
  }

  const use = new Int32Array(n);
  const defFull = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const ins = instrs[i]!;
    let u = 0;
    for (const s of ins.srcs) {
      if (s.kind === 'reg') u |= regBit(s.regNum);
    }
    use[i] = u;
    if (!ins.isControl && ins.dst && ins.dst.kind === 'reg' && isFullMask(ins.dstMask)) {
      defFull[i] = regBit(ins.dst.regNum);
    }
  }

  const liveIn = new Int32Array(n);
  const liveOut = new Int32Array(n);

  let changed = true;
  let guard = 0;
  while (changed && guard++ < 64) {
    changed = false;
    for (let i = n - 1; i >= 0; i--) {
      let out = 0;
      for (const s of succ[i]!) {
        out |= liveIn[s]!;
      }
      const inVal = use[i]! | (out & ~defFull[i]!);
      if (out !== liveOut[i] || inVal !== liveIn[i]) {
        liveOut[i] = out;
        liveIn[i] = inVal;
        changed = true;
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
  // Never propagate const/input into TEX/TXL/DDX/DDY
  if (REG_ONLY_SRC_OPS.has(targetIns.op) && movSrc.kind !== 'reg') {
    return null;
  }
  // Never propagate neg/abs into TEX/TXL/DDX/DDY
  if (REG_ONLY_SRC_OPS.has(targetIns.op) && (movSrc.neg || movSrc.abs)) {
    return null;
  }
  // Respect NV40 1-const/input-per-instruction rule
  if (isConstOrInput(movSrc)) {
    for (let k = 0; k < targetIns.srcs.length; k++) {
      if (k !== srcIdx && isConstOrInput(targetIns.srcs[k]!)) {
        return null;
      }
    }
  }
  // Never propagate input (f[...] / v[...]) into scalar transcendental ops (SIN/COS/POW/RCP/RSQ/EX2/LG2)
  if (SCALAR_SRC_OPS.has(targetIns.op) && movSrc.kind === 'input') {
    return null;
  }

  // Compose modifiers safely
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
  // Conservatively avoid emitting `-|...|`
  if (neg && abs) return null;

  // Compose swizzles, preserving 1-char scalar swizzle on scalar ops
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

/**
 * Run iterative NV40 peephole optimization passes on emitted assembly instructions.
 */
export function optimizeNv40Instructions(
  rawLines: string[],
  stage: 'vertex' | 'fragment',
): string[] {
  let instrs = rawLines.map(parseLine);

  for (let pass = 0; pass < 8; pass++) {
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

    // Compute exact liveness for this pass
    const { liveOut } = computeLiveness(instrs);

    // 2. Dead Store Elimination (DSE)
    const afterDse: ParsedInstr[] = [];
    for (let i = 0; i < instrs.length; i++) {
      const ins = instrs[i]!;
      if (
        !ins.isControl &&
        ins.op !== 'ADDC' &&
        ins.dst &&
        ins.dst.kind === 'reg' &&
        (liveOut[i]! & regBit(ins.dst.regNum)) === 0
      ) {
        changed = true;
        continue;
      }
      afterDse.push(ins);
    }
    if (afterDse.length !== instrs.length) {
      instrs = afterDse;
      continue; // Recompute liveness immediately after DSE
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

        // Try substituting dstReg in next's sources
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

        // Stop if next writes dstReg or src's register
        if (next.dst && next.dst.kind === 'reg') {
          if (next.dst.regNum === dstReg) break;
          if (src.kind === 'reg' && next.dst.regNum === src.regNum) break;
        }
      }
    }

    // 4. Scalar Broadcast Elimination: `OP Rn.x, ...; MOV Rn, Rn.xxxx;`
    // If all subsequent reads of Rn in this block only read `.x` or `.xxxx` and Rn is overwritten
    // (or dead at block exit), the broadcast MOV is completely redundant!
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
      let canDelete = true;
      let killedInBlock = false;
      let lastIdx = i + 1;
      for (let j = i + 2; j < instrs.length; j++) {
        const cur = instrs[j]!;
        if (cur.isControl) break;
        lastIdx = j;
        for (const s of cur.srcs) {
          if (s.kind === 'reg' && s.regNum === r) {
            if (s.swizzle !== 'x' && s.swizzle !== 'xxxx') {
              canDelete = false;
              break;
            }
          }
        }
        if (!canDelete) break;
        if (cur.dst && cur.dst.kind === 'reg' && cur.dst.regNum === r && isFullMask(cur.dstMask)) {
          killedInBlock = true;
          break;
        }
      }
      if (canDelete && (killedInBlock || (liveOut[lastIdx]! & regBit(r)) === 0)) {
        deadBroadcast.add(i + 1);
        changed = true;
      }
    }
    if (deadBroadcast.size > 0) {
      instrs = instrs.filter((_, idx) => !deadBroadcast.has(idx));
      continue;
    }

    // 5. Backward Write-Coalescing & MUL+ADD -> MAD Fusion
    const { liveOut: lo2 } = computeLiveness(instrs);
    const removed = new Set<number>();

    for (let i = 0; i + 1 < instrs.length; i++) {
      if (removed.has(i)) continue;
      const a = instrs[i]!;
      const b = instrs[i + 1]!;
      if (a.isControl || b.isControl) continue;
      if (a.op === 'ADDC') continue;
      if (!a.dst || a.dst.kind !== 'reg') continue;

      const tmpReg = a.dst.regNum;
      const tmpDeadAfterB = (lo2[i + 1]! & regBit(tmpReg)) === 0;
      if (!tmpDeadAfterB) continue;

      // 5a. Producer -> MOV Rdst, Rtmp (full write)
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
        // Full-register coalesce: `OP Rtmp, ...; MOV Rdst, Rtmp;`
        if (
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

        // Single-component coalesce: `OP Rtmp[.x], ...; MOV Rdst.<ch>, Rtmp.x;`
        if (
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
      }

      // 5b. MUL + ADD -> MAD fusion
      if (
        a.op === 'MUL' &&
        b.op === 'ADD' &&
        isFullMask(a.dstMask) &&
        a.srcs.length === 2 &&
        b.srcs.length === 2 &&
        b.dst &&
        b.dst.kind === 'reg'
      ) {
        const b0 = b.srcs[0]!;
        const b1 = b.srcs[1]!;
        let mulSide = -1;
        let other: Operand | null = null;
        let negMul = false;

        const matchesTmp = (op: Operand) =>
          op.kind === 'reg' &&
          op.regNum === tmpReg &&
          !op.abs &&
          (op.swizzle === '' ||
            op.swizzle === 'xyzw' ||
            (op.swizzle === 'xxxx' && a.srcs.every((s) => isBroadcastSwizzle(s.swizzle))));

        if (matchesTmp(b0) && !matchesTmp(b1)) {
          mulSide = 0;
          other = b1;
          negMul = b0.neg;
        } else if (matchesTmp(b1) && !matchesTmp(b0)) {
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
            removed.add(i);
            changed = true;
            continue;
          }
        }
      }
    }

    if (removed.size > 0) {
      instrs = instrs.filter((_, idx) => !removed.has(idx));
    }

    if (!changed) break;
  }

  return instrs.map(formatInstr);
}
