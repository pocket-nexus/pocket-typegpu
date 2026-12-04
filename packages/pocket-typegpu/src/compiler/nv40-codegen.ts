/**
 * WGSL -> PlayStation 3 RSX NV40 (!!VP2.0 / !!FP2.0) Shader Compiler.
 *
 * Compiles typed WGSL AST directly into valid NV40 assembly accepted by PSL1GHT `cgcomp -a`,
 * with automatic function inlining, struct flattening, uniform float4 packing + reflection,
 * constant-pool deduplication, hardware LOOP/IF/ELSE/BRK control flow, and register reuse.
 */

import type {
  ConstDecl,
  Expr,
  FnDecl,
  GlobalVarDecl,
  Stmt,
  StructDecl,
  WgslModule,
  WgslType,
} from './wgsl-ast.ts';
import { isMat, isScalar, isVec } from './wgsl-ast.ts';
import { optimizeNv40Instructions } from './nv40-peephole.ts';

export interface UniformFieldBinding {
  /** Uniform global name (e.g. "params" or "time") */
  uniform: string;
  /** Field path inside struct (empty string "" for non-struct uniform) */
  field: string;
  /** WGSL type string */
  type: string;
  /** Starting c[slot] index (0..31) */
  slot: number;
  /** Starting component inside float4 (0=x, 1=y, 2=z, 3=w) */
  comp: number;
  /** Number of floats occupied */
  floats: number;
}

export interface TextureBinding {
  name: string;
  unit: number;
  dim: '2D' | '3D' | 'CUBE';
}

export interface VertexAttribBinding {
  name: string;
  location: number;
  vreg: number;
  type: string;
  builtin?: string;
}

export interface VaryingBinding {
  name: string;
  location: number;
  texUnit: number;
  type: string;
}

export interface Nv40CompileResult {
  stage: 'vertex' | 'fragment';
  entryPoint: string;
  asm: string;
  uniformSlotsUsed: number;
  constSlotsUsed: number;
  maxRegisterUsed: number;
  instructionCount: number;
  uniforms: UniformFieldBinding[];
  textures: TextureBinding[];
  attributes: VertexAttribBinding[];
  varyings: VaryingBinding[];
  hasLoops: boolean;
}

export interface Nv40CompileOptions {
  /** Cap for loops with huge compile-time bounds (NV40 LOOP max is 255). Default 128. */
  maxLoopSteps?: number;
  /** Entry point function name (defaults to first @vertex or @fragment). */
  entryPoint?: string;
  /** Run peephole optimizer (MOV copy propagation, MAD fusion, DSE). Default true. */
  peephole?: boolean;
}

/** A compiled value: either a single register (scalar/vec), matrix columns, or flattened struct fields. */
type RegVal =
  | { kind: 'reg'; reg: number; type: WgslType; swizzle?: string }
  | { kind: 'const'; slot: number; swizzle: string; type: WgslType }
  | { kind: 'kconst'; token: string; swizzle: string; type: WgslType }
  | { kind: 'in'; expr: string; type: WgslType }
  | { kind: 'mat'; cols: number[]; colsCount: 2 | 3 | 4; rowsCount: 2 | 3 | 4 }
  | { kind: 'umat'; startSlot: number; colsCount: 2 | 3 | 4; rowsCount: 2 | 3 | 4 }
  | { kind: 'struct'; structName: string; fields: Map<string, RegVal> }
  | { kind: 'array'; elemType: WgslType; elements: RegVal[] };

const SWIZZLE_CHARS = ['x', 'y', 'z', 'w'] as const;
const RGBA_TO_XYZW: Record<string, string> = { r: 'x', g: 'y', b: 'z', a: 'w', x: 'x', y: 'y', z: 'z', w: 'w' };

function vecSize(t: WgslType): number {
  if (t.kind === 'scalar') return 1;
  if (t.kind === 'vec') return t.size;
  return 0;
}

function writeMask(n: number): string {
  return n === 1 ? 'x' : n === 2 ? 'xy' : n === 3 ? 'xyz' : 'xyzw';
}

function broadcastSwizzle(comp: string): string {
  return comp.length === 1 ? `${comp}${comp}${comp}${comp}` : comp;
}

function padSwizzle4(s: string): string {
  if (s.length === 1) return s + s + s + s;
  if (s.length === 2) return s + s[1] + s[1];
  if (s.length === 3) return s + s[2];
  return s.slice(0, 4);
}

function formatNum(v: number): string {
  if (!Number.isFinite(v)) return '0.0';
  if (Object.is(v, -0)) return '0.0';
  const s = Number.isInteger(v) ? `${v}.0` : Number(v.toPrecision(7)).toString();
  return s.includes('.') || s.includes('e') || s.includes('E') ? s : `${s}.0`;
}

class Nv40Emitter {
  private readonly structs = new Map<string, StructDecl>();
  private readonly fns = new Map<string, FnDecl>();
  private readonly globalConsts = new Map<string, ConstDecl>();
  private readonly globalVars = new Map<string, GlobalVarDecl>();

  private readonly uniforms: UniformFieldBinding[] = [];
  private readonly uniformLookup = new Map<string, UniformFieldBinding>();
  private readonly textures: TextureBinding[] = [];
  private readonly attributes: VertexAttribBinding[] = [];
  private readonly varyings: VaryingBinding[] = [];

  private nextUniformSlot = 0;
  private curUniformComp = 0;

  // Constant pool allocated AFTER uniforms are laid out, finalized at emission time.
  // We reserve symbolic const ids "__C_<id>" and replace with actual c[base + slot] at end!
  private readonly constVecs: [number, number, number, number][] = [];
  private readonly scalarConstMap = new Map<string, { vecIdx: number; comp: number }>();
  private readonly loopConstVecs: number[] = []; // indices in constVecs reserved for LOOP

  private readonly maxRegs: number;
  private readonly regPinned: number[];
  private maxRegUsed = 0;
  private readonly lines: string[] = [];
  private hasLoops = false;

  // Scoped variables
  private scopes: Map<string, RegVal>[] = [new Map()];
  // Inside function body / inlined call: return target & structured early-return flag
  private returnTarget: {
    val: RegVal | null;
    hasReturn: boolean;
    flagReg?: number;
    structured?: boolean;
  } | null = null;
  // Active loop nesting depth & continue-flag register stack (null if current loop has no continue)
  private loopDepth = 0;
  private continueStack: (number | null)[] = [];
  private switchCounter = 0;

  constructor(
    private readonly mod: WgslModule,
    private readonly stage: 'vertex' | 'fragment',
    private readonly maxLoopSteps: number,
    private readonly enablePeephole: boolean,
  ) {
    this.maxRegs = 32;
    this.regPinned = new Array(this.maxRegs).fill(0);

    for (const d of mod.decls) {
      if (d.kind === 'struct') this.structs.set(d.name, d);
      else if (d.kind === 'fn') this.fns.set(d.name, d);
      else if (d.kind === 'const') this.globalConsts.set(d.name, d);
      else if (d.kind === 'var') this.globalVars.set(d.name, d);
    }
  }

  private emit(line: string) {
    this.lines.push(line);
  }

  private allocReg(): number {
    for (let i = 0; i < this.maxRegs; i++) {
      if (this.regPinned[i] === 0) {
        this.regPinned[i] = 1;
        if (i > this.maxRegUsed) this.maxRegUsed = i;
        return i;
      }
    }
    throw new Error(`NV40 ${this.stage} register allocator exhausted (max ${this.maxRegs} regs)`);
  }

  private pinReg(r: number) {
    this.regPinned[r] = (this.regPinned[r] ?? 0) + 1;
  }

  private releaseReg(r: number) {
    if (this.regPinned[r]! > 0) this.regPinned[r]!--;
  }

  private pinVal(v: RegVal) {
    if (v.kind === 'reg') this.pinReg(v.reg);
    else if (v.kind === 'mat') v.cols.forEach((r) => this.pinReg(r));
    else if (v.kind === 'struct') v.fields.forEach((fv) => this.pinVal(fv));
    else if (v.kind === 'array') v.elements.forEach((ev) => this.pinVal(ev));
  }

  private releaseVal(v: RegVal) {
    if (v.kind === 'reg') this.releaseReg(v.reg);
    else if (v.kind === 'mat') v.cols.forEach((r) => this.releaseReg(r));
    else if (v.kind === 'struct') v.fields.forEach((fv) => this.releaseVal(fv));
    else if (v.kind === 'array') v.elements.forEach((ev) => this.releaseVal(ev));
  }

  private pushScope() {
    this.scopes.push(new Map());
  }

  private popScope() {
    const top = this.scopes.pop()!;
    for (const v of top.values()) this.releaseVal(v);
  }

  private defineLocal(name: string, val: RegVal) {
    this.pinVal(val);
    this.scopes[this.scopes.length - 1]!.set(name, val);
  }

  private lookupLocal(name: string): RegVal | undefined {
    for (let i = this.scopes.length - 1; i >= 0; i--) {
      const hit = this.scopes[i]!.get(name);
      if (hit) return hit;
    }
    return undefined;
  }

  // Constant pool helpers
  private readonly vecConstMap = new Map<string, number>();

  private vecConstToken(x: number, y: number, z: number, w: number): string {
    const key = `${formatNum(x)},${formatNum(y)},${formatNum(z)},${formatNum(w)}`;
    const existing = this.vecConstMap.get(key);
    if (existing !== undefined) return `__K${existing}__`;
    const idx = this.constVecs.length;
    this.constVecs.push([x, y, z, w]);
    this.vecConstMap.set(key, idx);
    // Mark full so scalarConstRef won't overwrite components of a dedicated vec const
    this.loopConstVecs.push(-1000 - idx);
    return `__K${idx}__`;
  }

  private scalarConstRef(val: number): { token: string; comp: string } {
    const key = formatNum(val);
    const existing = this.scalarConstMap.get(key);
    if (existing) {
      return { token: `__K${existing.vecIdx}__`, comp: SWIZZLE_CHARS[existing.comp]! };
    }
    // Find a non-loop, non-vec constVec with free slot
    let targetVec = -1;
    let targetComp = -1;
    for (let i = 0; i < this.constVecs.length; i++) {
      if (this.loopConstVecs.includes(i) || this.loopConstVecs.includes(-1000 - i)) continue;
      const usedComps = new Set<number>();
      for (const e of this.scalarConstMap.values()) {
        if (e.vecIdx === i) usedComps.add(e.comp);
      }
      if (usedComps.size < 4) {
        for (let c = 0; c < 4; c++) {
          if (!usedComps.has(c)) {
            targetVec = i;
            targetComp = c;
            break;
          }
        }
        break;
      }
    }
    if (targetVec === -1) {
      targetVec = this.constVecs.length;
      targetComp = 0;
      this.constVecs.push([0, 0, 0, 0]);
    }
    this.constVecs[targetVec]![targetComp] = val;
    this.scalarConstMap.set(key, { vecIdx: targetVec, comp: targetComp });
    return { token: `__K${targetVec}__`, comp: SWIZZLE_CHARS[targetComp]! };
  }

  private loopConstToken(count: number): string {
    const clamped = Math.max(1, Math.min(255, Math.round(count)));
    for (const idx of this.loopConstVecs) {
      if (idx < 0) continue;
      if (this.constVecs[idx]![0] === clamped) return `__K${idx}__`;
    }
    const idx = this.constVecs.length;
    this.constVecs.push([clamped, 0, 1, 0]);
    this.loopConstVecs.push(idx);
    return `__K${idx}__`;
  }

  private scalarConstSrc(val: number): string {
    const r = this.scalarConstRef(val);
    return `${r.token}.${r.comp}`;
  }

  private layoutUniforms() {
    const allocFloats = (uniform: string, field: string, type: WgslType) => {
      if (type.kind === 'struct') {
        const st = this.structs.get(type.name);
        if (!st) throw new Error(`Unknown uniform struct ${type.name}`);
        for (const f of st.fields) {
          const path = field ? `${field}.${f.name}` : f.name;
          allocFloats(uniform, path, f.type);
        }
        return;
      }
      if (type.kind === 'array' && type.length !== null) {
        for (let i = 0; i < type.length; i++) {
          const path = field ? `${field}[${i}]` : `[${i}]`;
          allocFloats(uniform, path, type.elem);
        }
        return;
      }
      if (type.kind === 'mat') {
        if (this.curUniformComp > 0) {
          this.nextUniformSlot++;
          this.curUniformComp = 0;
        }
        const slot = this.nextUniformSlot;
        this.nextUniformSlot += type.cols;
        const binding: UniformFieldBinding = {
          uniform,
          field,
          type: `mat${type.cols}x${type.rows}f`,
          slot,
          comp: 0,
          floats: type.cols * type.rows,
        };
        this.uniforms.push(binding);
        this.uniformLookup.set(field ? `${uniform}.${field}` : uniform, binding);
        return;
      }
      const n = vecSize(type) || 1;
      if (this.curUniformComp + n > 4) {
        this.nextUniformSlot++;
        this.curUniformComp = 0;
      }
      const slot = this.nextUniformSlot;
      const comp = this.curUniformComp;
      this.curUniformComp += n;
      if (this.curUniformComp >= 4) {
        this.nextUniformSlot++;
        this.curUniformComp = 0;
      }
      const binding: UniformFieldBinding = {
        uniform,
        field,
        type: type.kind === 'scalar' ? type.scalar : `vec${n}f`,
        slot,
        comp,
        floats: n,
      };
      this.uniforms.push(binding);
      this.uniformLookup.set(field ? `${uniform}.${field}` : uniform, binding);
    };

    let texUnit = 0;
    for (const v of this.globalVars.values()) {
      if (v.addressSpace === 'uniform') {
        allocFloats(v.name, '', v.type);
      } else if (v.type.kind === 'texture_2d') {
        this.textures.push({ name: v.name, unit: texUnit++, dim: '2D' });
      } else if (v.type.kind === 'texture_3d') {
        this.textures.push({ name: v.name, unit: texUnit++, dim: '3D' });
      } else if (v.type.kind === 'texture_cube') {
        this.textures.push({ name: v.name, unit: texUnit++, dim: 'CUBE' });
      }
    }
    if (this.curUniformComp > 0) {
      this.nextUniformSlot++;
      this.curUniformComp = 0;
    }
  }

  private valToSrc(v: RegVal, swizzleOverride?: string): { expr: string; isConstOrInput: boolean } {
    if (v.kind === 'reg') {
      const sw = swizzleOverride ?? v.swizzle;
      return { expr: sw ? `R${v.reg}.${sw}` : `R${v.reg}`, isConstOrInput: false };
    }
    if (v.kind === 'const') {
      const sw = swizzleOverride ?? v.swizzle;
      return { expr: `c[${v.slot}].${sw}`, isConstOrInput: true };
    }
    if (v.kind === 'kconst') {
      const sw = swizzleOverride ?? v.swizzle;
      return { expr: `${v.token}.${sw}`, isConstOrInput: true };
    }
    if (v.kind === 'in') {
      return { expr: swizzleOverride ? `${v.expr}.${swizzleOverride}` : v.expr, isConstOrInput: true };
    }
    throw new Error(`Cannot use ${v.kind} directly as scalar/vec operand`);
  }

  private materializeToReg(v: RegVal): { reg: number; type: WgslType; owned: boolean } {
    if (v.kind === 'reg' && !v.swizzle) {
      return { reg: v.reg, type: v.type, owned: false };
    }
    if (v.kind === 'reg' || v.kind === 'const' || v.kind === 'kconst' || v.kind === 'in') {
      const r = this.allocReg();
      const s = this.valToSrc(v);
      this.emit(`MOV R${r}, ${s.expr};`);
      return { reg: r, type: v.type, owned: true };
    }
    throw new Error(`Cannot materialize ${v.kind} into a single register`);
  }

  /** Ensure at most one constant/input operand in multi-source NV40 instructions. */
  private emitOp2(op: string, dst: string, a: string, b: string) {
    const aConst = a.startsWith('c[') || a.startsWith('__K') || a.startsWith('f[') || a.startsWith('v[');
    const bConst = b.startsWith('c[') || b.startsWith('__K') || b.startsWith('f[') || b.startsWith('v[');
    if (aConst && bConst) {
      const tmp = this.allocReg();
      this.emit(`MOV R${tmp}, ${a};`);
      this.emit(`${op} ${dst}, R${tmp}, ${b};`);
      this.releaseReg(tmp);
    } else {
      this.emit(`${op} ${dst}, ${a}, ${b};`);
    }
  }

  private emitOp3(op: string, dst: string, a: string, b: string, c: string) {
    const isCI = (s: string) => s.startsWith('c[') || s.startsWith('__K') || s.startsWith('f[') || s.startsWith('v[');
    const srcs = [a, b, c];
    const temps: number[] = [];
    let ciSeen = false;
    for (let i = 0; i < 3; i++) {
      if (isCI(srcs[i]!)) {
        if (ciSeen) {
          const tmp = this.allocReg();
          this.emit(`MOV R${tmp}, ${srcs[i]!};`);
          srcs[i] = `R${tmp}`;
          temps.push(tmp);
        } else {
          ciSeen = true;
        }
      }
    }
    this.emit(`${op} ${dst}, ${srcs[0]}, ${srcs[1]}, ${srcs[2]};`);
    for (const t of temps) this.releaseReg(t);
  }

  /** Stage-safe lerp: dst = a * (1 - t) + b * t */
  private emitMix(dstReg: number, mask: string, aExpr: string, bExpr: string, tExpr: string) {
    if (this.stage === 'fragment') {
      // NV40 FP2.0: LRP dst, factor, src1, src2 => factor * src1 + (1 - factor) * src2
      this.emitOp3('LRP', `R${dstReg}.${mask}`, tExpr, bExpr, aExpr);
    } else {
      // VP2.0 has no LRP: diff = b - a; dst = MAD(t, diff, a)
      const diff = this.allocReg();
      this.emitOp2('ADD', `R${diff}.${mask}`, bExpr, `-${aExpr}`);
      this.emitOp3('MAD', `R${dstReg}.${mask}`, tExpr, `R${diff}`, aExpr);
      this.releaseReg(diff);
    }
  }

  private evalConstExpr(e: Expr): number | null {
    if (e.kind === 'number') return e.value;
    if (e.kind === 'unary' && e.op === '-') {
      const v = this.evalConstExpr(e.operand);
      return v !== null ? -v : null;
    }
    if (e.kind === 'ident') {
      if (this.lookupLocal(e.name)) return null;
      const cd = this.globalConsts.get(e.name);
      if (cd) return this.evalConstExpr(cd.init);
      return null;
    }
    if (e.kind === 'binary') {
      const l = this.evalConstExpr(e.left);
      const r = this.evalConstExpr(e.right);
      if (l === null || r === null) return null;
      if (e.op === '+') return l + r;
      if (e.op === '-') return l - r;
      if (e.op === '*') return l * r;
      if (e.op === '/' && r !== 0) return l / r;
    }
    if (e.kind === 'call') {
      const c = e.callee;
      if ((c === 'f32' || c === 'i32' || c === 'u32') && e.args.length === 1) {
        const v = this.evalConstExpr(e.args[0]!);
        if (v === null) return null;
        return c === 'f32' ? v : Math.trunc(v);
      }
      if (e.args.length === 1) {
        if (c === 'length') {
          const cv = this.evalConstVecExpr(e.args[0]!);
          if (cv) {
            let sum = 0;
            for (const x of cv) sum += x * x;
            return Math.sqrt(sum);
          }
        }
        const a = this.evalConstExpr(e.args[0]!);
        if (a === null) return null;
        if (c === 'sin') return Math.sin(a);
        if (c === 'cos') return Math.cos(a);
        if (c === 'abs') return Math.abs(a);
        if (c === 'sqrt' && a >= 0) return Math.sqrt(a);
        if (c === 'exp') return Math.exp(a);
        if (c === 'exp2') return Math.pow(2, a);
        if (c === 'log' && a > 0) return Math.log(a);
        if (c === 'log2' && a > 0) return Math.log2(a);
        if (c === 'floor') return Math.floor(a);
        if (c === 'ceil') return Math.ceil(a);
        if (c === 'fract') return a - Math.floor(a);
      } else if (e.args.length === 2) {
        if (c === 'dot') {
          const va = this.evalConstVecExpr(e.args[0]!);
          const vb = this.evalConstVecExpr(e.args[1]!);
          if (va && vb && va.length === vb.length) {
            let sum = 0;
            for (let i = 0; i < va.length; i++) sum += va[i]! * vb[i]!;
            return sum;
          }
        }
        const a = this.evalConstExpr(e.args[0]!);
        const b = this.evalConstExpr(e.args[1]!);
        if (a === null || b === null) return null;
        if (c === 'min') return Math.min(a, b);
        if (c === 'max') return Math.max(a, b);
        if (c === 'pow' && (a > 0 || (a === 0 && b > 0))) return Math.pow(a, b);
      } else if (e.args.length === 3 && c === 'clamp') {
        const a = this.evalConstExpr(e.args[0]!);
        const lo = this.evalConstExpr(e.args[1]!);
        const hi = this.evalConstExpr(e.args[2]!);
        if (a !== null && lo !== null && hi !== null) {
          return Math.min(Math.max(a, lo), hi);
        }
      }
    }
    return null;
  }

  private evalConstVecExpr(e: Expr): number[] | null {
    if (e.kind === 'ident') {
      if (this.lookupLocal(e.name)) return null;
      const cd = this.globalConsts.get(e.name);
      if (cd) return this.evalConstVecExpr(cd.init);
      return null;
    }
    if (e.kind === 'unary' && e.op === '-') {
      const v = this.evalConstVecExpr(e.operand);
      return v ? v.map((x) => -x) : null;
    }
    if (e.kind === 'call') {
      const m = /^vec([234])([fiu])?$/.exec(e.callee);
      if (m) {
        const size = Number(m[1]);
        if (e.args.length === 0) return Array(size).fill(0);
        const nums: number[] = [];
        for (const a of e.args) {
          const s = this.evalConstExpr(a);
          if (s !== null) {
            nums.push(s);
          } else {
            const v = this.evalConstVecExpr(a);
            if (!v) return null;
            nums.push(...v);
          }
        }
        if (nums.length === 1) return Array(size).fill(nums[0]!);
        if (nums.length === size) return nums;
        return null;
      }
      if (e.callee === 'normalize' && e.args.length === 1) {
        const v = this.evalConstVecExpr(e.args[0]!);
        if (v) {
          let sum = 0;
          for (const x of v) sum += x * x;
          const len = Math.sqrt(Math.max(sum, 1e-12));
          return v.map((x) => x / len);
        }
      }
    }
    if (e.kind === 'binary' && (e.op === '+' || e.op === '-' || e.op === '*' || e.op === '/')) {
      const lv = this.evalConstVecExpr(e.left);
      const rv = this.evalConstVecExpr(e.right);
      const ls = lv ? null : this.evalConstExpr(e.left);
      const rs = rv ? null : this.evalConstExpr(e.right);
      if (lv && rv && lv.length === rv.length) {
        if (e.op === '/' && rv.some((x) => x === 0)) return null;
        return lv.map((x, i) =>
          e.op === '+' ? x + rv[i]! : e.op === '-' ? x - rv[i]! : e.op === '*' ? x * rv[i]! : x / rv[i]!,
        );
      }
      if (lv && rs !== null) {
        if (e.op === '/' && rs === 0) return null;
        return lv.map((x) =>
          e.op === '+' ? x + rs : e.op === '-' ? x - rs : e.op === '*' ? x * rs : x / rs,
        );
      }
      if (ls !== null && rv) {
        if (e.op === '/' && rv.some((x) => x === 0)) return null;
        return rv.map((x) =>
          e.op === '+' ? ls + x : e.op === '-' ? ls - x : e.op === '*' ? ls * x : ls / x,
        );
      }
    }
    return null;
  }

  private buildUniformVal(uniformName: string, fieldPrefix: string, type: WgslType): RegVal {
    if (type.kind === 'struct') {
      const st = this.structs.get(type.name)!;
      const fields = new Map<string, RegVal>();
      for (const f of st.fields) {
        const path = fieldPrefix ? `${fieldPrefix}.${f.name}` : f.name;
        fields.set(f.name, this.buildUniformVal(uniformName, path, f.type));
      }
      return { kind: 'struct', structName: type.name, fields };
    }
    if (type.kind === 'array' && type.length !== null) {
      const elements: RegVal[] = [];
      for (let i = 0; i < type.length; i++) {
        const path = fieldPrefix ? `${fieldPrefix}[${i}]` : `[${i}]`;
        elements.push(this.buildUniformVal(uniformName, path, type.elem));
      }
      return { kind: 'array', elemType: type.elem, elements };
    }
    const key = fieldPrefix ? `${uniformName}.${fieldPrefix}` : uniformName;
    const binding = this.uniformLookup.get(key);
    if (!binding) throw new Error(`Uniform binding not found for '${key}'`);
    if (type.kind === 'mat') {
      return { kind: 'umat', startSlot: binding.slot, colsCount: type.cols, rowsCount: type.rows };
    }
    const n = vecSize(type) || 1;
    const sw = SWIZZLE_CHARS.slice(binding.comp, binding.comp + n).join('');
    return { kind: 'const', slot: binding.slot, swizzle: padSwizzle4(sw), type };
  }

  /** Return a fresh register holding the evaluated expression (caller owns it if kind === 'reg' and not local). */
  private compileExpr(e: Expr): { val: RegVal; temp: boolean } {
    if (e.kind === 'unary' || e.kind === 'binary' || e.kind === 'call') {
      const cScalar = this.evalConstExpr(e);
      if (cScalar !== null && Number.isFinite(cScalar)) {
        const ref = this.scalarConstRef(cScalar);
        return {
          val: { kind: 'kconst', token: ref.token, swizzle: broadcastSwizzle(ref.comp), type: { kind: 'scalar', scalar: 'f32' } },
          temp: false,
        };
      }
      const cVec = this.evalConstVecExpr(e);
      if (cVec && (cVec.length === 2 || cVec.length === 3 || cVec.length === 4) && cVec.every((n) => Number.isFinite(n))) {
        const tok = this.vecConstToken(cVec[0] ?? 0, cVec[1] ?? 0, cVec[2] ?? 0, cVec[3] ?? 0);
        return {
          val: { kind: 'kconst', token: tok, swizzle: 'xyzw', type: { kind: 'vec', size: cVec.length as 2 | 3 | 4, scalar: 'f32' } },
          temp: false,
        };
      }
    }
    switch (e.kind) {
      case 'number': {
        const ref = this.scalarConstRef(e.value);
        return {
          val: { kind: 'kconst', token: ref.token, swizzle: broadcastSwizzle(ref.comp), type: { kind: 'scalar', scalar: 'f32' } },
          temp: false,
        };
      }
      case 'bool': {
        const ref = this.scalarConstRef(e.value ? 1.0 : 0.0);
        return {
          val: { kind: 'kconst', token: ref.token, swizzle: broadcastSwizzle(ref.comp), type: { kind: 'scalar', scalar: 'bool' } },
          temp: false,
        };
      }
      case 'ident': {
        const local = this.lookupLocal(e.name);
        if (local) return { val: local, temp: false };
        const gc = this.globalConsts.get(e.name);
        if (gc) return this.compileExpr(gc.init);
        const gv = this.globalVars.get(e.name);
        if (gv && gv.addressSpace === 'uniform') {
          const uv = this.buildUniformVal(gv.name, '', gv.type);
          return { val: uv, temp: false };
        }
        throw new Error(`Undefined identifier '${e.name}' in WGSL`);
      }
      case 'unary': {
        const inner = this.compileExpr(e.operand);
        const m = this.materializeToReg(inner.val);
        const dst = this.allocReg();
        if (e.op === '-') {
          this.emit(`MOV R${dst}, -R${m.reg};`);
        } else if (e.op === '!') {
          const one = this.scalarConstSrc(1.0);
          this.emitOp2('ADD', `R${dst}`, one, `-R${m.reg}`);
        } else {
          throw new Error(`Unsupported unary op '${e.op}' in NV40`);
        }
        if (m.owned) this.releaseReg(m.reg);
        if (inner.temp) this.releaseVal(inner.val);
        return { val: { kind: 'reg', reg: dst, type: m.type }, temp: true };
      }
      case 'member': {
        const obj = this.compileExpr(e.object);
        if (obj.val.kind === 'struct') {
          const field = obj.val.fields.get(e.property);
          if (!field) throw new Error(`Struct ${obj.val.structName} has no field '${e.property}'`);
          // Clone field before releasing temporary struct
          if (obj.temp) {
            const cloned = this.cloneVal(field);
            this.releaseVal(obj.val);
            return { val: cloned, temp: true };
          }
          return { val: field, temp: false };
        }
        // Swizzle on vector / scalar
        const sw = e.property
          .split('')
          .map((ch) => {
            const mapped = RGBA_TO_XYZW[ch];
            if (!mapped) throw new Error(`Invalid swizzle '${e.property}'`);
            return mapped;
          })
          .join('');
        const outType: WgslType =
          sw.length === 1
            ? { kind: 'scalar', scalar: 'f32' }
            : { kind: 'vec', size: sw.length as 2 | 3 | 4, scalar: 'f32' };
        // Zero-instruction lazy swizzle view on non-temp locals / consts / inputs!
        if (!obj.temp && obj.val.kind === 'reg' && !obj.val.swizzle) {
          return { val: { kind: 'reg', reg: obj.val.reg, swizzle: padSwizzle4(sw), type: outType }, temp: false };
        }
        if (!obj.temp && obj.val.kind === 'const') {
          const composed = this.composeSwizzle(`c[${obj.val.slot}].${obj.val.swizzle}`, sw);
          return { val: { kind: 'const', slot: obj.val.slot, swizzle: composed.split('.')[1]!, type: outType }, temp: false };
        }
        if (!obj.temp && obj.val.kind === 'kconst') {
          const composed = this.composeSwizzle(`${obj.val.token}.${obj.val.swizzle}`, sw);
          return { val: { kind: 'kconst', token: obj.val.token, swizzle: composed.split('.')[1]!, type: outType }, temp: false };
        }
        const dst = this.allocReg();
        const src = this.valToSrc(obj.val);
        const base = src.expr.includes('.') ? this.composeSwizzle(src.expr, sw) : `${src.expr}.${padSwizzle4(sw)}`;
        this.emit(`MOV R${dst}, ${base};`);
        if (obj.temp) this.releaseVal(obj.val);
        return { val: { kind: 'reg', reg: dst, type: outType }, temp: true };
      }
      case 'index': {
        const obj = this.compileExpr(e.object);
        if (obj.val.kind === 'array') {
          const cIdx = this.evalConstExpr(e.index);
          if (cIdx !== null && cIdx >= 0 && cIdx < obj.val.elements.length) {
            const elem = obj.val.elements[cIdx]!;
            const cloned = this.cloneVal(elem);
            if (obj.temp) this.releaseVal(obj.val);
            return { val: cloned, temp: true };
          }
          // Runtime index into small constant/uniform array (e.g., pos[vertexIndex] or bones[joint.x])
          const idxRes = this.compileExpr(e.index);
          const idxMat = this.materializeToReg(idxRes.val);
          const firstElem = obj.val.elements[0]!;
          if (firstElem.kind === 'umat' || firstElem.kind === 'mat') {
            const colsCount = firstElem.colsCount;
            const rowsCount = firstElem.rowsCount;
            const dstCols: number[] = [];
            for (let c = 0; c < colsCount; c++) {
              const r = this.allocReg();
              this.emit(`MOV R${r}, ${this.matColSrc(firstElem, c)};`);
              dstCols.push(r);
            }
            const cmp = this.allocReg();
            for (let k = 1; k < obj.val.elements.length; k++) {
              const kSrc = this.scalarConstSrc(k);
              this.emitOp2('SEQ', `R${cmp}.x`, `R${idxMat.reg}.x`, kSrc);
              const ek = obj.val.elements[k]!;
              if (ek.kind === 'umat' || ek.kind === 'mat') {
                for (let c = 0; c < colsCount; c++) {
                  this.emitMix(dstCols[c]!, 'xyzw', `R${dstCols[c]!}`, this.matColSrc(ek, c), `R${cmp}.xxxx`);
                }
              }
            }
            this.releaseReg(cmp);
            if (idxMat.owned) this.releaseReg(idxMat.reg);
            if (idxRes.temp) this.releaseVal(idxRes.val);
            if (obj.temp) this.releaseVal(obj.val);
            return { val: { kind: 'mat', cols: dstCols, colsCount, rowsCount }, temp: true };
          }
          const dst = this.allocReg();
          const elem0 = this.valToSrc(firstElem);
          this.emit(`MOV R${dst}, ${elem0.expr};`);
          const cmp = this.allocReg();
          for (let k = 1; k < obj.val.elements.length; k++) {
            const kSrc = this.scalarConstSrc(k);
            this.emitOp2('SEQ', `R${cmp}.x`, `R${idxMat.reg}.x`, kSrc);
            const ek = this.valToSrc(obj.val.elements[k]!);
            this.emitMix(dst, 'xyzw', `R${dst}`, ek.expr, `R${cmp}.xxxx`);
          }
          this.releaseReg(cmp);
          if (idxMat.owned) this.releaseReg(idxMat.reg);
          if (idxRes.temp) this.releaseVal(idxRes.val);
          const elemType = obj.val.elemType;
          if (obj.temp) this.releaseVal(obj.val);
          return { val: { kind: 'reg', reg: dst, type: elemType }, temp: true };
        }
        if (obj.val.kind === 'mat') {
          const cIdx = this.evalConstExpr(e.index);
          if (cIdx === null || cIdx < 0 || cIdx >= obj.val.colsCount) {
            throw new Error(`Matrix index must be compile-time constant`);
          }
          const colReg = this.allocReg();
          this.emit(`MOV R${colReg}, R${obj.val.cols[cIdx]!};`);
          const rowsCount = obj.val.rowsCount;
          if (obj.temp) this.releaseVal(obj.val);
          return { val: { kind: 'reg', reg: colReg, type: { kind: 'vec', size: rowsCount, scalar: 'f32' } }, temp: true };
        }
        if (obj.val.kind === 'umat') {
          const cIdx = this.evalConstExpr(e.index);
          if (cIdx === null || cIdx < 0 || cIdx >= obj.val.colsCount) {
            throw new Error(`Matrix index must be compile-time constant`);
          }
          return {
            val: {
              kind: 'const',
              slot: obj.val.startSlot + cIdx,
              swizzle: 'xyzw',
              type: { kind: 'vec', size: obj.val.rowsCount, scalar: 'f32' },
            },
            temp: false,
          };
        }
        throw new Error(`Unsupported indexing on ${obj.val.kind}`);
      }
      case 'binary':
        return this.compileBinary(e.op, e.left, e.right);
      case 'call':
        return this.compileCall(e.callee, e.args, e.typeArgs);
    }
  }

  private composeSwizzle(exprWithSwizzle: string, nextSw: string): string {
    const dot = exprWithSwizzle.indexOf('.');
    const base = exprWithSwizzle.slice(0, dot);
    const oldSw = padSwizzle4(exprWithSwizzle.slice(dot + 1));
    const idxMap: Record<string, number> = { x: 0, y: 1, z: 2, w: 3 };
    const composed = nextSw
      .split('')
      .map((ch) => oldSw[idxMap[ch]!]!)
      .join('');
    return `${base}.${padSwizzle4(composed)}`;
  }

  private cloneVal(v: RegVal): RegVal {
    if (v.kind === 'kconst' || v.kind === 'const' || v.kind === 'umat') {
      return v;
    }
    if (v.kind === 'reg' || v.kind === 'in') {
      const r = this.allocReg();
      const s = this.valToSrc(v);
      this.emit(`MOV R${r}, ${s.expr};`);
      return { kind: 'reg', reg: r, type: v.type };
    }
    if (v.kind === 'mat') {
      const cols = v.cols.map((c) => {
        const r = this.allocReg();
        this.emit(`MOV R${r}, R${c};`);
        return r;
      });
      return { kind: 'mat', cols, colsCount: v.colsCount, rowsCount: v.rowsCount };
    }
    if (v.kind === 'struct') {
      const fields = new Map<string, RegVal>();
      for (const [k, fv] of v.fields) fields.set(k, this.cloneVal(fv));
      return { kind: 'struct', structName: v.structName, fields };
    }
    return { kind: 'array', elemType: v.elemType, elements: v.elements.map((el) => this.cloneVal(el)) };
  }

  private compileBinary(op: string, leftExpr: Expr, rightExpr: Expr): { val: RegVal; temp: boolean } {
    const L = this.compileExpr(leftExpr);
    const R = this.compileExpr(rightExpr);

    // Matrix * Vector or Vector * Matrix or Matrix * Matrix
    if (
      op === '*' &&
      (L.val.kind === 'mat' || L.val.kind === 'umat' || R.val.kind === 'mat' || R.val.kind === 'umat')
    ) {
      const out = this.compileMatMul(L.val, R.val);
      if (L.temp) this.releaseVal(L.val);
      if (R.temp) this.releaseVal(R.val);
      return { val: out, temp: true };
    }

    // Fast path for +, -, * with direct swizzled regs and constant operands (avoids MOV per operand!)
    if (op === '+' || op === '-' || op === '*') {
      const lType = 'type' in L.val ? L.val.type : { kind: 'scalar' as const, scalar: 'f32' as const };
      const rType = 'type' in R.val ? R.val.type : { kind: 'scalar' as const, scalar: 'f32' as const };
      const lCanDirect = L.val.kind === 'reg' || L.val.kind === 'kconst' || L.val.kind === 'const';
      const rCanDirect = R.val.kind === 'reg' || R.val.kind === 'kconst' || R.val.kind === 'const';
      const lIsConst = L.val.kind === 'kconst' || L.val.kind === 'const';
      const rIsConst = R.val.kind === 'kconst' || R.val.kind === 'const';
      if (lCanDirect && rCanDirect && !(lIsConst && rIsConst)) {
        const outType: WgslType = vecSize(lType) >= vecSize(rType) ? lType : rType;
        const formatOp = (v: RegVal, t: WgslType) => {
          if (v.kind === 'reg') {
            if (v.swizzle) return `R${v.reg}.${v.swizzle}`;
            return isScalar(t) ? `R${v.reg}.xxxx` : `R${v.reg}`;
          }
          return this.valToSrc(v).expr;
        };
        const aSrc = formatOp(L.val, lType);
        const bSrc = formatOp(R.val, rType);
        const dst = this.allocReg();
        if (op === '+') this.emit(`ADD R${dst}, ${aSrc}, ${bSrc};`);
        else if (op === '-') this.emit(`ADD R${dst}, ${aSrc}, -${bSrc};`);
        else this.emit(`MUL R${dst}, ${aSrc}, ${bSrc};`);
        if (L.temp) this.releaseVal(L.val);
        if (R.temp) this.releaseVal(R.val);
        return { val: { kind: 'reg', reg: dst, type: outType }, temp: true };
      }
    }

    const lm = this.materializeToReg(L.val);
    const rm = this.materializeToReg(R.val);
    const outType: WgslType =
      op === '<' || op === '<=' || op === '>' || op === '>=' || op === '==' || op === '!=' || op === '&&' || op === '||'
        ? { kind: 'scalar', scalar: 'bool' }
        : vecSize(lm.type) >= vecSize(rm.type)
          ? lm.type
          : rm.type;

    const aSrc = isScalar(lm.type) ? `R${lm.reg}.xxxx` : `R${lm.reg}`;
    const bSrc = isScalar(rm.type) ? `R${rm.reg}.xxxx` : `R${rm.reg}`;
    const dst = this.allocReg();

    switch (op) {
      case '+':
        this.emit(`ADD R${dst}, ${aSrc}, ${bSrc};`);
        break;
      case '-':
        this.emit(`ADD R${dst}, ${aSrc}, -${bSrc};`);
        break;
      case '*':
        this.emit(`MUL R${dst}, ${aSrc}, ${bSrc};`);
        break;
      case '/': {
        const inv = this.allocReg();
        const n = Math.max(vecSize(lm.type), vecSize(rm.type), 1);
        for (let i = 0; i < n; i++) {
          const ch = SWIZZLE_CHARS[i]!;
          const bCh = isScalar(rm.type) ? 'x' : ch;
          this.emit(`RCP R${inv}.${ch}, R${rm.reg}.${bCh};`);
        }
        this.emit(`MUL R${dst}, ${aSrc}, R${inv};`);
        this.releaseReg(inv);
        break;
      }
      case '%': {
        // a - b * floor(a / b)
        const inv = this.allocReg();
        const q = this.allocReg();
        const n = Math.max(vecSize(lm.type), vecSize(rm.type), 1);
        for (let i = 0; i < n; i++) {
          const ch = SWIZZLE_CHARS[i]!;
          const bCh = isScalar(rm.type) ? 'x' : ch;
          this.emit(`RCP R${inv}.${ch}, R${rm.reg}.${bCh};`);
        }
        this.emit(`MUL R${q}, ${aSrc}, R${inv};`);
        this.emit(`FLR R${q}, R${q};`);
        this.emit(`MAD R${dst}, -R${q}, ${bSrc}, ${aSrc};`);
        this.releaseReg(q);
        this.releaseReg(inv);
        break;
      }
      case '<':
        this.emit(`SLT R${dst}, ${aSrc}, ${bSrc};`);
        break;
      case '>=':
        this.emit(`SGE R${dst}, ${aSrc}, ${bSrc};`);
        break;
      case '>':
        this.emit(`SLT R${dst}, ${bSrc}, ${aSrc};`);
        break;
      case '<=':
        this.emit(`SGE R${dst}, ${bSrc}, ${aSrc};`);
        break;
      case '==':
        this.emit(`SEQ R${dst}, ${aSrc}, ${bSrc};`);
        break;
      case '!=':
        this.emit(`SNE R${dst}, ${aSrc}, ${bSrc};`);
        break;
      case '&&':
        this.emit(`MUL R${dst}, ${aSrc}, ${bSrc};`);
        break;
      case '||':
        this.emit(`MAX R${dst}, ${aSrc}, ${bSrc};`);
        break;
      default:
        throw new Error(`Unsupported binary op '${op}' in NV40`);
    }

    if (lm.owned) this.releaseReg(lm.reg);
    if (rm.owned) this.releaseReg(rm.reg);
    if (L.temp) this.releaseVal(L.val);
    if (R.temp) this.releaseVal(R.val);

    return { val: { kind: 'reg', reg: dst, type: outType }, temp: true };
  }

  private matColSrc(m: Extract<RegVal, { kind: 'mat' | 'umat' }>, col: number): string {
    return m.kind === 'umat' ? `c[${m.startSlot + col}]` : `R${m.cols[col]!}`;
  }

  private compileMatMul(L: RegVal, R: RegVal): RegVal {
    const isMatLike = (v: RegVal): v is Extract<RegVal, { kind: 'mat' | 'umat' }> =>
      v.kind === 'mat' || v.kind === 'umat';

    if (isMatLike(L) && (R.kind === 'reg' || R.kind === 'const' || R.kind === 'kconst' || R.kind === 'in')) {
      // M * v = col0*v.x + col1*v.y + ...
      const vm = this.materializeToReg(R);
      const dst = this.allocReg();
      const mask = writeMask(L.rowsCount);
      this.emit(`MUL R${dst}.${mask}, ${this.matColSrc(L, 0)}, R${vm.reg}.xxxx;`);
      for (let c = 1; c < L.colsCount; c++) {
        const ch = SWIZZLE_CHARS[c]!;
        this.emit(`MAD R${dst}.${mask}, ${this.matColSrc(L, c)}, R${vm.reg}.${ch}${ch}${ch}${ch}, R${dst};`);
      }
      if (vm.owned) this.releaseReg(vm.reg);
      return { kind: 'reg', reg: dst, type: { kind: 'vec', size: L.rowsCount, scalar: 'f32' } };
    }
    if ((L.kind === 'reg' || L.kind === 'const' || L.kind === 'kconst' || L.kind === 'in') && isMatLike(R)) {
      // v * M: component c = dot(v, col_c)
      const vm = this.materializeToReg(L);
      const dst = this.allocReg();
      for (let c = 0; c < R.colsCount; c++) {
        const ch = SWIZZLE_CHARS[c]!;
        const colSrc = this.matColSrc(R, c);
        if (R.rowsCount === 4) {
          this.emit(`DP4 R${dst}.${ch}, R${vm.reg}, ${colSrc};`);
        } else if (R.rowsCount === 3) {
          this.emit(`DP3 R${dst}.${ch}, R${vm.reg}, ${colSrc};`);
        } else {
          const t = this.allocReg();
          this.emit(`MUL R${t}.xy, R${vm.reg}, ${colSrc};`);
          this.emit(`ADD R${dst}.${ch}, R${t}.x, R${t}.y;`);
          this.releaseReg(t);
        }
      }
      if (vm.owned) this.releaseReg(vm.reg);
      return { kind: 'reg', reg: dst, type: { kind: 'vec', size: R.colsCount, scalar: 'f32' } };
    }
    if (isMatLike(L) && isMatLike(R)) {
      const cols: number[] = [];
      for (let c = 0; c < R.colsCount; c++) {
        const colVal: RegVal =
          R.kind === 'umat'
            ? { kind: 'const', slot: R.startSlot + c, swizzle: 'xyzw', type: { kind: 'vec', size: R.rowsCount, scalar: 'f32' } }
            : { kind: 'reg', reg: R.cols[c]!, type: { kind: 'vec', size: R.rowsCount, scalar: 'f32' } };
        const colRes = this.compileMatMul(L, colVal);
        if (colRes.kind !== 'reg') throw new Error('Expected reg col');
        cols.push(colRes.reg);
      }
      return { kind: 'mat', cols, colsCount: R.colsCount, rowsCount: L.rowsCount };
    }
    throw new Error('Invalid matrix multiplication operands');
  }

  private compileCall(callee: string, argExprs: Expr[], typeArgs?: WgslType[]): { val: RegVal; temp: boolean } {
    // Array constructor: array<T, N>(a, b, c)
    if (callee === 'array') {
      const elemType: WgslType =
        typeArgs && typeArgs[0]?.kind === 'array'
          ? typeArgs[0].elem
          : typeArgs?.[0] ?? { kind: 'vec', size: 2, scalar: 'f32' };
      const elements: RegVal[] = [];
      for (const ae of argExprs) {
        const res = this.compileExpr(ae);
        elements.push(res.temp ? res.val : this.cloneVal(res.val));
      }
      return { val: { kind: 'array', elemType, elements }, temp: true };
    }

    // Struct constructor
    const st = this.structs.get(callee);
    if (st) {
      const fields = new Map<string, RegVal>();
      for (let i = 0; i < st.fields.length; i++) {
        const f = st.fields[i]!;
        if (i < argExprs.length) {
          const res = this.compileExpr(argExprs[i]!);
          fields.set(f.name, res.temp ? res.val : this.cloneVal(res.val));
        } else {
          fields.set(f.name, this.zeroVal(f.type));
        }
      }
      return { val: { kind: 'struct', structName: st.name, fields }, temp: true };
    }

    // Scalar casts: f32(x), i32(x), u32(x)
    if (callee === 'f32' || callee === 'i32' || callee === 'u32') {
      if (argExprs.length === 0) {
        const r = this.allocReg();
        const z = this.scalarConstRef(0);
        this.emit(`MOV R${r}, ${z.token}.${broadcastSwizzle(z.comp)};`);
        return { val: { kind: 'reg', reg: r, type: { kind: 'scalar', scalar: callee } }, temp: true };
      }
      const res = this.compileExpr(argExprs[0]!);
      const m = this.materializeToReg(res.val);
      const dst = this.allocReg();
      if (callee === 'i32' || callee === 'u32') {
        this.emit(`FLR R${dst}, R${m.reg}.xxxx;`);
      } else {
        this.emit(`MOV R${dst}, R${m.reg}.xxxx;`);
      }
      if (m.owned) this.releaseReg(m.reg);
      if (res.temp) this.releaseVal(res.val);
      return { val: { kind: 'reg', reg: dst, type: { kind: 'scalar', scalar: callee } }, temp: true };
    }

    // Vector constructors: vec2f/vec3f/vec4f/vec2/vec3/vec4
    const vecMatch = /^(vec[234])([fiu])?$/.exec(callee);
    if (vecMatch) {
      const size = Number(vecMatch[1]![3]) as 2 | 3 | 4;
      // Constant fold pure numeric vector literals into #const pool (0 regs, 0 instrs!)
      const constNums = argExprs.map((ae) => this.evalConstExpr(ae));
      if (argExprs.length === 0) {
        const z = this.scalarConstRef(0);
        return {
          val: { kind: 'kconst', token: z.token, swizzle: broadcastSwizzle(z.comp), type: { kind: 'vec', size, scalar: 'f32' } },
          temp: false,
        };
      }
      if (argExprs.length === 1 && constNums[0] !== null) {
        const ref = this.scalarConstRef(constNums[0]!);
        return {
          val: { kind: 'kconst', token: ref.token, swizzle: broadcastSwizzle(ref.comp), type: { kind: 'vec', size, scalar: 'f32' } },
          temp: false,
        };
      }
      if (argExprs.length === size && constNums.every((n) => n !== null)) {
        const tok = this.vecConstToken(
          constNums[0] ?? 0,
          constNums[1] ?? 0,
          constNums[2] ?? 0,
          constNums[3] ?? 0,
        );
        return {
          val: { kind: 'kconst', token: tok, swizzle: 'xyzw', type: { kind: 'vec', size, scalar: 'f32' } },
          temp: false,
        };
      }
      const dst = this.allocReg();
      if (argExprs.length === 1) {
        const res = this.compileExpr(argExprs[0]!);
        const m = this.materializeToReg(res.val);
        if (isScalar(m.type)) {
          this.emit(`MOV R${dst}, R${m.reg}.xxxx;`);
        } else {
          this.emit(`MOV R${dst}, R${m.reg};`);
        }
        if (m.owned) this.releaseReg(m.reg);
        if (res.temp) this.releaseVal(res.val);
        return { val: { kind: 'reg', reg: dst, type: { kind: 'vec', size, scalar: 'f32' } }, temp: true };
      }
      // Pack multiple components sequentially
      let compIdx = 0;
      for (const ae of argExprs) {
        const res = this.compileExpr(ae);
        const m = this.materializeToReg(res.val);
        const n = vecSize(m.type) || 1;
        for (let k = 0; k < n && compIdx < size; k++) {
          const dstCh = SWIZZLE_CHARS[compIdx]!;
          const srcCh = SWIZZLE_CHARS[k]!;
          this.emit(`MOV R${dst}.${dstCh}, R${m.reg}.${srcCh};`);
          compIdx++;
        }
        if (m.owned) this.releaseReg(m.reg);
        if (res.temp) this.releaseVal(res.val);
      }
      return { val: { kind: 'reg', reg: dst, type: { kind: 'vec', size, scalar: 'f32' } }, temp: true };
    }

    // Matrix constructors: mat2x2f / mat3x3f / mat4x4f
    const matMatch = /^mat([234])x([234])f?$/.exec(callee);
    if (matMatch) {
      const dim = Number(matMatch[1]) as 2 | 3 | 4;
      const cols: number[] = [];
      if (argExprs.length === dim) {
        for (const ae of argExprs) {
          const res = this.compileExpr(ae);
          const m = this.materializeToReg(res.val);
          const r = this.allocReg();
          this.emit(`MOV R${r}, R${m.reg};`);
          cols.push(r);
          if (m.owned) this.releaseReg(m.reg);
          if (res.temp) this.releaseVal(res.val);
        }
      } else if (argExprs.length === dim * dim) {
        for (let c = 0; c < dim; c++) {
          const r = this.allocReg();
          for (let row = 0; row < dim; row++) {
            const res = this.compileExpr(argExprs[c * dim + row]!);
            const m = this.materializeToReg(res.val);
            this.emit(`MOV R${r}.${SWIZZLE_CHARS[row]!}, R${m.reg}.x;`);
            if (m.owned) this.releaseReg(m.reg);
            if (res.temp) this.releaseVal(res.val);
          }
          cols.push(r);
        }
      } else {
        throw new Error(`mat${dim}x${dim}f expects ${dim} vec args or ${dim * dim} scalar args`);
      }
      return { val: { kind: 'mat', cols, colsCount: dim, rowsCount: dim }, temp: true };
    }

    // User-defined helper function -> inline!
    const userFn = this.fns.get(callee);
    if (userFn) {
      return this.inlineFunction(userFn, argExprs);
    }

    // Built-in WGSL std functions
    return this.compileBuiltin(callee, argExprs);
  }

  private collectUsedIdentsExpr(e: Expr, out: Set<string>) {
    switch (e.kind) {
      case 'ident': out.add(e.name); return;
      case 'unary': this.collectUsedIdentsExpr(e.operand, out); return;
      case 'binary':
        this.collectUsedIdentsExpr(e.left, out);
        this.collectUsedIdentsExpr(e.right, out);
        return;
      case 'member': this.collectUsedIdentsExpr(e.object, out); return;
      case 'index':
        this.collectUsedIdentsExpr(e.object, out);
        this.collectUsedIdentsExpr(e.index, out);
        return;
      case 'call':
        for (const a of e.args) this.collectUsedIdentsExpr(a, out);
        return;
      default: return;
    }
  }

  private collectUsedIdentsStmt(s: Stmt, out: Set<string>) {
    switch (s.kind) {
      case 'var': if (s.init) this.collectUsedIdentsExpr(s.init, out); return;
      case 'assign':
        this.collectUsedIdentsExpr(s.lhs, out);
        this.collectUsedIdentsExpr(s.rhs, out);
        return;
      case 'inc': this.collectUsedIdentsExpr(s.target, out); return;
      case 'if':
        this.collectUsedIdentsExpr(s.cond, out);
        for (const x of s.thenBody) this.collectUsedIdentsStmt(x, out);
        if (s.elseBody) for (const x of s.elseBody) this.collectUsedIdentsStmt(x, out);
        return;
      case 'for':
        if (s.init) this.collectUsedIdentsStmt(s.init, out);
        if (s.cond) this.collectUsedIdentsExpr(s.cond, out);
        if (s.step) this.collectUsedIdentsStmt(s.step, out);
        for (const x of s.body) this.collectUsedIdentsStmt(x, out);
        return;
      case 'while':
        this.collectUsedIdentsExpr(s.cond, out);
        for (const x of s.body) this.collectUsedIdentsStmt(x, out);
        return;
      case 'switch':
        this.collectUsedIdentsExpr(s.expr, out);
        for (const c of s.cases) {
          if (c.selectors) for (const sel of c.selectors) this.collectUsedIdentsExpr(sel, out);
          for (const x of c.body) this.collectUsedIdentsStmt(x, out);
        }
        return;
      case 'return': if (s.value) this.collectUsedIdentsExpr(s.value, out); return;
      case 'expr': this.collectUsedIdentsExpr(s.expr, out); return;
      case 'block': for (const x of s.stmts) this.collectUsedIdentsStmt(x, out); return;
      default: return;
    }
  }

  /** Returns true if stmt contains any `return` statement anywhere inside it. */
  private stmtContainsReturn(s: Stmt): boolean {
    switch (s.kind) {
      case 'return': return true;
      case 'block': return s.stmts.some((x) => this.stmtContainsReturn(x));
      case 'if':
        return (
          s.thenBody.some((x) => this.stmtContainsReturn(x)) ||
          (s.elseBody ? s.elseBody.some((x) => this.stmtContainsReturn(x)) : false)
        );
      case 'for':
      case 'while':
        return s.body.some((x) => this.stmtContainsReturn(x));
      case 'switch':
        return s.cases.some((c) => c.body.some((x) => this.stmtContainsReturn(x)));
      default:
        return false;
    }
  }

  /** Returns true if a function body has any conditional or non-trailing return. */
  private bodyHasEarlyReturn(stmts: Stmt[]): boolean {
    for (let i = 0; i < stmts.length; i++) {
      const s = stmts[i]!;
      if (s.kind === 'return') {
        if (i < stmts.length - 1) return true;
      } else if (this.stmtContainsReturn(s)) {
        return true;
      }
    }
    return false;
  }

  /** Returns true if stmt contains a `continue` targeting the CURRENT loop (does not descend into nested loops). */
  private stmtContainsContinue(s: Stmt): boolean {
    switch (s.kind) {
      case 'continue': return true;
      case 'block': return s.stmts.some((x) => this.stmtContainsContinue(x));
      case 'if':
        return (
          s.thenBody.some((x) => this.stmtContainsContinue(x)) ||
          (s.elseBody ? s.elseBody.some((x) => this.stmtContainsContinue(x)) : false)
        );
      case 'switch':
        return s.cases.some((c) => c.body.some((x) => this.stmtContainsContinue(x)));
      default:
        return false;
    }
  }

  /** Compile a statement sequence with per-statement liveness-based dead register reclamation
   *  and structured guards for early-return and loop-continue. */
  private compileStmtList(stmts: Stmt[], allowReclaim: boolean) {
    const lastUse = new Map<string, number>();
    if (allowReclaim) {
      for (let i = 0; i < stmts.length; i++) {
        const used = new Set<string>();
        this.collectUsedIdentsStmt(stmts[i]!, used);
        for (const name of used) lastUse.set(name, i);
      }
    }
    const topScope = this.scopes[this.scopes.length - 1]!;
    const curContFlag = this.continueStack.length > 0 ? this.continueStack[this.continueStack.length - 1]! : null;

    for (let i = 0; i < stmts.length; i++) {
      const s = stmts[i]!;
      this.compileStmt(s);

      // Direct unconditional return or continue makes remaining statements in THIS list unreachable
      if (s.kind === 'return' || s.kind === 'continue') {
        break;
      }
      // Fast-path non-structured inline function return
      if (this.returnTarget && !this.returnTarget.structured && this.returnTarget.hasReturn) {
        break;
      }

      if (allowReclaim) {
        for (const [name, val] of [...topScope.entries()]) {
          const lu = lastUse.get(name) ?? -1;
          if (lu <= i) {
            this.releaseVal(val);
            topScope.delete(name);
          }
        }
      }

      // If this compound statement may have executed an early return or loop continue,
      // guard all remaining statements in this block so they are skipped when flag >= 0.5!
      const hasRemaining = i + 1 < stmts.length;
      if (hasRemaining) {
        const retFlag =
          this.returnTarget?.structured && this.returnTarget.flagReg !== undefined && this.stmtContainsReturn(s)
            ? this.returnTarget.flagReg
            : null;
        const contFlag = curContFlag !== null && this.stmtContainsContinue(s) ? curContFlag : null;

        if (retFlag !== null || contFlag !== null) {
          if (retFlag !== null && contFlag !== null) {
            const skip = this.allocReg();
            this.emit(`MAX R${skip}.x, R${retFlag}.x, R${contFlag}.x;`);
            this.emitOp2('ADDC', 'RC.x', `R${skip}.x`, `-${this.scalarConstSrc(0.5)}`);
            this.releaseReg(skip);
          } else {
            const flag = retFlag !== null ? retFlag : contFlag!;
            this.emitOp2('ADDC', 'RC.x', `R${flag}.x`, `-${this.scalarConstSrc(0.5)}`);
          }
          this.emit('IF LT.x;');
          this.pushScope();
          this.compileStmtList(stmts.slice(i + 1), false);
          this.popScope();
          this.emit('ENDIF;');
          break;
        }
      }
    }
  }

  private inlineFunction(fn: FnDecl, argExprs: Expr[]): { val: RegVal; temp: boolean } {
    const evalArgs = argExprs.map((ae) => this.compileExpr(ae));
    this.pushScope();
    for (let i = 0; i < fn.params.length; i++) {
      const p = fn.params[i]!;
      const arg = evalArgs[i]!;
      const copy = this.cloneVal(arg.val);
      this.defineLocal(p.name, copy);
      this.releaseVal(copy);
    }
    for (const a of evalArgs) {
      if (a.temp) this.releaseVal(a.val);
    }

    const prevReturn = this.returnTarget;
    const prevLoopDepth = this.loopDepth;
    const prevContStack = this.continueStack;
    this.loopDepth = 0;
    this.continueStack = [];

    const useStructured = this.stage === 'fragment' && this.bodyHasEarlyReturn(fn.body);
    let retFlagReg: number | undefined;
    let preAllocRet: RegVal | null = null;
    if (useStructured) {
      retFlagReg = this.allocReg();
      this.emit(`MOV R${retFlagReg}, ${this.scalarConstSrc(0.0)};`);
      if (fn.returnType.kind !== 'void') {
        preAllocRet = this.zeroVal(fn.returnType);
      }
      this.returnTarget = { val: preAllocRet, hasReturn: false, flagReg: retFlagReg, structured: true };
    } else {
      this.returnTarget = { val: null, hasReturn: false };
    }

    this.compileStmtList(fn.body, true);

    const retVal = this.returnTarget.val;
    if (retFlagReg !== undefined) this.releaseReg(retFlagReg);
    this.returnTarget = prevReturn;
    this.loopDepth = prevLoopDepth;
    this.continueStack = prevContStack;
    this.popScope();

    if (!retVal) {
      return { val: { kind: 'reg', reg: this.allocReg(), type: { kind: 'void' } }, temp: true };
    }
    return { val: retVal, temp: true };
  }

  private compileBuiltin(name: string, argExprs: Expr[]): { val: RegVal; temp: boolean } {
    // textureSample(tex, samp, uvOrDir)
    if (name === 'textureSample') {
      if (argExprs[0]?.kind !== 'ident') throw new Error('textureSample arg 0 must be texture ident');
      const texName = argExprs[0].name;
      const tb = this.textures.find((t) => t.name === texName);
      if (!tb) throw new Error(`Unknown texture '${texName}'`);
      const uvRes = this.compileExpr(argExprs[2]!);
      const uvm = this.materializeToReg(uvRes.val);
      const dst = this.allocReg();
      this.emit(`TEX R${dst}, R${uvm.reg}, texture[${tb.unit}], ${tb.dim};`);
      if (uvm.owned) this.releaseReg(uvm.reg);
      if (uvRes.temp) this.releaseVal(uvRes.val);
      return { val: { kind: 'reg', reg: dst, type: { kind: 'vec', size: 4, scalar: 'f32' } }, temp: true };
    }

    // textureSampleLevel(tex, samp, uvOrDir, lod) -> NV40 FP2.0 TXL
    if (name === 'textureSampleLevel') {
      if (argExprs[0]?.kind !== 'ident') throw new Error('textureSampleLevel arg 0 must be texture ident');
      const texName = argExprs[0].name;
      const tb = this.textures.find((t) => t.name === texName);
      if (!tb) throw new Error(`Unknown texture '${texName}'`);
      const uvRes = this.compileExpr(argExprs[2]!);
      const uvm = this.materializeToReg(uvRes.val);
      const lodRes = this.compileExpr(argExprs[3]!);
      const lodm = this.materializeToReg(lodRes.val);
      const coord = this.allocReg();
      const dst = this.allocReg();
      if (tb.dim === 'CUBE' || tb.dim === '3D') {
        this.emit(`MOV R${coord}.xyz, R${uvm.reg};`);
      } else {
        this.emit(`MOV R${coord}.xy, R${uvm.reg};`);
        this.emit(`MOV R${coord}.z, ${this.scalarConstSrc(0.0)};`);
      }
      this.emit(`MOV R${coord}.w, R${lodm.reg}.x;`);
      this.emit(`TXL R${dst}, R${coord}, texture[${tb.unit}], ${tb.dim};`);
      this.releaseReg(coord);
      if (lodm.owned) this.releaseReg(lodm.reg);
      if (lodRes.temp) this.releaseVal(lodRes.val);
      if (uvm.owned) this.releaseReg(uvm.reg);
      if (uvRes.temp) this.releaseVal(uvRes.val);
      return { val: { kind: 'reg', reg: dst, type: { kind: 'vec', size: 4, scalar: 'f32' } }, temp: true };
    }

    const evals = argExprs.map((e) => this.compileExpr(e));
    const mats = evals.map((ev) => this.materializeToReg(ev.val));
    const cleanup = () => {
      mats.forEach((m) => { if (m.owned) this.releaseReg(m.reg); });
      evals.forEach((ev) => { if (ev.temp) this.releaseVal(ev.val); });
    };

    const a = mats[0]!;
    const aType = a.type;
    const aN = vecSize(aType) || 1;
    const dst = this.allocReg();

    const perComp = (fn: (ch: string) => void, count = aN) => {
      for (let i = 0; i < count; i++) fn(SWIZZLE_CHARS[i]!);
    };

    switch (name) {
      case 'abs':
        this.emit(`MOV R${dst}, |R${a.reg}|;`);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      case 'floor':
        this.emit(`FLR R${dst}, R${a.reg};`);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      case 'ceil': {
        const tmp = this.allocReg();
        this.emit(`MOV R${tmp}, -R${a.reg};`);
        this.emit(`FLR R${tmp}, R${tmp};`);
        this.emit(`MOV R${dst}, -R${tmp};`);
        this.releaseReg(tmp);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      }
      case 'round': {
        const tmp = this.allocReg();
        this.emitOp2('ADD', `R${tmp}`, `R${a.reg}`, this.scalarConstSrc(0.5));
        this.emit(`FLR R${dst}, R${tmp};`);
        this.releaseReg(tmp);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      }
      case 'fract':
        this.emit(`FRC R${dst}, R${a.reg};`);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      case 'dpdx':
      case 'dpdxCoarse':
      case 'dpdxFine': {
        if (this.stage !== 'fragment') throw new Error(`${name} is only supported in fragment stage`);
        this.emit(`DDX R${dst}, R${a.reg};`);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      }
      case 'dpdy':
      case 'dpdyCoarse':
      case 'dpdyFine': {
        if (this.stage !== 'fragment') throw new Error(`${name} is only supported in fragment stage`);
        this.emit(`DDY R${dst}, R${a.reg};`);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      }
      case 'fwidth':
      case 'fwidthCoarse':
      case 'fwidthFine': {
        if (this.stage !== 'fragment') throw new Error(`${name} is only supported in fragment stage`);
        const dx = this.allocReg();
        const dy = this.allocReg();
        this.emit(`DDX R${dx}, R${a.reg};`);
        this.emit(`DDY R${dy}, R${a.reg};`);
        this.emit(`ADD R${dst}, |R${dx}|, |R${dy}|;`);
        this.releaseReg(dy);
        this.releaseReg(dx);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      }
      case 'any': {
        if (aN <= 1) {
          this.emit(`MOV R${dst}, R${a.reg}.xxxx;`);
        } else {
          this.emit(`MAX R${dst}.x, R${a.reg}.x, R${a.reg}.y;`);
          if (aN >= 3) this.emit(`MAX R${dst}.x, R${dst}.x, R${a.reg}.z;`);
          if (aN >= 4) this.emit(`MAX R${dst}.x, R${dst}.x, R${a.reg}.w;`);
          this.emit(`MOV R${dst}, R${dst}.xxxx;`);
        }
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: { kind: 'scalar', scalar: 'bool' } }, temp: true };
      }
      case 'all': {
        if (aN <= 1) {
          this.emit(`MOV R${dst}, R${a.reg}.xxxx;`);
        } else {
          this.emit(`MIN R${dst}.x, R${a.reg}.x, R${a.reg}.y;`);
          if (aN >= 3) this.emit(`MIN R${dst}.x, R${dst}.x, R${a.reg}.z;`);
          if (aN >= 4) this.emit(`MIN R${dst}.x, R${dst}.x, R${a.reg}.w;`);
          this.emit(`MOV R${dst}, R${dst}.xxxx;`);
        }
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: { kind: 'scalar', scalar: 'bool' } }, temp: true };
      }
      case 'saturate': {
        const z = this.scalarConstSrc(0.0);
        const o = this.scalarConstSrc(1.0);
        this.emitOp2('MAX', `R${dst}`, `R${a.reg}`, z);
        this.emitOp2('MIN', `R${dst}`, `R${dst}`, o);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      }
      case 'min':
      case 'max': {
        const b = mats[1]!;
        const outT = vecSize(a.type) >= vecSize(b.type) ? a.type : b.type;
        const aS = isScalar(a.type) ? `R${a.reg}.xxxx` : `R${a.reg}`;
        const bS = isScalar(b.type) ? `R${b.reg}.xxxx` : `R${b.reg}`;
        this.emit(`${name.toUpperCase()} R${dst}, ${aS}, ${bS};`);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: outT }, temp: true };
      }
      case 'clamp': {
        const lo = mats[1]!;
        const hi = mats[2]!;
        const loS = isScalar(lo.type) ? `R${lo.reg}.xxxx` : `R${lo.reg}`;
        const hiS = isScalar(hi.type) ? `R${hi.reg}.xxxx` : `R${hi.reg}`;
        this.emit(`MAX R${dst}, R${a.reg}, ${loS};`);
        this.emit(`MIN R${dst}, R${dst}, ${hiS};`);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      }
      case 'mix': {
        const b = mats[1]!;
        const t = mats[2]!;
        const outT = vecSize(a.type) >= vecSize(b.type) ? a.type : b.type;
        const aS = isScalar(a.type) ? `R${a.reg}.xxxx` : `R${a.reg}`;
        const bS = isScalar(b.type) ? `R${b.reg}.xxxx` : `R${b.reg}`;
        const tS = isScalar(t.type) ? `R${t.reg}.xxxx` : `R${t.reg}`;
        this.emitMix(dst, 'xyzw', aS, bS, tS);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: outT }, temp: true };
      }
      case 'select': {
        // WGSL: select(falseVal, trueVal, cond)
        const fVal = mats[0]!;
        const tVal = mats[1]!;
        const cond = mats[2]!;
        const outT = vecSize(fVal.type) >= vecSize(tVal.type) ? fVal.type : tVal.type;
        const fS = isScalar(fVal.type) ? `R${fVal.reg}.xxxx` : `R${fVal.reg}`;
        const tS = isScalar(tVal.type) ? `R${tVal.reg}.xxxx` : `R${tVal.reg}`;
        const cS = isScalar(cond.type) ? `R${cond.reg}.xxxx` : `R${cond.reg}`;
        this.emitMix(dst, 'xyzw', fS, tS, cS);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: outT }, temp: true };
      }
      case 'step': {
        const edge = mats[0]!;
        const x = mats[1]!;
        const eS = isScalar(edge.type) ? `R${edge.reg}.xxxx` : `R${edge.reg}`;
        this.emit(`SGE R${dst}, R${x.reg}, ${eS};`);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: x.type }, temp: true };
      }
      case 'smoothstep': {
        const e0 = mats[0]!;
        const e1 = mats[1]!;
        const x = mats[2]!;
        const diff = this.allocReg();
        const inv = this.allocReg();
        const t = this.allocReg();
        const e0S = isScalar(e0.type) ? `R${e0.reg}.xxxx` : `R${e0.reg}`;
        const e1S = isScalar(e1.type) ? `R${e1.reg}.xxxx` : `R${e1.reg}`;
        const n = vecSize(x.type) || 1;
        this.emit(`ADD R${diff}, ${e1S}, -${e0S};`);
        perComp((ch) => this.emit(`RCP R${inv}.${ch}, R${diff}.${ch};`), n);
        this.emit(`ADD R${t}, R${x.reg}, -${e0S};`);
        this.emit(`MUL R${t}, R${t}, R${inv};`);
        this.emitOp2('MAX', `R${t}`, `R${t}`, this.scalarConstSrc(0.0));
        this.emitOp2('MIN', `R${t}`, `R${t}`, this.scalarConstSrc(1.0));
        // t * t * (3 - 2 * t)
        const c3 = this.scalarConstSrc(3.0);
        const cm2 = this.scalarConstSrc(-2.0);
        this.emitOp3('MAD', `R${diff}`, `R${t}`, cm2, c3);
        this.emit(`MUL R${dst}, R${t}, R${t};`);
        this.emit(`MUL R${dst}, R${dst}, R${diff};`);
        this.releaseReg(t);
        this.releaseReg(inv);
        this.releaseReg(diff);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: x.type }, temp: true };
      }
      case 'sin':
      case 'cos': {
        const op = name.toUpperCase();
        perComp((ch) => this.emit(`${op} R${dst}.${ch}, R${a.reg}.${ch};`));
        if (aN === 1) this.emit(`MOV R${dst}, R${dst}.xxxx;`);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      }
      case 'exp2':
      case 'log2': {
        const op = name === 'exp2' ? 'EX2' : 'LG2';
        perComp((ch) => this.emit(`${op} R${dst}.${ch}, R${a.reg}.${ch};`));
        if (aN === 1) this.emit(`MOV R${dst}, R${dst}.xxxx;`);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      }
      case 'exp': {
        const tmp = this.allocReg();
        this.emitOp2('MUL', `R${tmp}`, `R${a.reg}`, this.scalarConstSrc(1.44269504));
        perComp((ch) => this.emit(`EX2 R${dst}.${ch}, R${tmp}.${ch};`));
        if (aN === 1) this.emit(`MOV R${dst}, R${dst}.xxxx;`);
        this.releaseReg(tmp);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      }
      case 'log': {
        const tmp = this.allocReg();
        const eps = this.scalarConstSrc(1e-6);
        this.emitOp2('MAX', `R${tmp}`, `R${a.reg}`, eps);
        perComp((ch) => this.emit(`LG2 R${tmp}.${ch}, R${tmp}.${ch};`));
        this.emitOp2('MUL', `R${dst}`, `R${tmp}`, this.scalarConstSrc(0.69314718));
        if (aN === 1) this.emit(`MOV R${dst}, R${dst}.xxxx;`);
        this.releaseReg(tmp);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      }
      case 'pow': {
        const b = mats[1]!;
        const n = Math.max(vecSize(a.type), vecSize(b.type), 1);
        const outT = vecSize(a.type) >= vecSize(b.type) ? a.type : b.type;
        const safe = this.allocReg();
        this.emitOp2('MAX', `R${safe}`, `R${a.reg}`, this.scalarConstSrc(1e-6));
        if (this.stage === 'fragment') {
          perComp((ch) => {
            const aCh = isScalar(a.type) ? 'x' : ch;
            const bCh = isScalar(b.type) ? 'x' : ch;
            this.emit(`POW R${dst}.${ch}, R${safe}.${aCh}, R${b.reg}.${bCh};`);
          }, n);
        } else {
          const lg = this.allocReg();
          perComp((ch) => {
            const aCh = isScalar(a.type) ? 'x' : ch;
            const bCh = isScalar(b.type) ? 'x' : ch;
            this.emit(`LG2 R${lg}.${ch}, R${safe}.${aCh};`);
            this.emit(`MUL R${lg}.${ch}, R${lg}.${ch}, R${b.reg}.${bCh};`);
            this.emit(`EX2 R${dst}.${ch}, R${lg}.${ch};`);
          }, n);
          this.releaseReg(lg);
        }
        if (n === 1) this.emit(`MOV R${dst}, R${dst}.xxxx;`);
        this.releaseReg(safe);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: outT }, temp: true };
      }
      case 'sqrt': {
        const tmp = this.allocReg();
        const eps = this.scalarConstSrc(1e-12);
        this.emitOp2('MAX', `R${tmp}`, `R${a.reg}`, eps);
        perComp((ch) => {
          this.emit(`RSQ R${dst}.${ch}, R${tmp}.${ch};`);
          this.emit(`MUL R${dst}.${ch}, R${tmp}.${ch}, R${dst}.${ch};`);
        });
        if (aN === 1) this.emit(`MOV R${dst}, R${dst}.xxxx;`);
        this.releaseReg(tmp);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      }
      case 'sign': {
        const p = this.allocReg();
        const n = this.allocReg();
        const z = this.scalarConstSrc(0.0);
        this.emitOp2('SLT', `R${p}`, z, `R${a.reg}`);
        this.emitOp2('SLT', `R${n}`, `R${a.reg}`, z);
        this.emit(`ADD R${dst}, R${p}, -R${n};`);
        this.releaseReg(n);
        this.releaseReg(p);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      }
      case 'tanh': {
        // Safe tanh: (exp2(clamp(2x,-16,16)*log2e) - 1) / (e2x + 1)
        const t = this.allocReg();
        const e2x = this.allocReg();
        const den = this.allocReg();
        this.emitOp2('MUL', `R${t}`, `R${a.reg}`, this.scalarConstSrc(2.0));
        this.emitOp2('MAX', `R${t}`, `R${t}`, this.scalarConstSrc(-16.0));
        this.emitOp2('MIN', `R${t}`, `R${t}`, this.scalarConstSrc(16.0));
        this.emitOp2('MUL', `R${t}`, `R${t}`, this.scalarConstSrc(1.44269504));
        perComp((ch) => this.emit(`EX2 R${e2x}.${ch}, R${t}.${ch};`));
        this.emitOp2('ADD', `R${t}`, `R${e2x}`, this.scalarConstSrc(-1.0));
        this.emitOp2('ADD', `R${den}`, `R${e2x}`, this.scalarConstSrc(1.0));
        perComp((ch) => this.emit(`RCP R${den}.${ch}, R${den}.${ch};`));
        this.emit(`MUL R${dst}, R${t}, R${den};`);
        if (aN === 1) this.emit(`MOV R${dst}, R${dst}.xxxx;`);
        this.releaseReg(den);
        this.releaseReg(e2x);
        this.releaseReg(t);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      }
      case 'dot': {
        const b = mats[1]!;
        const n = vecSize(a.type) || 1;
        if (n === 4) {
          this.emit(`DP4 R${dst}, R${a.reg}, R${b.reg};`);
        } else if (n === 3) {
          this.emit(`DP3 R${dst}, R${a.reg}, R${b.reg};`);
        } else if (n === 2) {
          const t = this.allocReg();
          this.emit(`MUL R${t}.xy, R${a.reg}, R${b.reg};`);
          this.emit(`ADD R${dst}, R${t}.xxxx, R${t}.yyyy;`);
          this.releaseReg(t);
        } else {
          this.emit(`MUL R${dst}, R${a.reg}.xxxx, R${b.reg}.xxxx;`);
        }
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: { kind: 'scalar', scalar: 'f32' } }, temp: true };
      }
      case 'cross': {
        const b = mats[1]!;
        const t = this.allocReg();
        this.emit(`MUL R${t}.xyz, R${a.reg}.yzxw, R${b.reg}.zxyw;`);
        this.emit(`MAD R${dst}.xyz, -R${a.reg}.zxyw, R${b.reg}.yzxw, R${t};`);
        this.releaseReg(t);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: { kind: 'vec', size: 3, scalar: 'f32' } }, temp: true };
      }
      case 'length': {
        const d2 = this.allocReg();
        const rsq = this.allocReg();
        if (aN === 4) this.emit(`DP4 R${d2}.x, R${a.reg}, R${a.reg};`);
        else if (aN === 3) this.emit(`DP3 R${d2}.x, R${a.reg}, R${a.reg};`);
        else if (aN === 2) {
          this.emit(`MUL R${d2}.xy, R${a.reg}, R${a.reg};`);
          this.emit(`ADD R${d2}.x, R${d2}.x, R${d2}.y;`);
        } else {
          this.emit(`MOV R${dst}, |R${a.reg}.xxxx|;`);
          this.releaseReg(rsq);
          this.releaseReg(d2);
          cleanup();
          return { val: { kind: 'reg', reg: dst, type: { kind: 'scalar', scalar: 'f32' } }, temp: true };
        }
        this.emitOp2('MAX', `R${d2}.x`, `R${d2}.x`, this.scalarConstSrc(1e-12));
        this.emit(`RSQ R${rsq}.x, R${d2}.x;`);
        this.emit(`MUL R${dst}, R${d2}.xxxx, R${rsq}.xxxx;`);
        this.releaseReg(rsq);
        this.releaseReg(d2);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: { kind: 'scalar', scalar: 'f32' } }, temp: true };
      }
      case 'distance': {
        const b = mats[1]!;
        const diff = this.allocReg();
        const d2 = this.allocReg();
        const rsq = this.allocReg();
        this.emit(`ADD R${diff}, R${a.reg}, -R${b.reg};`);
        if (aN === 4) this.emit(`DP4 R${d2}.x, R${diff}, R${diff};`);
        else if (aN === 3) this.emit(`DP3 R${d2}.x, R${diff}, R${diff};`);
        else {
          this.emit(`MUL R${d2}.xy, R${diff}, R${diff};`);
          this.emit(`ADD R${d2}.x, R${d2}.x, R${d2}.y;`);
        }
        this.emitOp2('MAX', `R${d2}.x`, `R${d2}.x`, this.scalarConstSrc(1e-12));
        this.emit(`RSQ R${rsq}.x, R${d2}.x;`);
        this.emit(`MUL R${dst}, R${d2}.xxxx, R${rsq}.xxxx;`);
        this.releaseReg(rsq);
        this.releaseReg(d2);
        this.releaseReg(diff);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: { kind: 'scalar', scalar: 'f32' } }, temp: true };
      }
      case 'normalize': {
        const d2 = this.allocReg();
        const rsq = this.allocReg();
        if (aN === 4) this.emit(`DP4 R${d2}.x, R${a.reg}, R${a.reg};`);
        else if (aN === 3) this.emit(`DP3 R${d2}.x, R${a.reg}, R${a.reg};`);
        else {
          this.emit(`MUL R${d2}.xy, R${a.reg}, R${a.reg};`);
          this.emit(`ADD R${d2}.x, R${d2}.x, R${d2}.y;`);
        }
        this.emitOp2('MAX', `R${d2}.x`, `R${d2}.x`, this.scalarConstSrc(1e-12));
        this.emit(`RSQ R${rsq}.x, R${d2}.x;`);
        this.emit(`MUL R${dst}, R${a.reg}, R${rsq}.xxxx;`);
        this.releaseReg(rsq);
        this.releaseReg(d2);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      }
      case 'reflect': {
        // I - 2 * dot(N, I) * N
        const nrm = mats[1]!;
        const d = this.allocReg();
        this.emit(`DP3 R${d}.x, R${a.reg}, R${nrm.reg};`);
        this.emitOp2('MUL', `R${d}.x`, `R${d}.x`, this.scalarConstSrc(-2.0));
        this.emit(`MAD R${dst}, R${nrm.reg}, R${d}.xxxx, R${a.reg};`);
        this.releaseReg(d);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      }
      case 'atan2': {
        // Accurate branchless atan2(y, x) minimax approximation (error < 0.0004 rad)
        const y = mats[0]!;
        const x = mats[1]!;
        const ax = this.allocReg();
        const ay = this.allocReg();
        const t = this.allocReg();
        const r = this.allocReg();
        // ax = abs(x), ay = abs(y)
        this.emit(`MOV R${ax}.x, |R${x.reg}.x|;`);
        this.emit(`MOV R${ay}.x, |R${y.reg}.x|;`);
        // mn = min(ax, ay), mx = max(ax, ay) + 1e-7
        this.emit(`MIN R${t}.x, R${ax}.x, R${ay}.x;`);
        this.emit(`MAX R${t}.y, R${ax}.x, R${ay}.x;`);
        this.emitOp2('ADD', `R${t}.y`, `R${t}.y`, this.scalarConstSrc(1e-7));
        this.emit(`RCP R${t}.z, R${t}.y;`);
        // a = mn / mx  in [0, 1]
        this.emit(`MUL R${t}.x, R${t}.x, R${t}.z;`);
        // s = a * a
        this.emit(`MUL R${t}.y, R${t}.x, R${t}.x;`);
        // poly: r = ((-0.0464964749 * s + 0.15931422) * s - 0.327622764) * s * a + a
        this.emitOp3('MAD', `R${r}.x`, `R${t}.y`, this.scalarConstSrc(-0.0464965), this.scalarConstSrc(0.1593142));
        this.emitOp3('MAD', `R${r}.x`, `R${r}.x`, `R${t}.y`, this.scalarConstSrc(-0.3276228));
        this.emit(`MUL R${r}.x, R${r}.x, R${t}.y;`);
        this.emit(`MAD R${r}.x, R${r}.x, R${t}.x, R${t}.x;`);
        // if ay > ax: r = pi/2 - r
        this.emit(`SLT R${t}.z, R${ax}.x, R${ay}.x;`);
        this.emitOp2('ADD', `R${t}.w`, this.scalarConstSrc(1.5707963), `-R${r}.x`);
        this.emitMix(r, 'x', `R${r}.x`, `R${t}.w`, `R${t}.z`);
        // if x < 0: r = pi - r
        this.emitOp2('SLT', `R${t}.z`, `R${x.reg}.x`, this.scalarConstSrc(0.0));
        this.emitOp2('ADD', `R${t}.w`, this.scalarConstSrc(3.1415927), `-R${r}.x`);
        this.emitMix(r, 'x', `R${r}.x`, `R${t}.w`, `R${t}.z`);
        // if y < 0: r = -r
        this.emitOp2('SLT', `R${t}.z`, `R${y.reg}.x`, this.scalarConstSrc(0.0));
        this.emit(`MOV R${t}.w, -R${r}.x;`);
        this.emitMix(dst, 'x', `R${r}.x`, `R${t}.w`, `R${t}.z`);
        this.emit(`MOV R${dst}, R${dst}.xxxx;`);
        this.releaseReg(r);
        this.releaseReg(t);
        this.releaseReg(ay);
        this.releaseReg(ax);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: { kind: 'scalar', scalar: 'f32' } }, temp: true };
      }
      case 'gt':
      case 'lt':
      case 'ge':
      case 'le':
      case 'eq':
      case 'ne': {
        const b = mats[1]!;
        const aS = isScalar(a.type) ? `R${a.reg}.xxxx` : `R${a.reg}`;
        const bS = isScalar(b.type) ? `R${b.reg}.xxxx` : `R${b.reg}`;
        if (name === 'gt') this.emit(`SLT R${dst}, ${bS}, ${aS};`);
        else if (name === 'lt') this.emit(`SLT R${dst}, ${aS}, ${bS};`);
        else if (name === 'ge') this.emit(`SGE R${dst}, ${aS}, ${bS};`);
        else if (name === 'le') this.emit(`SGE R${dst}, ${bS}, ${aS};`);
        else if (name === 'eq') this.emit(`SEQ R${dst}, ${aS}, ${bS};`);
        else this.emit(`SNE R${dst}, ${aS}, ${bS};`);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      }
      case 'bitcast': {
        this.emit(`MOV R${dst}, R${a.reg};`);
        cleanup();
        return { val: { kind: 'reg', reg: dst, type: aType }, temp: true };
      }
      default:
        throw new Error(`Unsupported WGSL builtin '${name}' in NV40 codegen`);
    }
  }

  private zeroVal(t: WgslType): RegVal {
    if (t.kind === 'struct') {
      const st = this.structs.get(t.name)!;
      const fields = new Map<string, RegVal>();
      for (const f of st.fields) fields.set(f.name, this.zeroVal(f.type));
      return { kind: 'struct', structName: st.name, fields };
    }
    if (t.kind === 'mat') {
      const z = this.scalarConstRef(0);
      const cols: number[] = [];
      for (let c = 0; c < t.cols; c++) {
        const r = this.allocReg();
        this.emit(`MOV R${r}, ${z.token}.${broadcastSwizzle(z.comp)};`);
        cols.push(r);
      }
      return { kind: 'mat', cols, colsCount: t.cols, rowsCount: t.rows };
    }
    const r = this.allocReg();
    const z = this.scalarConstRef(0);
    this.emit(`MOV R${r}, ${z.token}.${broadcastSwizzle(z.comp)};`);
    return { kind: 'reg', reg: r, type: t };
  }

  private compileStmt(stmt: Stmt) {
    switch (stmt.kind) {
      case 'block':
        this.pushScope();
        this.compileStmtList(stmt.stmts, false);
        this.popScope();
        return;

      case 'var': {
        if (stmt.init) {
          const res = this.compileExpr(stmt.init);
          let own: RegVal;
          if (stmt.mutable && (res.val.kind === 'kconst' || res.val.kind === 'const' || res.val.kind === 'in')) {
            const m = this.materializeToReg(res.val);
            own = { kind: 'reg', reg: m.reg, type: m.type };
          } else {
            own = res.temp ? res.val : this.cloneVal(res.val);
          }
          this.defineLocal(stmt.name, own);
          this.releaseVal(own);
        } else if (stmt.type) {
          const z = this.zeroVal(stmt.type);
          this.defineLocal(stmt.name, z);
          this.releaseVal(z);
        } else {
          const z = this.zeroVal({ kind: 'scalar', scalar: 'f32' });
          this.defineLocal(stmt.name, z);
          this.releaseVal(z);
        }
        return;
      }

      case 'inc': {
        const one: Expr = { kind: 'number', value: 1 };
        const rhs: Expr = { kind: 'binary', op: stmt.delta > 0 ? '+' : '-', left: stmt.target, right: one };
        this.compileStmt({ kind: 'assign', op: '=', lhs: stmt.target, rhs });
        return;
      }

      case 'assign': {
        const effectiveRhs: Expr =
          stmt.op === '='
            ? stmt.rhs
            : { kind: 'binary', op: stmt.op[0]!, left: stmt.lhs, right: stmt.rhs };
        const rhsRes = this.compileExpr(effectiveRhs);
        this.assignToLhs(stmt.lhs, rhsRes.val);
        if (rhsRes.temp) this.releaseVal(rhsRes.val);
        return;
      }

      case 'if': {
        if (this.stage !== 'fragment') {
          throw new Error('Dynamic if/else is currently supported in FP2.0 fragment stage');
        }
        const condRes = this.compileExpr(stmt.cond);
        const cm = this.materializeToReg(condRes.val);
        this.emitOp2('ADDC', 'RC.x', `R${cm.reg}.x`, `-${this.scalarConstSrc(0.5)}`);
        if (cm.owned) this.releaseReg(cm.reg);
        if (condRes.temp) this.releaseVal(condRes.val);
        this.emit('IF GT.x;');
        this.pushScope();
        this.compileStmtList(stmt.thenBody, false);
        this.popScope();
        if (stmt.elseBody && stmt.elseBody.length > 0) {
          this.emit('ELSE;');
          this.pushScope();
          this.compileStmtList(stmt.elseBody, false);
          this.popScope();
        }
        this.emit('ENDIF;');
        return;
      }

      case 'switch': {
        if (this.stage !== 'fragment') {
          throw new Error('switch is currently supported in FP2.0 fragment stage');
        }
        // Lower switch(expr) { case a, b: ... default: ... } -> if / else if / else
        const swVarName = `__sw_${this.switchCounter++}`;
        const swIdent: Expr = { kind: 'ident', name: swVarName };
        const nonDefaults = stmt.cases.filter((c) => c.selectors !== null && c.selectors.length > 0);
        const defaultCase = stmt.cases.find((c) => c.selectors === null);

        // Strip trailing/top-level break statements in case body (including inside braces)
        const stripSwitchBreak = (body: Stmt[]): Stmt[] => {
          const out: Stmt[] = [];
          for (const s of body) {
            if (s.kind === 'break') break;
            if (s.kind === 'block') {
              out.push({ kind: 'block', stmts: stripSwitchBreak(s.stmts) });
            } else {
              out.push(s);
            }
          }
          return out;
        };

        let chain: Stmt[] | null = defaultCase ? stripSwitchBreak(defaultCase.body) : null;
        for (let i = nonDefaults.length - 1; i >= 0; i--) {
          const c = nonDefaults[i]!;
          let cond: Expr = { kind: 'binary', op: '==', left: swIdent, right: c.selectors![0]! };
          for (let k = 1; k < c.selectors!.length; k++) {
            cond = {
              kind: 'binary',
              op: '||',
              left: cond,
              right: { kind: 'binary', op: '==', left: swIdent, right: c.selectors![k]! },
            };
          }
          chain = [{ kind: 'if', cond, thenBody: stripSwitchBreak(c.body), elseBody: chain }];
        }

        this.pushScope();
        this.compileStmt({ kind: 'var', name: swVarName, mutable: false, type: null, init: stmt.expr });
        if (chain) {
          this.compileStmtList(chain, false);
        }
        this.popScope();
        return;
      }

      case 'for': {
        if (this.stage !== 'fragment') {
          throw new Error('for loops are currently supported in FP2.0 fragment stage');
        }
        this.hasLoops = true;
        this.pushScope();
        if (stmt.init) this.compileStmt(stmt.init);

        // Determine loop upper bound: either compile-time constant or runtime expression
        let staticCount: number | null = null;
        let dynamicBoundExpr: Expr | null = null;
        let loopVarName: string | null = null;

        if (stmt.cond && stmt.cond.kind === 'binary' && (stmt.cond.op === '<' || stmt.cond.op === '<=')) {
          if (stmt.cond.left.kind === 'ident') loopVarName = stmt.cond.left.name;
          const c = this.evalConstExpr(stmt.cond.right);
          if (c !== null) {
            staticCount = stmt.cond.op === '<=' ? c + 1 : c;
          } else {
            dynamicBoundExpr = stmt.cond.right;
          }
        }

        const cap = staticCount !== null
          ? Math.min(staticCount, this.maxLoopSteps)
          : Math.min(200, this.maxLoopSteps);

        const hasCont = stmt.body.some((x) => this.stmtContainsContinue(x));
        const contFlagReg = hasCont ? this.allocReg() : null;

        const loopToken = this.loopConstToken(cap);
        this.emit(`LOOP ${loopToken};`);

        if (dynamicBoundExpr && loopVarName) {
          const lv = this.lookupLocal(loopVarName);
          if (lv && lv.kind === 'reg') {
            const bRes = this.compileExpr(dynamicBoundExpr);
            const bm = this.materializeToReg(bRes.val);
            this.emit(`ADDC RC.x, R${lv.reg}.x, -R${bm.reg}.x;`);
            this.emit('IF GE.x;');
            this.emit('BRK (TR);');
            this.emit('ENDIF;');
            if (bm.owned) this.releaseReg(bm.reg);
            if (bRes.temp) this.releaseVal(bRes.val);
          }
        } else if (stmt.cond && staticCount === null) {
          const cRes = this.compileExpr(stmt.cond);
          const cm = this.materializeToReg(cRes.val);
          this.emitOp2('ADDC', 'RC.x', `R${cm.reg}.x`, `-${this.scalarConstSrc(0.5)}`);
          this.emit('IF LE.x;');
          this.emit('BRK (TR);');
          this.emit('ENDIF;');
          if (cm.owned) this.releaseReg(cm.reg);
          if (cRes.temp) this.releaseVal(cRes.val);
        }

        if (contFlagReg !== null) {
          this.emit(`MOV R${contFlagReg}, ${this.scalarConstSrc(0.0)};`);
        }

        this.loopDepth++;
        this.continueStack.push(contFlagReg);
        this.pushScope();
        this.compileStmtList(stmt.body, true);
        this.popScope();
        this.continueStack.pop();
        this.loopDepth--;

        // For-loop step executes even when continue was triggered in the body
        if (stmt.step) this.compileStmt(stmt.step);
        this.emit('ENDLOOP;');

        if (contFlagReg !== null) this.releaseReg(contFlagReg);

        // If an early return broke out of this loop while nested inside an outer loop, propagate BRK
        if (
          this.loopDepth > 0 &&
          this.returnTarget?.structured &&
          this.returnTarget.flagReg !== undefined &&
          stmt.body.some((x) => this.stmtContainsReturn(x))
        ) {
          this.emitOp2('ADDC', 'RC.x', `R${this.returnTarget.flagReg}.x`, `-${this.scalarConstSrc(0.5)}`);
          this.emit('IF GT.x;');
          this.emit('BRK (TR);');
          this.emit('ENDIF;');
        }

        this.popScope();
        return;
      }

      case 'while': {
        if (this.stage !== 'fragment') {
          throw new Error('while loops are currently supported in FP2.0 fragment stage');
        }
        this.hasLoops = true;
        this.pushScope();

        const cap = Math.min(255, this.maxLoopSteps);
        const hasCont = stmt.body.some((x) => this.stmtContainsContinue(x));
        const contFlagReg = hasCont ? this.allocReg() : null;

        const loopToken = this.loopConstToken(cap);
        this.emit(`LOOP ${loopToken};`);

        // Evaluate while condition; exit when false (<= 0.5) using ADDC (never SUBC!)
        const cRes = this.compileExpr(stmt.cond);
        const cm = this.materializeToReg(cRes.val);
        this.emitOp2('ADDC', 'RC.x', `R${cm.reg}.x`, `-${this.scalarConstSrc(0.5)}`);
        this.emit('IF LE.x;');
        this.emit('BRK (TR);');
        this.emit('ENDIF;');
        if (cm.owned) this.releaseReg(cm.reg);
        if (cRes.temp) this.releaseVal(cRes.val);

        if (contFlagReg !== null) {
          this.emit(`MOV R${contFlagReg}, ${this.scalarConstSrc(0.0)};`);
        }

        this.loopDepth++;
        this.continueStack.push(contFlagReg);
        this.pushScope();
        this.compileStmtList(stmt.body, true);
        this.popScope();
        this.continueStack.pop();
        this.loopDepth--;

        this.emit('ENDLOOP;');
        if (contFlagReg !== null) this.releaseReg(contFlagReg);

        if (
          this.loopDepth > 0 &&
          this.returnTarget?.structured &&
          this.returnTarget.flagReg !== undefined &&
          stmt.body.some((x) => this.stmtContainsReturn(x))
        ) {
          this.emitOp2('ADDC', 'RC.x', `R${this.returnTarget.flagReg}.x`, `-${this.scalarConstSrc(0.5)}`);
          this.emit('IF GT.x;');
          this.emit('BRK (TR);');
          this.emit('ENDIF;');
        }

        this.popScope();
        return;
      }

      case 'break':
        this.emit('BRK (TR);');
        return;

      case 'continue': {
        const contFlagReg = this.continueStack.length > 0 ? this.continueStack[this.continueStack.length - 1] : null;
        if (contFlagReg === null || contFlagReg === undefined) {
          throw new Error('continue statement outside of a loop');
        }
        this.emit(`MOV R${contFlagReg}, ${this.scalarConstSrc(1.0)};`);
        return;
      }

      case 'discard':
        this.emit('KIL TR;');
        return;

      case 'return': {
        if (this.returnTarget?.structured) {
          if (stmt.value && this.returnTarget.val) {
            const res = this.compileExpr(stmt.value);
            this.copyInto(this.returnTarget.val, res.val);
            if (res.temp) this.releaseVal(res.val);
          }
          if (this.returnTarget.flagReg !== undefined) {
            this.emit(`MOV R${this.returnTarget.flagReg}, ${this.scalarConstSrc(1.0)};`);
          }
          if (this.loopDepth > 0) {
            this.emit('BRK (TR);');
          }
          return;
        }
        if (this.returnTarget) {
          this.returnTarget.hasReturn = true;
          if (stmt.value) {
            const res = this.compileExpr(stmt.value);
            const cloned = res.temp ? res.val : this.cloneVal(res.val);
            this.returnTarget.val = cloned;
          }
          return;
        }
        if (stmt.value) {
          const res = this.compileExpr(stmt.value);
          this.emitStageOutputs(res.val);
          if (res.temp) this.releaseVal(res.val);
        }
        return;
      }

      case 'expr': {
        const res = this.compileExpr(stmt.expr);
        if (res.temp) this.releaseVal(res.val);
        return;
      }
    }
  }

  private assignToLhs(lhs: Expr, rhsVal: RegVal) {
    if (lhs.kind === 'ident') {
      const target = this.lookupLocal(lhs.name);
      if (!target) throw new Error(`Cannot assign to undefined variable '${lhs.name}'`);
      this.copyInto(target, rhsVal);
      return;
    }
    if (lhs.kind === 'member') {
      if (lhs.object.kind === 'ident') {
        const target = this.lookupLocal(lhs.object.name);
        if (!target) throw new Error(`Cannot assign to undefined '${lhs.object.name}'`);
        if (target.kind === 'struct') {
          const field = target.fields.get(lhs.property);
          if (!field) throw new Error(`Struct has no field '${lhs.property}'`);
          this.copyInto(field, rhsVal);
          return;
        }
        if (target.kind === 'reg') {
          const mask = lhs.property.split('').map((c) => RGBA_TO_XYZW[c]!).join('');
          const m = this.materializeToReg(rhsVal);
          // For single-component write e.g. p.x = v, broadcast scalar .x
          const src = mask.length === 1 ? `R${m.reg}.x` : `R${m.reg}`;
          this.emit(`MOV R${target.reg}.${mask}, ${src};`);
          if (m.owned) this.releaseReg(m.reg);
          return;
        }
      }
      // Nested struct.field.swizzle
      const resolved = this.resolveLhsStructField(lhs.object);
      if (resolved && resolved.kind === 'struct') {
        const field = resolved.fields.get(lhs.property);
        if (field) {
          this.copyInto(field, rhsVal);
          return;
        }
      }
    }
    throw new Error(`Unsupported assignment LHS kind '${lhs.kind}'`);
  }

  private resolveLhsStructField(expr: Expr): RegVal | null {
    if (expr.kind === 'ident') return this.lookupLocal(expr.name) ?? null;
    if (expr.kind === 'member') {
      const parent = this.resolveLhsStructField(expr.object);
      if (parent && parent.kind === 'struct') return parent.fields.get(expr.property) ?? null;
    }
    return null;
  }

  private copyInto(dst: RegVal, src: RegVal) {
    if (dst.kind === 'reg') {
      const m = this.materializeToReg(src);
      this.emit(`MOV R${dst.reg}, R${m.reg};`);
      if (m.owned) this.releaseReg(m.reg);
      return;
    }
    if (dst.kind === 'struct' && src.kind === 'struct') {
      for (const [k, df] of dst.fields) {
        const sf = src.fields.get(k);
        if (sf) this.copyInto(df, sf);
      }
      return;
    }
    if (dst.kind === 'mat' && (src.kind === 'mat' || src.kind === 'umat')) {
      for (let c = 0; c < dst.colsCount; c++) {
        this.emit(`MOV R${dst.cols[c]!}, ${this.matColSrc(src, c)};`);
      }
      return;
    }
    throw new Error(`Cannot copy ${src.kind} into ${dst.kind}`);
  }

  private emitStageOutputs(val: RegVal) {
    if (this.stage === 'fragment') {
      if (val.kind === 'struct') {
        const first = val.fields.values().next().value;
        if (!first) throw new Error('Empty fragment output struct');
        const m = this.materializeToReg(first);
        this.emit(`MOV o[COLR], R${m.reg};`);
        if (m.owned) this.releaseReg(m.reg);
      } else {
        const m = this.materializeToReg(val);
        this.emit(`MOV o[COLR], R${m.reg};`);
        if (m.owned) this.releaseReg(m.reg);
      }
      return;
    }

    // Vertex outputs
    if (val.kind === 'struct') {
      const st = this.structs.get(val.structName)!;
      for (const f of st.fields) {
        const fv = val.fields.get(f.name)!;
        const m = this.materializeToReg(fv);
        const builtinAttr = f.attrs.find((a) => a.name === 'builtin');
        const locAttr = f.attrs.find((a) => a.name === 'location');
        if (builtinAttr && builtinAttr.args[0] === 'position') {
          this.emit(`MOV o[HPOS], R${m.reg};`);
        } else if (locAttr) {
          const loc = parseInt(locAttr.args[0]!, 10);
          this.varyings.push({ name: f.name, location: loc, texUnit: loc, type: f.type.kind });
          this.emit(`MOV o[TEX${loc}], R${m.reg};`);
        }
        if (m.owned) this.releaseReg(m.reg);
      }
    } else {
      const m = this.materializeToReg(val);
      this.emit(`MOV o[HPOS], R${m.reg};`);
      if (m.owned) this.releaseReg(m.reg);
    }
  }

  private bindEntryParams(entry: FnDecl) {
    for (const p of entry.params) {
      const builtinAttr = p.attrs.find((a) => a.name === 'builtin');
      const locAttr = p.attrs.find((a) => a.name === 'location');

      if (p.type.kind === 'struct') {
        const st = this.structs.get(p.type.name)!;
        const fields = new Map<string, RegVal>();
        for (const f of st.fields) {
          const fb = f.attrs.find((a) => a.name === 'builtin');
          const fl = f.attrs.find((a) => a.name === 'location');
          fields.set(f.name, this.bindSingleInput(f.name, f.type, fb?.args[0], fl ? parseInt(fl.args[0]!, 10) : undefined));
        }
        this.defineLocal(p.name, { kind: 'struct', structName: st.name, fields });
      } else {
        const iv = this.bindSingleInput(
          p.name,
          p.type,
          builtinAttr?.args[0],
          locAttr ? parseInt(locAttr.args[0]!, 10) : undefined,
        );
        this.defineLocal(p.name, iv);
      }
    }
  }

  private bindSingleInput(name: string, type: WgslType, builtin?: string, location?: number): RegVal {
    if (this.stage === 'vertex') {
      if (builtin === 'vertex_index') {
        this.attributes.push({ name, location: 0, vreg: 0, type: 'u32', builtin: 'vertex_index' });
        return { kind: 'in', expr: 'v[0].xxxx', type: { kind: 'scalar', scalar: 'f32' } };
      }
      if (builtin === 'instance_index') {
        this.attributes.push({ name, location: 1, vreg: 1, type: 'u32', builtin: 'instance_index' });
        return { kind: 'in', expr: 'v[1].xxxx', type: { kind: 'scalar', scalar: 'f32' } };
      }
      const loc = location ?? 0;
      // Map WGSL @location(k) -> RSX vertex attrib v[k] (0..15)
      this.attributes.push({ name, location: loc, vreg: loc, type: type.kind === 'vec' ? `vec${type.size}f` : 'f32' });
      return { kind: 'in', expr: `v[${loc}]`, type };
    } else {
      if (builtin === 'position') {
        return { kind: 'in', expr: 'f[WPOS]', type: { kind: 'vec', size: 4, scalar: 'f32' } };
      }
      const loc = location ?? 0;
      this.varyings.push({ name, location: loc, texUnit: loc, type: type.kind === 'vec' ? `vec${type.size}f` : 'f32' });
      return { kind: 'in', expr: `f[TEX${loc}]`, type };
    }
  }

  compile(entryName?: string): Nv40CompileResult {
    this.layoutUniforms();

    let entry: FnDecl | undefined;
    for (const fn of this.fns.values()) {
      const hasStageAttr = fn.attrs.some((a) => a.name === this.stage);
      if (entryName ? fn.name === entryName : hasStageAttr) {
        entry = fn;
        break;
      }
    }
    if (!entry) throw new Error(`No @${this.stage} entry point found in WGSL module`);

    // Initialize var<private> global variables in root scope
    for (const gv of this.globalVars.values()) {
      if (gv.addressSpace === 'private') {
        if (gv.init) {
          const r = this.compileExpr(gv.init);
          const v = r.temp ? r.val : this.cloneVal(r.val);
          this.defineLocal(gv.name, v);
          if (r.temp) this.releaseVal(r.val);
        } else {
          const z = this.zeroVal(gv.type);
          this.defineLocal(gv.name, z);
          this.releaseVal(z);
        }
      }
    }

    this.bindEntryParams(entry);
    if (this.stage === 'fragment' && this.bodyHasEarlyReturn(entry.body)) {
      const retFlagReg = this.allocReg();
      this.emit(`MOV R${retFlagReg}, ${this.scalarConstSrc(0.0)};`);
      const retVal = entry.returnType.kind !== 'void' ? this.zeroVal(entry.returnType) : null;
      this.returnTarget = { val: retVal, hasReturn: false, flagReg: retFlagReg, structured: true };
      this.compileStmtList(entry.body, true);
      this.returnTarget = null;
      this.releaseReg(retFlagReg);
      if (retVal) {
        this.emitStageOutputs(retVal);
        this.releaseVal(retVal);
      }
    } else {
      this.compileStmtList(entry.body, true);
    }

    // RSX FP2.0 requires at least one o[COLR] write (even for colorWrite: false / stencil-only passes)
    if (this.stage === 'fragment' && !this.lines.some((l) => l.includes('o[COLR]'))) {
      const z = this.scalarConstRef(0.0);
      this.emit(`MOV o[COLR], ${z.token}.${broadcastSwizzle(z.comp)};`);
    }

    // Resolve symbolic constant pool indices __K{i}__ -> c[uniformSlots + i]
    const constBase = this.nextUniformSlot;
    let resolvedBody = this.lines.map((line) =>
      line.replace(/__K(\d+)__/g, (_, idx) => `c[${constBase + Number(idx)}]`),
    );

    // Run NV40 peephole optimizer (copy propagation, scalar broadcast elim, write coalescing, MAD fusion, DSE)
    if (this.enablePeephole) {
      resolvedBody = optimizeNv40Instructions(resolvedBody, this.stage);
    }

    const header: string[] = [];
    header.push(this.stage === 'vertex' ? '!!VP2.0' : '!!FP2.0');
    header.push(`# Generated by pocket-typegpu WGSL -> RSX NV40 compiler (${entry.name})`);

    // Uniform declarations
    for (let slot = 0; slot < this.nextUniformSlot; slot++) {
      header.push(`#var float4 uC${slot} : : c[${slot}] : -1 : 1`);
    }
    // Texture sampler declarations
    for (const tb of this.textures) {
      const sampType = tb.dim === 'CUBE' ? 'samplerCUBE' : tb.dim === '3D' ? 'sampler3D' : 'sampler2D';
      header.push(`#var ${sampType} uTex${tb.unit} : : texunit ${tb.unit} : -1 : 1`);
    }
    // Constant pool (#const for FP2.0; for VP2.0, cgcomp also supports #const or we emit #const)
    for (let i = 0; i < this.constVecs.length; i++) {
      const [x, y, z, w] = this.constVecs[i]!;
      if (this.loopConstVecs.includes(i)) {
        header.push(`#const c[${constBase + i}] = ${Math.round(x)} 0 1 0`);
      } else {
        header.push(`#const c[${constBase + i}] = ${formatNum(x)} ${formatNum(y)} ${formatNum(z)} ${formatNum(w)}`);
      }
    }

    const asm = [...header, ...resolvedBody, 'END', ''].join('\n');

    return {
      stage: this.stage,
      entryPoint: entry.name,
      asm,
      uniformSlotsUsed: this.nextUniformSlot,
      constSlotsUsed: this.constVecs.length,
      maxRegisterUsed: this.maxRegUsed + 1,
      instructionCount: resolvedBody.length,
      uniforms: this.uniforms,
      textures: this.textures,
      attributes: this.attributes,
      varyings: this.varyings,
      hasLoops: this.hasLoops,
    };
  }
}

export function compileWgslToNv40(
  mod: WgslModule,
  stage: 'vertex' | 'fragment',
  options?: Nv40CompileOptions,
): Nv40CompileResult {
  const emitter = new Nv40Emitter(mod, stage, options?.maxLoopSteps ?? 128, options?.peephole ?? true);
  return emitter.compile(options?.entryPoint);
}
