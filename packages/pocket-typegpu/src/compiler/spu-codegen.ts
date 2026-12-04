/**
 * WGSL @compute -> PlayStation 3 Cell 6xSPU C99 Compute Kernel & Dispatcher Compiler.
 *
 * Translates WGSL compute shaders (structs, uniforms, up to 8 storage buffers,
 * workgroupVar + workgroupBarrier() multi-phase Local Store execution,
 * atomic<u32>/atomic<i32> Cell MFC LL/SC hardware atomics, vec2/vec3/vec4 math,
 * loops, conditionals, bitwise ops, std builtins) into standalone C99 kernels AND
 * auto-generated multi-buffer DMA streaming dispatchers compiled by `spu-gcc -O3`
 * across all 6 hardware Cell SPU cores with zero manual per-kernel C glue.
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
import { isScalar, isVec } from './wgsl-ast.ts';

export interface SpuStorageBinding {
  name: string;
  slot: number;
  elemType: string;
  elemBytes: number;
  access: 'read' | 'read_write';
  isAtomic: boolean;
  atomicScalar?: 'u32' | 'i32';
}

export interface SpuUniformField {
  uniform: string;
  field: string;
  type: string;
  floatOffset: number;
  floats: number;
}

export interface SpuCompileResult {
  kernelName: string;
  entryPoint: string;
  cSource: string;
  workgroupSize: [number, number, number];
  storages: SpuStorageBinding[];
  uniforms: SpuUniformField[];
  uniformFloats: number;
  usesWorkgroupMemory: boolean;
  hasWorkgroupBarrier: boolean;
  usesAtomics: boolean;
  dispatcherFn: string;
}

function cScalar(s: string): string {
  if (s === 'u32') return 'uint32_t';
  if (s === 'i32') return 'int32_t';
  if (s === 'bool') return 'int';
  return 'float';
}

function cType(t: WgslType): string {
  switch (t.kind) {
    case 'void': return 'void';
    case 'scalar': return cScalar(t.scalar);
    case 'atomic': return cScalar(t.scalar);
    case 'vec':
      if (t.scalar === 'u32') return `tg_uvec${t.size}`;
      if (t.scalar === 'i32') return `tg_ivec${t.size}`;
      return `tg_vec${t.size}`;
    case 'struct': return `tg_${t.name}`;
    case 'array': return cType(t.elem);
    default: return 'float';
  }
}

function vecPrefix(t: Extract<WgslType, { kind: 'vec' }>): string {
  if (t.scalar === 'u32') return `tg_uv${t.size}`;
  if (t.scalar === 'i32') return `tg_iv${t.size}`;
  return `tg_v${t.size}`;
}

function typeByteSize(t: WgslType, structs: Map<string, StructDecl>): number {
  if (t.kind === 'scalar' || t.kind === 'atomic') return 4;
  if (t.kind === 'vec') return t.size * 4;
  if (t.kind === 'struct') {
    const st = structs.get(t.name);
    if (!st) return 16;
    let total = 0;
    for (const f of st.fields) total += typeByteSize(f.type, structs);
    return total;
  }
  if (t.kind === 'array') {
    return typeByteSize(t.elem, structs) * (t.length ?? 1);
  }
  return 4;
}

function stmtContainsBarrier(s: Stmt): boolean {
  switch (s.kind) {
    case 'expr':
      return s.expr.kind === 'call' && (s.expr.callee === 'workgroupBarrier' || s.expr.callee === 'storageBarrier');
    case 'block':
      return s.stmts.some(stmtContainsBarrier);
    case 'if':
      return s.thenBody.some(stmtContainsBarrier) || (s.elseBody ? s.elseBody.some(stmtContainsBarrier) : false);
    case 'for':
      return s.body.some(stmtContainsBarrier);
    case 'while':
      return s.body.some(stmtContainsBarrier);
    case 'switch':
      return s.cases.some((c) => c.body.some(stmtContainsBarrier));
    default:
      return false;
  }
}

function stmtContainsReturn(s: Stmt): boolean {
  switch (s.kind) {
    case 'return':
    case 'discard':
      return true;
    case 'block':
      return s.stmts.some(stmtContainsReturn);
    case 'if':
      return s.thenBody.some(stmtContainsReturn) || (s.elseBody ? s.elseBody.some(stmtContainsReturn) : false);
    case 'for':
      return s.body.some(stmtContainsReturn);
    case 'while':
      return s.body.some(stmtContainsReturn);
    case 'switch':
      return s.cases.some((c) => c.body.some(stmtContainsReturn));
    default:
      return false;
  }
}

function isBarrierStmt(s: Stmt): boolean {
  return (
    s.kind === 'expr' &&
    s.expr.kind === 'call' &&
    (s.expr.callee === 'workgroupBarrier' || s.expr.callee === 'storageBarrier')
  );
}

function collectExprIdents(e: Expr, out: Set<string>) {
  switch (e.kind) {
    case 'ident':
      out.add(e.name);
      break;
    case 'unary':
      collectExprIdents(e.operand, out);
      break;
    case 'binary':
      collectExprIdents(e.left, out);
      collectExprIdents(e.right, out);
      break;
    case 'member':
      collectExprIdents(e.object, out);
      break;
    case 'index':
      collectExprIdents(e.object, out);
      collectExprIdents(e.index, out);
      break;
    case 'call':
      for (const a of e.args) collectExprIdents(a, out);
      break;
    default:
      break;
  }
}

function collectStmtIdents(s: Stmt, out: Set<string>) {
  switch (s.kind) {
    case 'var':
      if (s.init) collectExprIdents(s.init, out);
      break;
    case 'assign':
      collectExprIdents(s.lhs, out);
      collectExprIdents(s.rhs, out);
      break;
    case 'inc':
      collectExprIdents(s.target, out);
      break;
    case 'if':
      collectExprIdents(s.cond, out);
      s.thenBody.forEach((x) => collectStmtIdents(x, out));
      s.elseBody?.forEach((x) => collectStmtIdents(x, out));
      break;
    case 'for':
      if (s.init) collectStmtIdents(s.init, out);
      if (s.cond) collectExprIdents(s.cond, out);
      if (s.step) collectStmtIdents(s.step, out);
      s.body.forEach((x) => collectStmtIdents(x, out));
      break;
    case 'while':
      collectExprIdents(s.cond, out);
      s.body.forEach((x) => collectStmtIdents(x, out));
      break;
    case 'switch':
      collectExprIdents(s.expr, out);
      s.cases.forEach((c) => {
        c.selectors?.forEach((sel) => collectExprIdents(sel, out));
        c.body.forEach((x) => collectStmtIdents(x, out));
      });
      break;
    case 'return':
      if (s.value) collectExprIdents(s.value, out);
      break;
    case 'expr':
      collectExprIdents(s.expr, out);
      break;
    case 'block':
      s.stmts.forEach((x) => collectStmtIdents(x, out));
      break;
    default:
      break;
  }
}

interface UniformBindingMeta {
  name: string;
  cTypeName: string;
  floatOffset: number;
  floats: number;
}

interface BuiltinParamInfo {
  gidName?: string;
  lidName?: string;
  widName?: string;
  lidxName?: string;
  nwgName?: string;
  structParamName?: string;
  structFields?: Map<string, string>; // fieldName -> builtinKind
}

class SpuEmitter {
  private readonly structs = new Map<string, StructDecl>();
  private readonly fns = new Map<string, FnDecl>();
  private readonly consts = new Map<string, ConstDecl>();
  private readonly globals = new Map<string, GlobalVarDecl>();
  private readonly varTypes = new Map<string, WgslType>();
  private readonly storages: SpuStorageBinding[] = [];
  private readonly storageByName = new Map<string, SpuStorageBinding>();
  private readonly workgroupVars: GlobalVarDecl[] = [];
  private readonly uniformBindings: UniformBindingMeta[] = [];
  private readonly uniformFields: SpuUniformField[] = [];
  private uniformFloatCursor = 0;

  // Workgroup barrier lowering state
  private hoistedVars = new Map<string, WgslType>();
  private inWorkgroupPhaseLoop = false;
  private inUniformBarrierHeader = false;
  private wgHasEarlyReturn = false;
  private usesAtomics = false;
  private builtinInfo: BuiltinParamInfo = {};

  // Helper / const prefixing to avoid symbol collisions across kernels in tgpu_generated_kernels.h
  private readonly helperRename = new Map<string, string>();
  private readonly constRename = new Map<string, string>();

  constructor(private readonly mod: WgslModule, private readonly kernelName: string) {
    for (const d of mod.decls) {
      if (d.kind === 'struct') this.structs.set(d.name, d);
      else if (d.kind === 'fn') this.fns.set(d.name, d);
      else if (d.kind === 'const') {
        this.consts.set(d.name, d);
        this.constRename.set(d.name, `tg_k_${kernelName}_${d.name}`);
      } else if (d.kind === 'var') {
        this.globals.set(d.name, d);
      }
    }
  }

  private inferType(e: Expr): WgslType {
    switch (e.kind) {
      case 'number':
        if (e.suffix === 'u') return { kind: 'scalar', scalar: 'u32' };
        if (e.suffix === 'i') return { kind: 'scalar', scalar: 'i32' };
        return { kind: 'scalar', scalar: 'f32' };
      case 'bool':
        return { kind: 'scalar', scalar: 'bool' };
      case 'ident': {
        const vt = this.varTypes.get(e.name);
        if (vt) return vt;
        const g = this.globals.get(e.name);
        if (g) return g.type;
        const c = this.consts.get(e.name);
        if (c) return c.type ?? this.inferType(c.init);
        return { kind: 'scalar', scalar: 'f32' };
      }
      case 'unary':
        return this.inferType(e.operand);
      case 'member': {
        if (e.object.kind === 'ident' && e.object.name === this.builtinInfo.structParamName) {
          const bk = this.builtinInfo.structFields?.get(e.property);
          if (bk === 'local_invocation_index') return { kind: 'scalar', scalar: 'u32' };
          if (bk) return { kind: 'vec', size: 3, scalar: 'u32' };
        }
        const ot = this.inferType(e.object);
        if (ot.kind === 'struct') {
          if (ot.name === '__atomic_cas_u32') {
            return e.property === 'exchanged'
              ? { kind: 'scalar', scalar: 'bool' }
              : { kind: 'scalar', scalar: 'u32' };
          }
          if (ot.name === '__atomic_cas_i32') {
            return e.property === 'exchanged'
              ? { kind: 'scalar', scalar: 'bool' }
              : { kind: 'scalar', scalar: 'i32' };
          }
          const st = this.structs.get(ot.name);
          const f = st?.fields.find((x) => x.name === e.property);
          if (f) return f.type;
        }
        if (ot.kind === 'vec') {
          if (e.property.length === 1) return { kind: 'scalar', scalar: ot.scalar };
          return { kind: 'vec', size: e.property.length as 2 | 3 | 4, scalar: ot.scalar };
        }
        return { kind: 'scalar', scalar: 'f32' };
      }
      case 'index': {
        const ot = this.inferType(e.object);
        if (ot.kind === 'array') return ot.elem;
        return { kind: 'scalar', scalar: 'f32' };
      }
      case 'binary': {
        const lt = this.inferType(e.left);
        const rt = this.inferType(e.right);
        if (['<', '<=', '>', '>=', '==', '!=', '&&', '||'].includes(e.op)) {
          return { kind: 'scalar', scalar: 'bool' };
        }
        if (isVec(lt)) return lt;
        if (isVec(rt)) return rt;
        if (lt.kind === 'scalar' && rt.kind === 'scalar') {
          if (lt.scalar === 'f32' || rt.scalar === 'f32') return { kind: 'scalar', scalar: 'f32' };
          if (lt.scalar === 'u32' || rt.scalar === 'u32') return { kind: 'scalar', scalar: 'u32' };
          if (lt.scalar === 'i32' || rt.scalar === 'i32') return { kind: 'scalar', scalar: 'i32' };
        }
        return lt;
      }
      case 'call': {
        if (e.callee === 'vec2f') return { kind: 'vec', size: 2, scalar: 'f32' };
        if (e.callee === 'vec3f') return { kind: 'vec', size: 3, scalar: 'f32' };
        if (e.callee === 'vec4f') return { kind: 'vec', size: 4, scalar: 'f32' };
        if (e.callee === 'vec2u') return { kind: 'vec', size: 2, scalar: 'u32' };
        if (e.callee === 'vec3u') return { kind: 'vec', size: 3, scalar: 'u32' };
        if (e.callee === 'vec4u') return { kind: 'vec', size: 4, scalar: 'u32' };
        if (e.callee === 'vec2i') return { kind: 'vec', size: 2, scalar: 'i32' };
        if (e.callee === 'vec3i') return { kind: 'vec', size: 3, scalar: 'i32' };
        if (e.callee === 'vec4i') return { kind: 'vec', size: 4, scalar: 'i32' };
        if (e.callee === 'vec2' || e.callee === 'vec3' || e.callee === 'vec4') {
          const sz = Number(e.callee[3]) as 2 | 3 | 4;
          const sc = e.typeArgs?.[0]?.kind === 'scalar' ? e.typeArgs[0].scalar : 'f32';
          return { kind: 'vec', size: sz, scalar: sc };
        }
        if (e.callee === 'f32') return { kind: 'scalar', scalar: 'f32' };
        if (e.callee === 'u32') return { kind: 'scalar', scalar: 'u32' };
        if (e.callee === 'i32') return { kind: 'scalar', scalar: 'i32' };
        if (e.callee === 'bool') return { kind: 'scalar', scalar: 'bool' };
        if (e.callee === 'bitcast' && e.typeArgs?.[0]) return e.typeArgs[0];
        if (this.structs.has(e.callee)) return { kind: 'struct', name: e.callee };
        if (e.callee === 'distance' || e.callee === 'length' || e.callee === 'dot') {
          return { kind: 'scalar', scalar: 'f32' };
        }
        if (e.callee === 'cross') return { kind: 'vec', size: 3, scalar: 'f32' };
        if (e.callee === 'arrayLength') return { kind: 'scalar', scalar: 'u32' };
        if (e.callee === 'atomicCompareExchangeWeak') {
          const at = e.args[0] ? this.inferType(e.args[0]) : { kind: 'atomic' as const, scalar: 'u32' as const };
          const sc = at.kind === 'atomic' || at.kind === 'scalar' ? at.scalar : 'u32';
          return { kind: 'struct', name: sc === 'i32' ? '__atomic_cas_i32' : '__atomic_cas_u32' };
        }
        if (
          e.callee === 'atomicAdd' ||
          e.callee === 'atomicSub' ||
          e.callee === 'atomicMax' ||
          e.callee === 'atomicMin' ||
          e.callee === 'atomicAnd' ||
          e.callee === 'atomicOr' ||
          e.callee === 'atomicXor' ||
          e.callee === 'atomicExchange' ||
          e.callee === 'atomicLoad'
        ) {
          const at = e.args[0] ? this.inferType(e.args[0]) : { kind: 'atomic' as const, scalar: 'u32' as const };
          if (at.kind === 'atomic') return { kind: 'scalar', scalar: at.scalar };
          if (at.kind === 'scalar') return at;
          return { kind: 'scalar', scalar: 'u32' };
        }
        if (e.callee === 'atomicStore') return { kind: 'void' };
        if (
          e.callee === 'normalize' ||
          e.callee === 'fract' ||
          e.callee === 'floor' ||
          e.callee === 'ceil' ||
          e.callee === 'round' ||
          e.callee === 'abs' ||
          e.callee === 'clamp' ||
          e.callee === 'min' ||
          e.callee === 'max' ||
          e.callee === 'mix' ||
          e.callee === 'sin' ||
          e.callee === 'cos' ||
          e.callee === 'sqrt' ||
          e.callee === 'sign'
        ) {
          return e.args[0] ? this.inferType(e.args[0]) : { kind: 'scalar', scalar: 'f32' };
        }
        if (e.callee === 'select') return e.args[0] ? this.inferType(e.args[0]) : { kind: 'scalar', scalar: 'f32' };
        const uf = this.fns.get(e.callee);
        if (uf) return uf.returnType;
        return { kind: 'scalar', scalar: 'f32' };
      }
    }
  }

  private emitIdentName(name: string): string {
    if (this.hoistedVars.has(name)) {
      if (this.inWorkgroupPhaseLoop) return `${name}[_lid]`;
      if (this.inUniformBarrierHeader) return `${name}[0]`;
    }
    const g = this.globals.get(name);
    if (g) {
      if (g.addressSpace === 'uniform') return `(*u_${g.name})`;
      if (g.addressSpace === 'storage') {
        const sb = this.storageByName.get(g.name);
        if (sb?.isAtomic) return `ea_${g.name}`;
        return `s_${g.name}`;
      }
      if (g.addressSpace === 'workgroup') return `wg_${g.name}`;
      if (g.addressSpace === 'private') return `tg_pv_${this.kernelName}_${g.name}`;
    }
    const cRen = this.constRename.get(name);
    if (cRen) return cRen;
    return name;
  }

  private emitReadIndex(storage: SpuStorageBinding, idxExpr: Expr): string {
    const idx = this.emitExpr(idxExpr);
    // Fast LS pointer fast-path with seamless out-of-core 1 KiB direct-mapped DMA cache fallback (>112 KiB buffers)
    return `(__builtin_expect(s_${storage.name} != NULL, 1) ? s_${storage.name}[(uint32_t)(${idx})] : (*(const ${storage.elemType} *)tgpu_cache_fetch(g_rd_ea[${storage.slot}u], (uint32_t)(${idx}) * (uint32_t)sizeof(${storage.elemType}), (uint32_t)sizeof(${storage.elemType}))))`;
  }

  private emitExpr(e: Expr, isLhs = false): string {
    switch (e.kind) {
      case 'number':
        if (e.suffix === 'u') return `${Math.trunc(e.value)}u`;
        if (e.suffix === 'i') return `${Math.trunc(e.value)}`;
        return Number.isInteger(e.value) ? `${e.value}.0f` : `${e.value}f`;
      case 'bool':
        return e.value ? '1' : '0';
      case 'ident':
        return this.emitIdentName(e.name);
      case 'unary': {
        if (e.op === '&') {
          return `(&(${this.emitExpr(e.operand, true)}))`;
        }
        const t = this.inferType(e.operand);
        const s = this.emitExpr(e.operand);
        if (e.op === '-' && isVec(t)) return `${vecPrefix(t)}_neg(${s})`;
        return `(${e.op}(${s}))`;
      }
      case 'member': {
        if (e.object.kind === 'ident' && e.object.name === this.builtinInfo.structParamName) {
          const bk = this.builtinInfo.structFields?.get(e.property);
          if (bk === 'global_invocation_id') return '_tg_gid';
          if (bk === 'local_invocation_id') return '_tg_lid';
          if (bk === 'workgroup_id') return '_tg_wid';
          if (bk === 'local_invocation_index') return '_tg_lidx';
          if (bk === 'num_workgroups') return '_tg_nwg';
        }
        const ot = this.inferType(e.object);
        const os = this.emitExpr(e.object, isLhs);
        if (ot.kind === 'vec' && e.property.length > 1) {
          const comps = e.property.split('').map((c) => `(${os}).${c}`).join(', ');
          const pref =
            ot.scalar === 'u32'
              ? `tg_uv${e.property.length}`
              : ot.scalar === 'i32'
                ? `tg_iv${e.property.length}`
                : `tg_v${e.property.length}`;
          return `${pref}_make(${comps})`;
        }
        return `(${os}).${e.property}`;
      }
      case 'index': {
        if (!isLhs && e.object.kind === 'ident') {
          const sb = this.storageByName.get(e.object.name);
          if (sb && sb.access === 'read' && !sb.isAtomic) {
            return this.emitReadIndex(sb, e.index);
          }
        }
        return `${this.emitExpr(e.object, isLhs)}[(uint32_t)(${this.emitExpr(e.index)})]`;
      }
      case 'binary': {
        const lt = this.inferType(e.left);
        const rt = this.inferType(e.right);
        const ls = this.emitExpr(e.left);
        const rs = this.emitExpr(e.right);
        if (isVec(lt) || isVec(rt)) {
          const vt = isVec(lt) ? lt : (rt as Extract<WgslType, { kind: 'vec' }>);
          const pref = vecPrefix(vt);
          const a = isVec(lt) ? ls : `${pref}_splat(${ls})`;
          const b = isVec(rt) ? rs : `${pref}_splat(${rs})`;
          const opMap: Record<string, string> = { '+': 'add', '-': 'sub', '*': 'mul', '/': 'div' };
          const fn = opMap[e.op];
          if (fn) return `${pref}_${fn}(${a}, ${b})`;
        }
        return `((${ls}) ${e.op} (${rs}))`;
      }
      case 'call':
        return this.emitCall(e.callee, e.args, e.typeArgs);
    }
  }

  private emitAtomicCall(callee: string, args: Expr[]): string {
    this.usesAtomics = true;
    const rawTarget = args[0]!;
    const target = rawTarget.kind === 'unary' && rawTarget.op === '&' ? rawTarget.operand : rawTarget;

    // Determine whether target is a storage buffer (main-RAM MFC LL/SC) or a workgroup var (Local Store)
    let isWorkgroupTarget = false;
    let scalar: 'u32' | 'i32' = 'u32';
    let eaExpr = '0ull';
    let lsPtrExpr = 'NULL';

    if (target.kind === 'index' && target.object.kind === 'ident') {
      const g = this.globals.get(target.object.name);
      const sb = this.storageByName.get(target.object.name);
      if (g?.addressSpace === 'workgroup') {
        isWorkgroupTarget = true;
        if (g.type.kind === 'array' && g.type.elem.kind === 'atomic') scalar = g.type.elem.scalar;
        lsPtrExpr = `(&wg_${g.name}[(uint32_t)(${this.emitExpr(target.index)})])`;
      } else if (sb) {
        scalar = sb.atomicScalar ?? 'u32';
        eaExpr = `(ea_${sb.name} + (uint64_t)(uint32_t)(${this.emitExpr(target.index)}) * 4ull)`;
      }
    } else if (target.kind === 'ident') {
      const g = this.globals.get(target.name);
      const sb = this.storageByName.get(target.name);
      if (g?.addressSpace === 'workgroup') {
        isWorkgroupTarget = true;
        if (g.type.kind === 'atomic') scalar = g.type.scalar;
        lsPtrExpr = `(&wg_${g.name})`;
      } else if (sb) {
        scalar = sb.atomicScalar ?? 'u32';
        eaExpr = `ea_${sb.name}`;
      }
    }

    const cast = scalar === 'i32' ? '(int32_t)' : '(uint32_t)';
    const opSuffix = scalar === 'i32' ? 'i32' : 'u32';
    const opMap: Record<string, string> = {
      atomicAdd: 'add',
      atomicSub: 'sub',
      atomicMax: 'max',
      atomicMin: 'min',
      atomicAnd: 'and',
      atomicOr: 'or',
      atomicXor: 'xor',
      atomicExchange: 'xchg',
      atomicLoad: 'load',
      atomicStore: 'store',
      atomicCompareExchangeWeak: 'cas',
    };
    const op = opMap[callee] ?? 'add';
    const fnPrefix = isWorkgroupTarget ? 'tgpu_ls_atomic' : 'tgpu_spu_atomic';
    const firstArg = isWorkgroupTarget ? lsPtrExpr : eaExpr;

    if (callee === 'atomicLoad') {
      return `${fnPrefix}_load_${opSuffix}(${firstArg})`;
    }
    if (callee === 'atomicCompareExchangeWeak') {
      const cmp = `${cast}(${this.emitExpr(args[1]!)})`;
      const val = `${cast}(${this.emitExpr(args[2]!)})`;
      return `${fnPrefix}_cas_${opSuffix}(${firstArg}, ${cmp}, ${val})`;
    }
    const val = `${cast}(${this.emitExpr(args[1]!)})`;
    return `${fnPrefix}_${op}_${opSuffix}(${firstArg}, ${val})`;
  }

  private emitVecCtor(size: 2 | 3 | 4, scalar: 'f32' | 'u32' | 'i32', args: Expr[]): string {
    const pref = scalar === 'u32' ? `tg_uv${size}` : scalar === 'i32' ? `tg_iv${size}` : `tg_v${size}`;
    const zero = scalar === 'u32' ? '0u' : scalar === 'i32' ? '0' : '0.0f';
    if (args.length === 0) return `${pref}_splat(${zero})`;
    if (args.length === 1) {
      const at = this.inferType(args[0]!);
      if (isScalar(at)) return `${pref}_splat(${this.emitExpr(args[0]!)})`;
      return this.emitExpr(args[0]!);
    }
    // Flatten mixed vector/scalar args like vec4f(vec3f, f32) or vec3f(vec2f, f32)
    const flatComps: string[] = [];
    const compNames = ['x', 'y', 'z', 'w'];
    for (const a of args) {
      const at = this.inferType(a);
      const es = this.emitExpr(a);
      if (isVec(at)) {
        for (let i = 0; i < at.size; i++) flatComps.push(`(${es}).${compNames[i]}`);
      } else {
        flatComps.push(es);
      }
    }
    return `${pref}_make(${flatComps.slice(0, size).join(', ')})`;
  }

  private emitCall(callee: string, args: Expr[], typeArgs?: WgslType[]): string {
    if (callee === 'workgroupBarrier' || callee === 'storageBarrier') {
      return '/* workgroupBarrier */ (void)0';
    }
    if (
      callee === 'atomicAdd' ||
      callee === 'atomicSub' ||
      callee === 'atomicMax' ||
      callee === 'atomicMin' ||
      callee === 'atomicAnd' ||
      callee === 'atomicOr' ||
      callee === 'atomicXor' ||
      callee === 'atomicExchange' ||
      callee === 'atomicLoad' ||
      callee === 'atomicStore' ||
      callee === 'atomicCompareExchangeWeak'
    ) {
      return this.emitAtomicCall(callee, args);
    }

    if (callee === 'arrayLength') {
      if (args[0]?.kind === 'ident') return `len_${args[0].name}`;
      if (args[0]?.kind === 'unary' && args[0].op === '&' && args[0].operand.kind === 'ident') {
        return `len_${args[0].operand.name}`;
      }
      return '0u';
    }
    if (callee === 'f32') return `((float)(${args[0] ? this.emitExpr(args[0]) : '0.0f'}))`;
    if (callee === 'u32') return `((uint32_t)(${args[0] ? this.emitExpr(args[0]) : '0u'}))`;
    if (callee === 'i32') return `((int32_t)(${args[0] ? this.emitExpr(args[0]) : '0'}))`;
    if (callee === 'bool') return `((int)(${args[0] ? this.emitExpr(args[0]) : '0'} != 0))`;
    if (callee === 'bitcast') {
      const dst = typeArgs?.[0]?.kind === 'scalar' ? typeArgs[0].scalar : 'u32';
      const srcExpr = args[0] ? this.emitExpr(args[0]) : '0u';
      if (dst === 'f32') return `tg_bitcast_u32_to_f32((uint32_t)(${srcExpr}))`;
      if (dst === 'i32') return `((int32_t)tg_bitcast_f32_to_u32((float)(${srcExpr})))`;
      return `tg_bitcast_f32_to_u32((float)(${srcExpr}))`;
    }

    if (callee === 'vec2f' || callee === 'vec3f' || callee === 'vec4f') {
      return this.emitVecCtor(Number(callee[3]) as 2 | 3 | 4, 'f32', args);
    }
    if (callee === 'vec2u' || callee === 'vec3u' || callee === 'vec4u') {
      return this.emitVecCtor(Number(callee[3]) as 2 | 3 | 4, 'u32', args);
    }
    if (callee === 'vec2i' || callee === 'vec3i' || callee === 'vec4i') {
      return this.emitVecCtor(Number(callee[3]) as 2 | 3 | 4, 'i32', args);
    }
    if (callee === 'vec2' || callee === 'vec3' || callee === 'vec4') {
      const sc = typeArgs?.[0]?.kind === 'scalar' ? typeArgs[0].scalar : 'f32';
      return this.emitVecCtor(Number(callee[3]) as 2 | 3 | 4, sc === 'u32' || sc === 'i32' ? sc : 'f32', args);
    }

    if (this.structs.has(callee)) {
      const st = this.structs.get(callee)!;
      if (args.length === 1 && this.inferType(args[0]!).kind === 'struct') {
        return this.emitExpr(args[0]!);
      }
      return `((tg_${st.name}){ ${args.map((a) => this.emitExpr(a)).join(', ')} })`;
    }

    const t0 = args[0] ? this.inferType(args[0]) : { kind: 'scalar' as const, scalar: 'f32' as const };
    const eArgs = args.map((a) => this.emitExpr(a));

    switch (callee) {
      case 'distance':
        return isVec(t0) ? `tg_v${t0.size}_dist(${eArgs[0]}, ${eArgs[1]})` : `fabsf((${eArgs[0]}) - (${eArgs[1]}))`;
      case 'length':
        return isVec(t0) ? `tg_v${t0.size}_len(${eArgs[0]})` : `fabsf(${eArgs[0]})`;
      case 'normalize':
        return isVec(t0) ? `tg_v${t0.size}_norm(${eArgs[0]})` : `1.0f`;
      case 'dot':
        return isVec(t0) ? `tg_v${t0.size}_dot(${eArgs[0]}, ${eArgs[1]})` : `((${eArgs[0]}) * (${eArgs[1]}))`;
      case 'cross':
        return `tg_v3_cross(${eArgs[0]}, ${eArgs[1]})`;
      case 'fract':
        return isVec(t0) ? `tg_v${t0.size}_fract(${eArgs[0]})` : `tg_fractf(${eArgs[0]})`;
      case 'floor':
        return isVec(t0) ? `tg_v${t0.size}_floor(${eArgs[0]})` : `floorf(${eArgs[0]})`;
      case 'ceil':
        return isVec(t0) ? `tg_v${t0.size}_ceil(${eArgs[0]})` : `ceilf(${eArgs[0]})`;
      case 'round':
        return `roundf(${eArgs[0]})`;
      case 'abs':
        if (isVec(t0)) return `tg_v${t0.size}_abs(${eArgs[0]})`;
        if (t0.kind === 'scalar' && t0.scalar === 'i32') return `tg_absi(${eArgs[0]})`;
        return `fabsf(${eArgs[0]})`;
      case 'clamp': {
        if (isVec(t0)) return `tg_v${t0.size}_clamp(${eArgs[0]}, ${eArgs[1]}, ${eArgs[2]})`;
        if (t0.kind === 'scalar' && t0.scalar === 'u32') return `tg_clampu(${eArgs[0]}, ${eArgs[1]}, ${eArgs[2]})`;
        if (t0.kind === 'scalar' && t0.scalar === 'i32') return `tg_clampi(${eArgs[0]}, ${eArgs[1]}, ${eArgs[2]})`;
        return `tg_clampf(${eArgs[0]}, ${eArgs[1]}, ${eArgs[2]})`;
      }
      case 'min': {
        if (isVec(t0)) return `tg_v${t0.size}_min(${eArgs[0]}, ${eArgs[1]})`;
        if (t0.kind === 'scalar' && t0.scalar === 'u32') return `tg_minu(${eArgs[0]}, ${eArgs[1]})`;
        if (t0.kind === 'scalar' && t0.scalar === 'i32') return `tg_mini(${eArgs[0]}, ${eArgs[1]})`;
        return `fminf(${eArgs[0]}, ${eArgs[1]})`;
      }
      case 'max': {
        if (isVec(t0)) return `tg_v${t0.size}_max(${eArgs[0]}, ${eArgs[1]})`;
        if (t0.kind === 'scalar' && t0.scalar === 'u32') return `tg_maxu(${eArgs[0]}, ${eArgs[1]})`;
        if (t0.kind === 'scalar' && t0.scalar === 'i32') return `tg_maxi(${eArgs[0]}, ${eArgs[1]})`;
        return `fmaxf(${eArgs[0]}, ${eArgs[1]})`;
      }
      case 'mix': {
        if (isVec(t0)) {
          const t2 = args[2] ? this.inferType(args[2]) : { kind: 'scalar' as const, scalar: 'f32' as const };
          const f2 = isVec(t2) ? eArgs[2] : `tg_v${t0.size}_splat(${eArgs[2]})`;
          return `tg_v${t0.size}_mix(${eArgs[0]}, ${eArgs[1]}, ${f2})`;
        }
        return `((${eArgs[0]}) + ((${eArgs[1]}) - (${eArgs[0]})) * (${eArgs[2]}))`;
      }
      case 'smoothstep':
        return `tg_smoothstepf(${eArgs[0]}, ${eArgs[1]}, ${eArgs[2]})`;
      case 'step':
        return `(((${eArgs[1]}) >= (${eArgs[0]})) ? 1.0f : 0.0f)`;
      case 'sign':
        return `(((${eArgs[0]}) > 0.0f) ? 1.0f : (((${eArgs[0]}) < 0.0f) ? -1.0f : 0.0f))`;
      case 'select':
        return `((${eArgs[2]}) ? (${eArgs[1]}) : (${eArgs[0]}))`;
      case 'sin':
        return isVec(t0) ? `tg_v${t0.size}_sin(${eArgs[0]})` : `sinf(${eArgs[0]})`;
      case 'cos':
        return isVec(t0) ? `tg_v${t0.size}_cos(${eArgs[0]})` : `cosf(${eArgs[0]})`;
      case 'tan': return `tanf(${eArgs[0]})`;
      case 'sqrt': return `sqrtf(${eArgs[0]})`;
      case 'exp': return `expf(${eArgs[0]})`;
      case 'pow': return `powf(${eArgs[0]}, ${eArgs[1]})`;
      case 'atan2': return `atan2f(${eArgs[0]}, ${eArgs[1]})`;
      default: {
        const ren = this.helperRename.get(callee) ?? callee;
        return `${ren}(${eArgs.join(', ')})`;
      }
    }
  }

  private emitStmt(s: Stmt, indent: string): string {
    switch (s.kind) {
      case 'block':
        return `${indent}{\n${s.stmts.map((x) => this.emitStmt(x, indent + '  ')).join('\n')}\n${indent}}`;
      case 'var': {
        const t = s.type ?? (s.init ? this.inferType(s.init) : { kind: 'scalar', scalar: 'f32' });
        this.varTypes.set(s.name, t);
        if (this.hoistedVars.has(s.name) && this.inWorkgroupPhaseLoop) {
          if (s.init) {
            return `${indent}${s.name}[_lid] = ${this.emitExpr(s.init)};`;
          }
          return `${indent}memset(&${s.name}[_lid], 0, sizeof(${s.name}[_lid]));`;
        }
        const ct =
          t.kind === 'struct' && t.name === '__atomic_cas_u32'
            ? 'tg_atomic_cas_u32'
            : t.kind === 'struct' && t.name === '__atomic_cas_i32'
              ? 'tg_atomic_cas_i32'
              : cType(t);
        if (s.init) {
          return `${indent}${ct} ${s.name} = ${this.emitExpr(s.init)};`;
        }
        return `${indent}${ct} ${s.name} = {0};`;
      }
      case 'inc':
        return `${indent}${this.emitExpr(s.target, true)}${s.delta > 0 ? '++' : '--'};`;
      case 'assign': {
        const lt = this.inferType(s.lhs);
        if (s.op !== '=' && isVec(lt)) {
          const op = s.op[0]!;
          const rhsExpr: Expr = { kind: 'binary', op, left: s.lhs, right: s.rhs };
          return `${indent}${this.emitExpr(s.lhs, true)} = ${this.emitExpr(rhsExpr)};`;
        }
        return `${indent}${this.emitExpr(s.lhs, true)} ${s.op} ${this.emitExpr(s.rhs)};`;
      }
      case 'if': {
        let out = `${indent}if (${this.emitExpr(s.cond)}) {\n`;
        out += s.thenBody.map((x) => this.emitStmt(x, indent + '  ')).join('\n');
        out += `\n${indent}}`;
        if (s.elseBody) {
          out += ` else {\n${s.elseBody.map((x) => this.emitStmt(x, indent + '  ')).join('\n')}\n${indent}}`;
        }
        return out;
      }
      case 'for': {
        const init = s.init ? this.emitStmt(s.init, '').replace(/;$/, '') : '';
        const cond = s.cond ? this.emitExpr(s.cond) : '';
        const step = s.step ? this.emitStmt(s.step, '').replace(/;$/, '') : '';
        let out = `${indent}for (${init}; ${cond}; ${step}) {\n`;
        out += s.body.map((x) => this.emitStmt(x, indent + '  ')).join('\n');
        out += `\n${indent}}`;
        return out;
      }
      case 'while': {
        let out = `${indent}while (${this.emitExpr(s.cond)}) {\n`;
        out += s.body.map((x) => this.emitStmt(x, indent + '  ')).join('\n');
        out += `\n${indent}}`;
        return out;
      }
      case 'switch': {
        let out = `${indent}switch ((int)(${this.emitExpr(s.expr)})) {\n`;
        for (const c of s.cases) {
          if (c.selectors === null) {
            out += `${indent}  default: {\n`;
          } else {
            for (const sel of c.selectors) {
              out += `${indent}  case (int)(${this.emitExpr(sel)}):\n`;
            }
            out += `${indent}  {\n`;
          }
          out += c.body.map((x) => this.emitStmt(x, indent + '    ')).join('\n');
          out += `\n${indent}    break;\n${indent}  }\n`;
        }
        out += `${indent}}`;
        return out;
      }
      case 'break': return `${indent}break;`;
      case 'continue': return `${indent}continue;`;
      case 'return':
        if (this.inWorkgroupPhaseLoop) {
          if (this.wgHasEarlyReturn) return `${indent}{ _tg_active[_lid] = 0u; continue; }`;
          return `${indent}continue;`;
        }
        return s.value ? `${indent}return ${this.emitExpr(s.value)};` : `${indent}return;`;
      case 'expr':
        return `${indent}${this.emitExpr(s.expr)};`;
      case 'discard':
        if (this.inWorkgroupPhaseLoop) {
          if (this.wgHasEarlyReturn) return `${indent}{ _tg_active[_lid] = 0u; continue; }`;
          return `${indent}continue;`;
        }
        return `${indent}return;`;
    }
  }

  /**
   * Pre-scan statements that contain workgroupBarrier() to collect outer-scope local
   * variables that must be hoisted into [WG_TOTAL] Local Store arrays across barrier phases.
   */
  private collectHoistedVars(stmts: Stmt[], uniformLoopVars: Set<string>) {
    // Pass 1: find all top-level var decls in this statement sequence, and check if there is any barrier in this sequence
    const hasBarrierHere = stmts.some(stmtContainsBarrier);
    if (!hasBarrierHere) return;

    // Collect every identifier referenced anywhere after each var decl (or inside loops containing barriers)
    for (let i = 0; i < stmts.length; i++) {
      const s = stmts[i]!;
      if (s.kind === 'var') {
        const t = s.type ?? (s.init ? this.inferType(s.init) : { kind: 'scalar' as const, scalar: 'f32' as const });
        this.varTypes.set(s.name, t);
        // Check if referenced in any subsequent statement after a barrier or inside a barrier-containing loop
        let sawBarrierOrLoop = false;
        let usedAcross = false;
        for (let j = i + 1; j < stmts.length; j++) {
          const sj = stmts[j]!;
          if (isBarrierStmt(sj)) {
            sawBarrierOrLoop = true;
            continue;
          }
          if (stmtContainsBarrier(sj)) {
            const ids = new Set<string>();
            collectStmtIdents(sj, ids);
            if (ids.has(s.name)) {
              usedAcross = true;
              break;
            }
            sawBarrierOrLoop = true;
          } else if (sawBarrierOrLoop) {
            const ids = new Set<string>();
            collectStmtIdents(sj, ids);
            if (ids.has(s.name)) {
              usedAcross = true;
              break;
            }
          }
        }
        if (usedAcross && !uniformLoopVars.has(s.name)) {
          this.hoistedVars.set(s.name, t);
        }
      } else if (s.kind === 'for' && stmtContainsBarrier(s)) {
        if (s.init?.kind === 'var') {
          const t = s.init.type ?? (s.init.init ? this.inferType(s.init.init) : { kind: 'scalar' as const, scalar: 'u32' as const });
          this.varTypes.set(s.init.name, t);
          uniformLoopVars.add(s.init.name);
        }
        this.collectHoistedVars(s.body, uniformLoopVars);
      } else if (s.kind === 'while' && stmtContainsBarrier(s)) {
        this.collectHoistedVars(s.body, uniformLoopVars);
      } else if (s.kind === 'block' && stmtContainsBarrier(s)) {
        this.collectHoistedVars(s.stmts, uniformLoopVars);
      }
    }
  }

  private emitPhaseLoop(
    phaseStmts: Stmt[],
    wg: [number, number, number],
    indent: string,
  ): string {
    if (phaseStmts.length === 0) return '';
    const wgTotal = wg[0] * wg[1] * wg[2];
    const lines: string[] = [];
    lines.push(`${indent}for (uint32_t _lid = 0u; _lid < ${wgTotal}u; ++_lid) {`);
    if (this.wgHasEarlyReturn) {
      lines.push(`${indent}  if (!_tg_active[_lid]) continue;`);
    }
    lines.push(`${indent}  uint32_t _lx = _lid % ${wg[0]}u;`);
    lines.push(`${indent}  uint32_t _ly = (_lid / ${wg[0]}u) % ${wg[1]}u;`);
    lines.push(`${indent}  uint32_t _lz = _lid / ${wg[0] * wg[1]}u;`);
    lines.push(`${indent}  tg_uvec3 _tg_lid = { _lx, _ly, _lz }; (void)_tg_lid;`);
    lines.push(`${indent}  tg_uvec3 _tg_gid = { _tg_wid.x * ${wg[0]}u + _lx, _tg_wid.y * ${wg[1]}u + _ly, _tg_wid.z * ${wg[2]}u + _lz }; (void)_tg_gid;`);
    lines.push(`${indent}  uint32_t _tg_lidx = _lid; (void)_tg_lidx;`);
    if (this.builtinInfo.gidName) {
      lines.push(`${indent}  tg_uvec3 ${this.builtinInfo.gidName} = _tg_gid; (void)${this.builtinInfo.gidName};`);
    }
    if (this.builtinInfo.lidName) {
      lines.push(`${indent}  tg_uvec3 ${this.builtinInfo.lidName} = _tg_lid; (void)${this.builtinInfo.lidName};`);
    }
    if (this.builtinInfo.widName) {
      lines.push(`${indent}  tg_uvec3 ${this.builtinInfo.widName} = _tg_wid; (void)${this.builtinInfo.widName};`);
    }
    if (this.builtinInfo.lidxName) {
      lines.push(`${indent}  uint32_t ${this.builtinInfo.lidxName} = _tg_lidx; (void)${this.builtinInfo.lidxName};`);
    }
    if (this.builtinInfo.nwgName) {
      lines.push(`${indent}  tg_uvec3 ${this.builtinInfo.nwgName} = _tg_nwg; (void)${this.builtinInfo.nwgName};`);
    }

    this.inWorkgroupPhaseLoop = true;
    for (const s of phaseStmts) {
      lines.push(this.emitStmt(s, indent + '  '));
    }
    this.inWorkgroupPhaseLoop = false;
    lines.push(`${indent}}`);
    return lines.join('\n');
  }

  private emitWorkgroupStmts(
    stmts: Stmt[],
    wg: [number, number, number],
    indent: string,
  ): string[] {
    const out: string[] = [];
    let phaseBuf: Stmt[] = [];

    const flush = () => {
      if (phaseBuf.length > 0) {
        out.push(this.emitPhaseLoop(phaseBuf, wg, indent));
        phaseBuf = [];
      }
    };

    for (const s of stmts) {
      if (isBarrierStmt(s)) {
        flush();
        out.push(`${indent}/* workgroupBarrier() */`);
      } else if (s.kind === 'for' && stmtContainsBarrier(s)) {
        flush();
        this.inUniformBarrierHeader = true;
        const init = s.init ? this.emitStmt(s.init, '').replace(/;$/, '') : '';
        const cond = s.cond ? this.emitExpr(s.cond) : '';
        const step = s.step ? this.emitStmt(s.step, '').replace(/;$/, '') : '';
        this.inUniformBarrierHeader = false;
        out.push(`${indent}for (${init}; ${cond}; ${step}) {`);
        out.push(...this.emitWorkgroupStmts(s.body, wg, indent + '  '));
        out.push(`${indent}}`);
      } else if (s.kind === 'while' && stmtContainsBarrier(s)) {
        flush();
        this.inUniformBarrierHeader = true;
        const cond = this.emitExpr(s.cond);
        this.inUniformBarrierHeader = false;
        out.push(`${indent}while (${cond}) {`);
        out.push(...this.emitWorkgroupStmts(s.body, wg, indent + '  '));
        out.push(`${indent}}`);
      } else if (s.kind === 'block' && stmtContainsBarrier(s)) {
        flush();
        out.push(...this.emitWorkgroupStmts(s.stmts, wg, indent));
      } else {
        phaseBuf.push(s);
      }
    }
    flush();
    return out;
  }

  private parseEntryBuiltins(entry: FnDecl): BuiltinParamInfo {
    const info: BuiltinParamInfo = {};
    for (const p of entry.params) {
      const bAttr = p.attrs.find((a) => a.name === 'builtin');
      if (bAttr) {
        const bk = bAttr.args[0] ?? '';
        if (bk === 'global_invocation_id') {
          info.gidName = p.name;
          this.varTypes.set(p.name, { kind: 'vec', size: 3, scalar: 'u32' });
        } else if (bk === 'local_invocation_id') {
          info.lidName = p.name;
          this.varTypes.set(p.name, { kind: 'vec', size: 3, scalar: 'u32' });
        } else if (bk === 'workgroup_id') {
          info.widName = p.name;
          this.varTypes.set(p.name, { kind: 'vec', size: 3, scalar: 'u32' });
        } else if (bk === 'local_invocation_index') {
          info.lidxName = p.name;
          this.varTypes.set(p.name, { kind: 'scalar', scalar: 'u32' });
        } else if (bk === 'num_workgroups') {
          info.nwgName = p.name;
          this.varTypes.set(p.name, { kind: 'vec', size: 3, scalar: 'u32' });
        }
      } else if (p.type.kind === 'struct') {
        const st = this.structs.get(p.type.name);
        if (st && st.fields.some((f) => f.attrs.some((a) => a.name === 'builtin'))) {
          info.structParamName = p.name;
          info.structFields = new Map();
          for (const f of st.fields) {
            const fb = f.attrs.find((a) => a.name === 'builtin');
            if (fb && fb.args[0]) info.structFields.set(f.name, fb.args[0]);
          }
        }
      }
    }
    if (!info.gidName && !info.structParamName) {
      info.gidName = 'gid';
      this.varTypes.set('gid', { kind: 'vec', size: 3, scalar: 'u32' });
    }
    return info;
  }

  private emitAutoDispatcher(
    wg: [number, number, number],
    usesWorkgroupMode: boolean,
  ): string {
    const lines: string[] = [];
    const fnName = `tg_dispatch_${this.kernelName}`;
    const rwNonAtomic = this.storages.filter((s) => s.access === 'read_write' && !s.isAtomic);
    const roNonAtomic = this.storages.filter((s) => s.access === 'read' && !s.isAtomic);

    lines.push(`static void ${fnName}(const TgpuSpuJob *job) {`);
    lines.push(`  const uint32_t wg_start = job->wg_start;`);
    lines.push(`  const uint32_t wg_end = job->wg_end;`);
    lines.push(`  if (wg_end <= wg_start) return;`);
    lines.push(`  const uint32_t wg_x = job->wg_x ? job->wg_x : 1u;`);
    lines.push(`  const uint32_t wg_y = job->wg_y ? job->wg_y : 1u;`);
    lines.push(`  const uint32_t wg_z = job->wg_z ? job->wg_z : 1u;`);
    lines.push(`  const uint32_t total_x = job->total_x ? job->total_x : wg_x * ${wg[0]}u;`);
    lines.push(`  const uint32_t total_y = job->total_y ? job->total_y : wg_y * ${wg[1]}u;`);
    lines.push(`  const uint32_t total_z = job->total_z ? job->total_z : wg_z * ${wg[2]}u;`);
    lines.push(`  const uint32_t part_axis = job->part_axis;`);
    lines.push(`  (void)total_x; (void)total_y; (void)total_z; (void)part_axis;`);
    lines.push(`  tgpu_cache_reset();`);
    lines.push(`  uint32_t arena_off = 0u;`);
    lines.push(`  const uint32_t read_budget = TGPU_SPU_ARENA_BYTES - 16384u;`);
    lines.push(`  (void)arena_off; (void)read_budget;`);

    // Stage 1: DMA-GET read-only non-atomic storage buffers (resident in LS when fitting, else 1 KiB DMA cache)
    for (const s of roNonAtomic) {
      lines.push(`  const ${s.elemType} *ro_${s.name} = NULL;`);
      lines.push(`  const uint32_t bytes_${s.name} = job->buf_bytes[${s.slot}u];`);
      lines.push(`  const uint32_t len_${s.name} = bytes_${s.name} / (uint32_t)sizeof(${s.elemType});`);
      lines.push(`  g_rd_ea[${s.slot}u] = job->buf_ea[${s.slot}u];`);
      lines.push(`  if (bytes_${s.name} > 0u) {`);
      lines.push(`    uint32_t aligned_${s.name} = (bytes_${s.name} + 127u) & ~127u;`);
      lines.push(`    if (arena_off + aligned_${s.name} <= read_budget) {`);
      lines.push(`      void *ls_${s.name} = &g_arena[arena_off];`);
      lines.push(`      arena_off += aligned_${s.name};`);
      lines.push(`      tgpu_dma_get_chunked(ls_${s.name}, job->buf_ea[${s.slot}u], bytes_${s.name}, 0u);`);
      lines.push(`      ro_${s.name} = (const ${s.elemType} *)ls_${s.name};`);
      lines.push(`    }`);
      lines.push(`  }`);
    }

    // Atomic storage buffers: raw coherent main-RAM EAs (zero LS copy)
    for (const s of this.storages) {
      if (!s.isAtomic) continue;
      lines.push(`  const uint64_t ea_${s.name} = (uint64_t)job->buf_ea[${s.slot}u];`);
      lines.push(`  const uint32_t len_${s.name} = job->buf_bytes[${s.slot}u] / 4u;`);
    }

    // Stage 2: Sub-batch workgroups along part_axis so every writable output slice fits in remaining g_arena
    lines.push(`  const uint32_t total_items = total_x * total_y * total_z;`);
    lines.push(`  (void)total_items;`);
    lines.push(`  uint32_t items_per_wg_step = (part_axis == 2u) ? (total_x * total_y * ${wg[2]}u) : ((part_axis == 1u) ? (total_x * ${wg[1]}u) : ${wg[0]}u);`);
    lines.push(`  (void)items_per_wg_step;`);

    if (rwNonAtomic.length > 0) {
      for (const s of rwNonAtomic) {
        lines.push(`  const uint32_t total_elems_${s.name} = job->buf_bytes[${s.slot}u] / (uint32_t)sizeof(${s.elemType});`);
        lines.push(`  const uint32_t epi_${s.name} = (total_items > 0u && total_elems_${s.name} >= total_items) ? (total_elems_${s.name} / total_items) : 1u;`);
      }
      lines.push(`  uint32_t bytes_per_step = 0u;`);
      for (const s of rwNonAtomic) {
        lines.push(`  bytes_per_step += ((items_per_wg_step * epi_${s.name} * (uint32_t)sizeof(${s.elemType})) + 127u) & ~127u;`);
      }
      lines.push(`  uint32_t avail_out = (arena_off < TGPU_SPU_ARENA_BYTES) ? (TGPU_SPU_ARENA_BYTES - arena_off) : 0u;`);
      lines.push(`  uint32_t max_batch = (bytes_per_step > 0u && avail_out > bytes_per_step) ? (avail_out / bytes_per_step) : 1u;`);
      lines.push(`  if (max_batch == 0u) max_batch = 1u;`);
    } else {
      lines.push(`  const uint32_t max_batch = wg_end - wg_start;`);
    }

    lines.push(`  for (uint32_t b0 = wg_start; b0 < wg_end; b0 += max_batch) {`);
    lines.push(`    uint32_t b1 = b0 + max_batch;`);
    lines.push(`    if (b1 > wg_end) b1 = wg_end;`);
    lines.push(`    uint32_t batch_off = arena_off;`);
    lines.push(`    (void)batch_off;`);

    // Allocate & optionally preload each writable slice in this sub-batch
    for (const s of rwNonAtomic) {
      lines.push(`    uint32_t item_s_${s.name} = b0 * items_per_wg_step;`);
      lines.push(`    uint32_t item_e_${s.name} = b1 * items_per_wg_step;`);
      lines.push(`    uint32_t es_${s.name} = item_s_${s.name} * epi_${s.name};`);
      lines.push(`    uint32_t ee_${s.name} = item_e_${s.name} * epi_${s.name};`);
      lines.push(`    if (ee_${s.name} > total_elems_${s.name}) ee_${s.name} = total_elems_${s.name};`);
      lines.push(`    uint32_t byte_s_${s.name} = es_${s.name} * (uint32_t)sizeof(${s.elemType});`);
      lines.push(`    uint32_t byte_l_${s.name} = (ee_${s.name} > es_${s.name}) ? ((ee_${s.name} - es_${s.name}) * (uint32_t)sizeof(${s.elemType})) : 0u;`);
      lines.push(`    ${s.elemType} *ls_${s.name} = (${s.elemType} *)&g_arena[batch_off];`);
      lines.push(`    batch_off += (byte_l_${s.name} + 127u) & ~127u;`);
      lines.push(`    if (byte_l_${s.name} > 0u && (job->buf_flags[${s.slot}u] & TGPU_BUF_FLAG_READ)) {`);
      lines.push(`      tgpu_dma_get_chunked(ls_${s.name}, job->buf_ea[${s.slot}u] + byte_s_${s.name}, byte_l_${s.name}, 0u);`);
      lines.push(`    }`);
      lines.push(`    ${s.elemType} *rw_${s.name} = ls_${s.name} - es_${s.name};`);
    }

    // Build uniform & storage call arguments
    const callUniformArgs = this.uniformBindings.map(
      (u) => `(const ${u.cTypeName} *)(&job->params[${u.floatOffset}u])`,
    );
    const callStorageArgs = this.storages.map((s) => {
      if (s.isAtomic) return `ea_${s.name}, len_${s.name}`;
      if (s.access === 'read') return `ro_${s.name}, len_${s.name}`;
      return `rw_${s.name}, total_elems_${s.name}`;
    });

    // Execute assigned workgroups in [b0, b1) along part_axis
    lines.push(`    const uint32_t wz0 = (part_axis == 2u) ? b0 : 0u;`);
    lines.push(`    const uint32_t wz1 = (part_axis == 2u) ? b1 : wg_z;`);
    lines.push(`    const uint32_t wy0 = (part_axis == 1u) ? b0 : 0u;`);
    lines.push(`    const uint32_t wy1 = (part_axis == 1u) ? b1 : wg_y;`);
    lines.push(`    const uint32_t wx0 = (part_axis == 0u) ? b0 : 0u;`);
    lines.push(`    const uint32_t wx1 = (part_axis == 0u) ? b1 : wg_x;`);
    lines.push(`    const tg_uvec3 num_wg = { wg_x, wg_y, wg_z }; (void)num_wg;`);

    lines.push(`    for (uint32_t wz = wz0; wz < wz1; ++wz) {`);
    lines.push(`      for (uint32_t wy = wy0; wy < wy1; ++wy) {`);
    lines.push(`        for (uint32_t wx = wx0; wx < wx1; ++wx) {`);
    if (usesWorkgroupMode) {
      const wgArgs = [`wid`, `num_wg`, ...callUniformArgs, ...callStorageArgs].join(', ');
      lines.push(`          tg_uvec3 wid = { wx, wy, wz };`);
      lines.push(`          tg_kernel_${this.kernelName}_wg(${wgArgs});`);
    } else {
      const itemArgs = [`gid`, ...callUniformArgs, ...callStorageArgs].join(', ');
      lines.push(`          for (uint32_t lz = 0u; lz < ${wg[2]}u; ++lz) {`);
      lines.push(`            for (uint32_t ly = 0u; ly < ${wg[1]}u; ++ly) {`);
      lines.push(`              for (uint32_t lx = 0u; lx < ${wg[0]}u; ++lx) {`);
      lines.push(`                tg_uvec3 gid = { wx * ${wg[0]}u + lx, wy * ${wg[1]}u + ly, wz * ${wg[2]}u + lz };`);
      lines.push(`                tg_kernel_${this.kernelName}_item(${itemArgs});`);
      lines.push(`              }`);
      lines.push(`            }`);
      lines.push(`          }`);
    }
    lines.push(`        }`);
    lines.push(`      }`);
    lines.push(`    }`);

    // DMA-PUT writable slices back to PS3 main RAM
    for (const s of rwNonAtomic) {
      lines.push(`    if (byte_l_${s.name} > 0u) {`);
      lines.push(`      tgpu_dma_put_chunked(ls_${s.name}, job->buf_ea[${s.slot}u] + byte_s_${s.name}, byte_l_${s.name}, 1u);`);
      lines.push(`    }`);
    }
    lines.push(`  }`);
    lines.push(`}`);

    return lines.join('\n');
  }

  compile(): SpuCompileResult {
    const entry = [...this.fns.values()].find((f) => f.attrs.some((a) => a.name === 'compute'));
    if (!entry) throw new Error('No @compute entry point found in WGSL module');

    const wgAttr = entry.attrs.find((a) => a.name === 'workgroup_size');
    const wg: [number, number, number] = [
      wgAttr?.args[0] ? parseInt(wgAttr.args[0], 10) : 64,
      wgAttr?.args[1] ? parseInt(wgAttr.args[1], 10) : 1,
      wgAttr?.args[2] ? parseInt(wgAttr.args[2], 10) : 1,
    ];

    for (const fn of this.fns.values()) {
      if (fn !== entry) {
        this.helperRename.set(fn.name, `tg_fn_${this.kernelName}_${fn.name}`);
      }
    }

    const lines: string[] = [];
    lines.push(`/* Auto-generated by pocket-typegpu WGSL -> Cell SPU C99 Compute Compiler */`);
    lines.push(`/* Kernel: ${this.kernelName} (entry: ${entry.name}, wg: [${wg.join(', ')}]) */`);
    lines.push('');

    // Emit structs referenced by compute uniforms/storages/workgroup vars (guarded against cross-kernel redefinition)
    const usedStructs = new Set<string>();
    const markStruct = (t: WgslType) => {
      if (t.kind === 'struct' && !usedStructs.has(t.name)) {
        usedStructs.add(t.name);
        const st = this.structs.get(t.name);
        if (st) st.fields.forEach((f) => markStruct(f.type));
      } else if (t.kind === 'array') {
        markStruct(t.elem);
      }
    };
    for (const g of this.globals.values()) {
      if (g.addressSpace === 'uniform' || g.addressSpace === 'storage' || g.addressSpace === 'workgroup') {
        markStruct(g.type);
      }
    }
    for (const st of this.structs.values()) {
      if (!usedStructs.has(st.name)) continue;
      lines.push(`#ifndef TG_STRUCT_${st.name}_DEFINED`);
      lines.push(`#define TG_STRUCT_${st.name}_DEFINED`);
      lines.push(`typedef struct {`);
      for (const f of st.fields) {
        lines.push(`  ${cType(f.type)} ${f.name};`);
      }
      lines.push(`} tg_${st.name};`);
      lines.push(`#endif`);
      lines.push('');
    }

    // Global consts (prefixed to avoid collisions across kernels)
    for (const c of this.consts.values()) {
      const t = c.type ?? this.inferType(c.init);
      const ren = this.constRename.get(c.name) ?? c.name;
      lines.push(`static const ${cType(t)} ${ren} = ${this.emitExpr(c.init)};`);
    }
    if (this.consts.size > 0) lines.push('');

    // Global private vars (prefixed to avoid collisions across kernels)
    for (const g of this.globals.values()) {
      if (g.addressSpace !== 'private') continue;
      const pvName = `tg_pv_${this.kernelName}_${g.name}`;
      if (g.type.kind === 'array' && g.type.length !== null) {
        lines.push(`static ${cType(g.type.elem)} ${pvName}[${g.type.length}];`);
      } else if (g.init) {
        lines.push(`static ${cType(g.type)} ${pvName} = ${this.emitExpr(g.init)};`);
      } else {
        lines.push(`static ${cType(g.type)} ${pvName};`);
      }
    }

    // Collect uniform, storage, and workgroup bindings
    const uniformParams: string[] = [];
    const storageParams: string[] = [];
    let storageSlot = 0;

    for (const g of this.globals.values()) {
      if (g.addressSpace === 'uniform') {
        const ct = cType(g.type);
        uniformParams.push(`const ${ct} *u_${g.name}`);
        const startOff = this.uniformFloatCursor;
        if (g.type.kind === 'struct') {
          const st = this.structs.get(g.type.name)!;
          for (const f of st.fields) {
            const fc = f.type.kind === 'vec' ? f.type.size : 1;
            this.uniformFields.push({
              uniform: g.name,
              field: f.name,
              type: f.type.kind === 'vec' ? `vec${f.type.size}f` : f.type.kind === 'scalar' ? f.type.scalar : 'f32',
              floatOffset: this.uniformFloatCursor,
              floats: fc,
            });
            this.uniformFloatCursor += fc;
          }
        } else {
          const fc = g.type.kind === 'vec' ? g.type.size : 1;
          this.uniformFields.push({
            uniform: g.name,
            field: '',
            type: g.type.kind === 'vec' ? `vec${g.type.size}f` : 'f32',
            floatOffset: this.uniformFloatCursor,
            floats: fc,
          });
          this.uniformFloatCursor += fc;
        }
        this.uniformBindings.push({
          name: g.name,
          cTypeName: ct,
          floatOffset: startOff,
          floats: this.uniformFloatCursor - startOff,
        });
      } else if (g.addressSpace === 'storage') {
        const elemType = g.type.kind === 'array' ? g.type.elem : g.type;
        const isAtomic = elemType.kind === 'atomic';
        const atomicScalar = elemType.kind === 'atomic' ? elemType.scalar : undefined;
        const elemBytes = typeByteSize(elemType, this.structs);
        const isRw = g.accessMode === 'read_write' || isAtomic;
        const binding: SpuStorageBinding = {
          name: g.name,
          slot: storageSlot,
          elemType: cType(elemType),
          elemBytes,
          access: isRw ? 'read_write' : 'read',
          isAtomic,
          atomicScalar,
        };
        this.storages.push(binding);
        this.storageByName.set(g.name, binding);
        if (isAtomic) {
          this.usesAtomics = true;
          storageParams.push(`uint64_t ea_${g.name}, uint32_t len_${g.name}`);
        } else {
          storageParams.push(
            `${isRw ? '' : 'const '}${cType(elemType)} *s_${g.name}, uint32_t len_${g.name}`,
          );
        }
        storageSlot++;
      } else if (g.addressSpace === 'workgroup') {
        this.workgroupVars.push(g);
      }
    }

    // Helper functions (only emit helpers not referencing graphics-only resources)
    for (const fn of this.fns.values()) {
      if (fn === entry) continue;
      const savedVarTypes = new Map(this.varTypes);
      const pList = fn.params.map((p) => {
        this.varTypes.set(p.name, p.type);
        return `${cType(p.type)} ${p.name}`;
      });
      const ren = this.helperRename.get(fn.name) ?? fn.name;
      lines.push(`static inline __attribute__((unused)) ${cType(fn.returnType)} ${ren}(${pList.join(', ')}) {`);
      for (const s of fn.body) lines.push(this.emitStmt(s, '  '));
      lines.push(`}`);
      lines.push('');
      this.varTypes.clear();
      savedVarTypes.forEach((v, k) => this.varTypes.set(k, v));
    }

    // Entry point analysis
    this.builtinInfo = this.parseEntryBuiltins(entry);
    const hasBarrier = entry.body.some(stmtContainsBarrier);
    const usesWorkgroupMemory = this.workgroupVars.length > 0;
    const usesWorkgroupMode = usesWorkgroupMemory || hasBarrier;

    if (usesWorkgroupMode) {
      const wgTotal = wg[0] * wg[1] * wg[2];
      this.hoistedVars.clear();
      this.wgHasEarlyReturn = entry.body.some(stmtContainsReturn);
      this.collectHoistedVars(entry.body, new Set());

      const allParams = [
        `tg_uvec3 _tg_wid`,
        `tg_uvec3 _tg_nwg`,
        ...uniformParams,
        ...storageParams,
      ];
      lines.push(`static void tg_kernel_${this.kernelName}_wg(${allParams.join(', ')}) {`);
      lines.push(`  (void)_tg_wid; (void)_tg_nwg;`);
      for (const s of this.storages) {
        lines.push(`  (void)len_${s.name};`);
        if (s.isAtomic) lines.push(`  (void)ea_${s.name};`);
        else lines.push(`  (void)s_${s.name};`);
      }
      for (const u of this.uniformBindings) {
        lines.push(`  (void)u_${u.name};`);
      }
      // Declare workgroup shared arrays in ultra-fast Cell SPU Local Store
      for (const wv of this.workgroupVars) {
        if (wv.type.kind === 'array') {
          const cnt = wv.type.length ?? wgTotal;
          lines.push(`  ${cType(wv.type.elem)} wg_${wv.name}[${cnt}] __attribute__((aligned(16)));`);
        } else {
          lines.push(`  ${cType(wv.type)} wg_${wv.name} = 0;`);
        }
      }
      // Declare hoisted per-invocation locals across barriers
      for (const [vName, vType] of this.hoistedVars) {
        lines.push(`  ${cType(vType)} ${vName}[${wgTotal}];`);
      }
      if (this.wgHasEarlyReturn) {
        lines.push(`  uint8_t _tg_active[${wgTotal}];`);
        lines.push(`  for (uint32_t _i = 0u; _i < ${wgTotal}u; ++_i) _tg_active[_i] = 1u;`);
      }

      const loweredLines = this.emitWorkgroupStmts(entry.body, wg, '  ');
      lines.push(...loweredLines);
      lines.push(`}`);
    } else {
      const gidName = this.builtinInfo.gidName ?? '_tg_gid';
      const allParams = [
        `tg_uvec3 ${gidName}`,
        ...uniformParams,
        ...storageParams,
      ];
      lines.push(`static void tg_kernel_${this.kernelName}_item(${allParams.join(', ')}) {`);
      lines.push(`  (void)${gidName};`);
      if (this.builtinInfo.structParamName) {
        lines.push(`  const tg_uvec3 _tg_gid = ${gidName}; (void)_tg_gid;`);
        lines.push(`  const tg_uvec3 _tg_lid = { ${gidName}.x % ${wg[0]}u, ${gidName}.y % ${wg[1]}u, ${gidName}.z % ${wg[2]}u }; (void)_tg_lid;`);
        lines.push(`  const tg_uvec3 _tg_wid = { ${gidName}.x / ${wg[0]}u, ${gidName}.y / ${wg[1]}u, ${gidName}.z / ${wg[2]}u }; (void)_tg_wid;`);
        lines.push(`  const uint32_t _tg_lidx = _tg_lid.z * ${wg[0] * wg[1]}u + _tg_lid.y * ${wg[0]}u + _tg_lid.x; (void)_tg_lidx;`);
      }
      for (const s of this.storages) {
        lines.push(`  (void)len_${s.name};`);
        if (s.isAtomic) lines.push(`  (void)ea_${s.name};`);
        else lines.push(`  (void)s_${s.name};`);
      }
      for (const u of this.uniformBindings) {
        lines.push(`  (void)u_${u.name};`);
      }
      for (const s of entry.body) lines.push(this.emitStmt(s, '  '));
      lines.push(`}`);
    }

    lines.push('');
    lines.push(this.emitAutoDispatcher(wg, usesWorkgroupMode));

    return {
      kernelName: this.kernelName,
      entryPoint: entry.name,
      cSource: lines.join('\n') + '\n',
      workgroupSize: wg,
      storages: this.storages,
      uniforms: this.uniformFields,
      uniformFloats: this.uniformFloatCursor,
      usesWorkgroupMemory,
      hasWorkgroupBarrier: hasBarrier,
      usesAtomics: this.usesAtomics,
      dispatcherFn: `tg_dispatch_${this.kernelName}`,
    };
  }
}

export function compileWgslToSpu(mod: WgslModule, kernelName: string): SpuCompileResult {
  const emitter = new SpuEmitter(mod, kernelName);
  return emitter.compile();
}
