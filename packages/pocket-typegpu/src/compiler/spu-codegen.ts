/**
 * WGSL @compute -> PlayStation 3 Cell 6xSPU C99 Compute Kernel Compiler.
 *
 * Translates WGSL compute shaders (structs, uniforms, storage buffers, vec2/vec3/vec4 math,
 * loops, conditionals, bitwise ops, std builtins) into standalone C99 kernels compiled by
 * `spu-gcc -O3` and dispatched across all 6 Cell SPU cores with DMA streaming.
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
    case 'vec':
      if (t.scalar === 'u32') return `tg_uvec${t.size}`;
      if (t.scalar === 'i32') return `tg_ivec${t.size}`;
      return `tg_vec${t.size}`;
    case 'struct': return `tg_${t.name}`;
    case 'array': return cType(t.elem);
    default: return 'float';
  }
}

function typeByteSize(t: WgslType, structs: Map<string, StructDecl>): number {
  if (t.kind === 'scalar') return 4;
  if (t.kind === 'vec') return t.size * 4;
  if (t.kind === 'struct') {
    const st = structs.get(t.name);
    if (!st) return 16;
    let total = 0;
    for (const f of st.fields) total += typeByteSize(f.type, structs);
    // Align struct stride to 16 bytes when >= 16, else 8/4
    return total;
  }
  return 4;
}

class SpuEmitter {
  private readonly structs = new Map<string, StructDecl>();
  private readonly fns = new Map<string, FnDecl>();
  private readonly consts = new Map<string, ConstDecl>();
  private readonly globals = new Map<string, GlobalVarDecl>();
  private readonly varTypes = new Map<string, WgslType>();
  private readonly storages: SpuStorageBinding[] = [];
  private readonly uniformFields: SpuUniformField[] = [];
  private uniformFloatCursor = 0;

  constructor(private readonly mod: WgslModule, private readonly kernelName: string) {
    for (const d of mod.decls) {
      if (d.kind === 'struct') this.structs.set(d.name, d);
      else if (d.kind === 'fn') this.fns.set(d.name, d);
      else if (d.kind === 'const') this.consts.set(d.name, d);
      else if (d.kind === 'var') this.globals.set(d.name, d);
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
        const ot = this.inferType(e.object);
        if (ot.kind === 'struct') {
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
        return lt;
      }
      case 'call': {
        if (e.callee === 'vec2f') return { kind: 'vec', size: 2, scalar: 'f32' };
        if (e.callee === 'vec3f') return { kind: 'vec', size: 3, scalar: 'f32' };
        if (e.callee === 'vec4f') return { kind: 'vec', size: 4, scalar: 'f32' };
        if (e.callee === 'vec2u') return { kind: 'vec', size: 2, scalar: 'u32' };
        if (e.callee === 'vec3u') return { kind: 'vec', size: 3, scalar: 'u32' };
        if (e.callee === 'vec4u') return { kind: 'vec', size: 4, scalar: 'u32' };
        if (e.callee === 'f32') return { kind: 'scalar', scalar: 'f32' };
        if (e.callee === 'u32') return { kind: 'scalar', scalar: 'u32' };
        if (e.callee === 'i32') return { kind: 'scalar', scalar: 'i32' };
        if (this.structs.has(e.callee)) return { kind: 'struct', name: e.callee };
        if (e.callee === 'distance' || e.callee === 'length' || e.callee === 'dot') {
          return { kind: 'scalar', scalar: 'f32' };
        }
        if (e.callee === 'arrayLength') return { kind: 'scalar', scalar: 'u32' };
        if (e.callee === 'normalize' || e.callee === 'fract' || e.callee === 'abs' || e.callee === 'clamp' || e.callee === 'mix') {
          return e.args[0] ? this.inferType(e.args[0]) : { kind: 'scalar', scalar: 'f32' };
        }
        if (e.callee === 'select') return e.args[0] ? this.inferType(e.args[0]) : { kind: 'scalar', scalar: 'f32' };
        const uf = this.fns.get(e.callee);
        if (uf) return uf.returnType;
        return { kind: 'scalar', scalar: 'f32' };
      }
    }
  }

  private emitExpr(e: Expr): string {
    switch (e.kind) {
      case 'number':
        if (e.suffix === 'u') return `${Math.trunc(e.value)}u`;
        if (e.suffix === 'i') return `${Math.trunc(e.value)}`;
        return Number.isInteger(e.value) ? `${e.value}.0f` : `${e.value}f`;
      case 'bool':
        return e.value ? '1' : '0';
      case 'ident': {
        const g = this.globals.get(e.name);
        if (g && g.addressSpace === 'uniform') {
          return `(*u_${g.name})`;
        }
        if (g && g.addressSpace === 'storage') {
          return `s_${g.name}`;
        }
        return e.name;
      }
      case 'unary': {
        const t = this.inferType(e.operand);
        const s = this.emitExpr(e.operand);
        if (e.op === '-' && isVec(t)) return `tg_v${t.size}_neg(${s})`;
        return `(${e.op}(${s}))`;
      }
      case 'member': {
        const ot = this.inferType(e.object);
        const os = this.emitExpr(e.object);
        if (ot.kind === 'vec' && e.property.length > 1) {
          const comps = e.property.split('').map((c) => `${os}.${c}`).join(', ');
          return `tg_v${e.property.length}_make(${comps})`;
        }
        return `(${os}).${e.property}`;
      }
      case 'index': {
        return `${this.emitExpr(e.object)}[(uint32_t)(${this.emitExpr(e.index)})]`;
      }
      case 'binary': {
        const lt = this.inferType(e.left);
        const rt = this.inferType(e.right);
        const ls = this.emitExpr(e.left);
        const rs = this.emitExpr(e.right);
        if (isVec(lt) || isVec(rt)) {
          const n = isVec(lt) ? lt.size : (rt as Extract<WgslType, { kind: 'vec' }>).size;
          const a = isVec(lt) ? ls : `tg_v${n}_splat(${ls})`;
          const b = isVec(rt) ? rs : `tg_v${n}_splat(${rs})`;
          const opMap: Record<string, string> = { '+': 'add', '-': 'sub', '*': 'mul', '/': 'div' };
          const fn = opMap[e.op];
          if (fn) return `tg_v${n}_${fn}(${a}, ${b})`;
        }
        return `((${ls}) ${e.op} (${rs}))`;
      }
      case 'call':
        return this.emitCall(e.callee, e.args);
    }
  }

  private emitCall(callee: string, args: Expr[]): string {
    if (callee === 'arrayLength') {
      if (args[0]?.kind === 'ident') return `len_${args[0].name}`;
      return '0u';
    }
    if (callee === 'f32') return `((float)(${args[0] ? this.emitExpr(args[0]) : '0.0f'}))`;
    if (callee === 'u32') return `((uint32_t)(${args[0] ? this.emitExpr(args[0]) : '0u'}))`;
    if (callee === 'i32') return `((int32_t)(${args[0] ? this.emitExpr(args[0]) : '0'}))`;

    if (callee === 'vec2f' || callee === 'vec3f' || callee === 'vec4f') {
      const n = Number(callee[3]);
      if (args.length === 0) return `tg_v${n}_splat(0.0f)`;
      if (args.length === 1) {
        const at = this.inferType(args[0]!);
        return isScalar(at) ? `tg_v${n}_splat(${this.emitExpr(args[0]!)})` : this.emitExpr(args[0]!);
      }
      return `tg_v${n}_make(${args.map((a) => this.emitExpr(a)).join(', ')})`;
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
      case 'fract':
        return isVec(t0) ? `tg_v${t0.size}_fract(${eArgs[0]})` : `tg_fractf(${eArgs[0]})`;
      case 'floor':
        return isVec(t0) ? `tg_v${t0.size}_floor(${eArgs[0]})` : `floorf(${eArgs[0]})`;
      case 'abs':
        return isVec(t0) ? `tg_v${t0.size}_abs(${eArgs[0]})` : `fabsf(${eArgs[0]})`;
      case 'clamp':
        return isVec(t0)
          ? `tg_v${t0.size}_clamp(${eArgs[0]}, ${eArgs[1]}, ${eArgs[2]})`
          : `tg_clampf(${eArgs[0]}, ${eArgs[1]}, ${eArgs[2]})`;
      case 'min':
        return `fminf(${eArgs[0]}, ${eArgs[1]})`;
      case 'max':
        return `fmaxf(${eArgs[0]}, ${eArgs[1]})`;
      case 'mix':
        return `((${eArgs[0]}) + ((${eArgs[1]}) - (${eArgs[0]})) * (${eArgs[2]}))`;
      case 'select':
        return `((${eArgs[2]}) ? (${eArgs[1]}) : (${eArgs[0]}))`;
      case 'sin': return `sinf(${eArgs[0]})`;
      case 'cos': return `cosf(${eArgs[0]})`;
      case 'sqrt': return `sqrtf(${eArgs[0]})`;
      case 'atan2': return `atan2f(${eArgs[0]}, ${eArgs[1]})`;
      default:
        return `${callee}(${eArgs.join(', ')})`;
    }
  }

  private emitStmt(s: Stmt, indent: string): string {
    switch (s.kind) {
      case 'block':
        return `${indent}{\n${s.stmts.map((x) => this.emitStmt(x, indent + '  ')).join('\n')}\n${indent}}`;
      case 'var': {
        const t = s.type ?? (s.init ? this.inferType(s.init) : { kind: 'scalar', scalar: 'f32' });
        this.varTypes.set(s.name, t);
        if (s.init) {
          return `${indent}${cType(t)} ${s.name} = ${this.emitExpr(s.init)};`;
        }
        return `${indent}${cType(t)} ${s.name} = {0};`;
      }
      case 'inc':
        return `${indent}${this.emitExpr(s.target)}${s.delta > 0 ? '++' : '--'};`;
      case 'assign': {
        const lt = this.inferType(s.lhs);
        if (s.op !== '=' && isVec(lt)) {
          const op = s.op[0]!;
          const rhsExpr: Expr = { kind: 'binary', op, left: s.lhs, right: s.rhs };
          return `${indent}${this.emitExpr(s.lhs)} = ${this.emitExpr(rhsExpr)};`;
        }
        return `${indent}${this.emitExpr(s.lhs)} ${s.op} ${this.emitExpr(s.rhs)};`;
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
        return s.value ? `${indent}return ${this.emitExpr(s.value)};` : `${indent}return;`;
      case 'expr':
        return `${indent}${this.emitExpr(s.expr)};`;
      case 'discard':
        return `${indent}return;`;
    }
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

    const lines: string[] = [];
    lines.push(`/* Auto-generated by pocket-typegpu WGSL -> Cell SPU C99 Compute Compiler */`);
    lines.push(`/* Kernel: ${this.kernelName} (entry: ${entry.name}) */`);
    lines.push('');

    // Emit only structs referenced by compute uniforms/storages (avoids collisions with render structs)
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
      if (g.addressSpace === 'uniform' || g.addressSpace === 'storage') {
        markStruct(g.type);
      }
    }
    for (const st of this.structs.values()) {
      if (!usedStructs.has(st.name)) continue;
      lines.push(`typedef struct {`);
      for (const f of st.fields) {
        lines.push(`  ${cType(f.type)} ${f.name};`);
      }
      lines.push(`} tg_${st.name};`);
      lines.push('');
    }

    // Global consts
    for (const c of this.consts.values()) {
      const t = c.type ?? this.inferType(c.init);
      lines.push(`static const ${cType(t)} ${c.name} = ${this.emitExpr(c.init)};`);
    }
    if (this.consts.size > 0) lines.push('');

    // Collect uniform & storage bindings
    const uniformParams: string[] = [];
    const storageParams: string[] = [];
    let storageSlot = 0;

    for (const g of this.globals.values()) {
      if (g.addressSpace === 'uniform') {
        uniformParams.push(`const ${cType(g.type)} *u_${g.name}`);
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
      } else if (g.addressSpace === 'storage') {
        const elemType = g.type.kind === 'array' ? g.type.elem : g.type;
        const elemBytes = typeByteSize(elemType, this.structs);
        const isRw = g.accessMode === 'read_write';
        this.storages.push({
          name: g.name,
          slot: storageSlot,
          elemType: cType(elemType),
          elemBytes,
          access: isRw ? 'read_write' : 'read',
        });
        storageParams.push(
          `${isRw ? '' : 'const '}${cType(elemType)} *s_${g.name}, uint32_t len_${g.name}`,
        );
        storageSlot++;
      }
    }

    // Helper functions
    for (const fn of this.fns.values()) {
      if (fn === entry) continue;
      const pList = fn.params.map((p) => {
        this.varTypes.set(p.name, p.type);
        return `${cType(p.type)} ${p.name}`;
      });
      lines.push(`static inline __attribute__((unused)) ${cType(fn.returnType)} ${fn.name}(${pList.join(', ')}) {`);
      for (const s of fn.body) lines.push(this.emitStmt(s, '  '));
      lines.push(`}`);
      lines.push('');
    }

    // Entry point signature
    const gidParam = entry.params.find((p) => p.attrs.some((a) => a.name === 'builtin'));
    const gidName = gidParam?.name ?? 'gid';
    this.varTypes.set(gidName, { kind: 'vec', size: 3, scalar: 'u32' });

    const allParams = [
      `tg_uvec3 ${gidName}`,
      ...uniformParams,
      ...storageParams,
    ];
    lines.push(`static void tg_kernel_${this.kernelName}_item(${allParams.join(', ')}) {`);
    for (const g of this.globals.values()) {
      if (g.addressSpace === 'storage') lines.push(`  (void)len_${g.name};`);
    }
    for (const s of entry.body) lines.push(this.emitStmt(s, '  '));
    lines.push(`}`);

    return {
      kernelName: this.kernelName,
      entryPoint: entry.name,
      cSource: lines.join('\n') + '\n',
      workgroupSize: wg,
      storages: this.storages,
      uniforms: this.uniformFields,
      uniformFloats: this.uniformFloatCursor,
    };
  }
}

export function compileWgslToSpu(mod: WgslModule, kernelName: string): SpuCompileResult {
  const emitter = new SpuEmitter(mod, kernelName);
  return emitter.compile();
}
