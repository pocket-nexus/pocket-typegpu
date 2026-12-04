/**
 * TypeGPU 'use gpu' TypeScript (TGSL) -> Standard WGSL Frontend Transpiler.
 *
 * Parses real TypeScript shader modules containing `'use gpu'` functions, `d.*` schemas,
 * `std.*` builtins, `tgpu.vertexFn` / `tgpu.fragmentFn` / `tgpu.computeFn` / `tgpu.fn`,
 * `tgpu.unroll`, `tgpu.accessor`, `tgpu.slot`, closure constants, cross-file helper imports,
 * and built-in `@typegpu/color` & `@typegpu/sdf` standard libraries, emitting standard WGSL
 * ready for pocket-typegpu's NV40 (PS3 RSX) and Cell 6xSPU backends.
 */

import { existsSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import ts from 'typescript';

export interface TranspiledShaderStages {
  vertexWgsl?: string;
  fragmentWgsl?: string;
  computeWgsl?: string;
  /** Combined full WGSL module text */
  fullWgsl: string;
}

export interface TgslTranspileOptions {
  /** Optional slot substitutions: map slot variable name -> target helper function name */
  slots?: Record<string, string>;
  /** Optional accessor substitutions: map accessor variable name -> WGSL expression or uniform path */
  accessors?: Record<string, string>;
  /** Optional compile-time closure constants to inline (identifier -> number or WGSL literal string) */
  constants?: Record<string, number | string>;
  /** Base directory for resolving relative cross-file helper imports (e.g. './utils.ts') */
  baseDir?: string;
  /** Custom import resolver hook (returns TS source string for an import specifier, or undefined) */
  resolveImport?: (specifier: string) => string | undefined;
  /** Optional named vertexFn variable to select when a file defines multiple vertex stages */
  vertexEntry?: string;
  /** Optional named fragmentFn variable to select when a file defines multiple fragment stages */
  fragmentEntry?: string;
  /** Optional named computeFn variable to select when a file defines multiple compute kernels */
  computeEntry?: string;
}

interface StructFieldInfo {
  name: string;
  wgslType: string;
}

interface StructInfo {
  name: string;
  fields: StructFieldInfo[];
}

interface BuiltinStdlibEntry {
  deps: string[];
  wgsl: string;
}

/**
 * Built-in WGSL implementations for official `@typegpu/color` and `@typegpu/sdf` functions.
 * Transitive dependencies are injected automatically in topological order when referenced.
 */
const STDLIB_REGISTRY: Record<string, BuiltinStdlibEntry> = {
  // ---------------- @typegpu/color ----------------
  srgbToLinear: {
    deps: [],
    wgsl: `fn srgbToLinear(rgb: vec3f) -> vec3f {
  return select(
    rgb / 12.92,
    pow((rgb + vec3f(0.055)) / 1.055, vec3f(2.4)),
    gt(rgb, vec3f(0.04045))
  );
}`,
  },
  linearToSrgb: {
    deps: [],
    wgsl: `fn linearToSrgb(linear: vec3f) -> vec3f {
  let c = clamp(linear, vec3f(0.0), vec3f(1.0));
  return select(
    12.92 * c,
    1.055 * pow(c, vec3f(0.41666667)) - vec3f(0.055),
    gt(c, vec3f(0.0031308))
  );
}`,
  },
  oklabToLinearRgb: {
    deps: [],
    wgsl: `fn oklabToLinearRgb(lab: vec3f) -> vec3f {
  let l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
  let m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
  let s_ = lab.x - 0.0894841775 * lab.y - 1.291485548 * lab.z;
  let l = l_ * l_ * l_;
  let m = m_ * m_ * m_;
  let s = s_ * s_ * s_;
  return vec3f(
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s
  );
}`,
  },
  linearRgbToOklab: {
    deps: [],
    wgsl: `fn linearRgbToOklab(rgb: vec3f) -> vec3f {
  let l = 0.4122214708 * rgb.x + 0.5363325363 * rgb.y + 0.0514459929 * rgb.z;
  let m = 0.2119034982 * rgb.x + 0.6806995451 * rgb.y + 0.1073969566 * rgb.z;
  let s = 0.0883024619 * rgb.x + 0.2817188376 * rgb.y + 0.6299787005 * rgb.z;
  let l_ = sign(l) * pow(abs(l), 0.33333334);
  let m_ = sign(m) * pow(abs(m), 0.33333334);
  let s_ = sign(s) * pow(abs(s), 0.33333334);
  return vec3f(
    0.2104542553 * l_ + 0.793617785 * m_ - 0.0040720468 * s_,
    1.9779984951 * l_ - 2.428592205 * m_ + 0.4505937099 * s_,
    0.0259040371 * l_ + 0.7827717662 * m_ - 0.808675766 * s_
  );
}`,
  },
  oklabToRgb: {
    deps: ['oklabToLinearRgb', 'linearToSrgb'],
    wgsl: `fn oklabToRgb(lab: vec3f) -> vec3f {
  return linearToSrgb(oklabToLinearRgb(lab));
}`,
  },
  rgbToOklab: {
    deps: ['srgbToLinear', 'linearRgbToOklab'],
    wgsl: `fn rgbToOklab(rgb: vec3f) -> vec3f {
  return linearRgbToOklab(srgbToLinear(rgb));
}`,
  },

  // ---------------- @typegpu/sdf ----------------
  sdCircle: {
    deps: [],
    wgsl: `fn sdCircle(p: vec2f, r: f32) -> f32 {
  return length(p) - r;
}`,
  },
  sdDisk: {
    deps: [],
    wgsl: `fn sdDisk(p: vec2f, r: f32) -> f32 {
  return length(p) - r;
}`,
  },
  sdBox2d: {
    deps: [],
    wgsl: `fn sdBox2d(p: vec2f, b: vec2f) -> f32 {
  let q = abs(p) - b;
  return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0);
}`,
  },
  sdRoundedBox2d: {
    deps: [],
    wgsl: `fn sdRoundedBox2d(p: vec2f, b: vec2f, r: f32) -> f32 {
  let q = abs(p) - b + vec2f(r);
  return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - r;
}`,
  },
  sdBox3d: {
    deps: [],
    wgsl: `fn sdBox3d(p: vec3f, b: vec3f) -> f32 {
  let q = abs(p) - b;
  return length(max(q, vec3f(0.0))) + min(max(max(q.x, q.y), q.z), 0.0);
}`,
  },
  sdRoundedBox3d: {
    deps: [],
    wgsl: `fn sdRoundedBox3d(p: vec3f, b: vec3f, r: f32) -> f32 {
  let q = abs(p) - b + vec3f(r);
  return length(max(q, vec3f(0.0))) + min(max(max(q.x, q.y), q.z), 0.0) - r;
}`,
  },
  sdBoxFrame3d: {
    deps: [],
    wgsl: `fn sdBoxFrame3d(p: vec3f, b: vec3f, e: f32) -> f32 {
  let p1 = abs(p) - b;
  let q = abs(p1 + vec3f(e)) - vec3f(e);
  let d1 = length(max(vec3f(p1.x, q.y, q.z), vec3f(0.0))) + min(max(p1.x, max(q.y, q.z)), 0.0);
  let d2 = length(max(vec3f(q.x, p1.y, q.z), vec3f(0.0))) + min(max(q.x, max(p1.y, q.z)), 0.0);
  let d3 = length(max(vec3f(q.x, q.y, p1.z), vec3f(0.0))) + min(max(q.x, max(q.y, p1.z)), 0.0);
  return min(min(d1, d2), d3);
}`,
  },
  sdSphere: {
    deps: [],
    wgsl: `fn sdSphere(p: vec3f, r: f32) -> f32 {
  return length(p) - r;
}`,
  },
  sdPlane: {
    deps: [],
    wgsl: `fn sdPlane(p: vec3f, n: vec3f, h: f32) -> f32 {
  return dot(p, n) + h;
}`,
  },
  sdTorus: {
    deps: [],
    wgsl: `fn sdTorus(p: vec3f, majorR: f32, minorR: f32) -> f32 {
  let q = vec2f(length(p.xz) - majorR, p.y);
  return length(q) - minorR;
}`,
  },
};

function mapTsTypeNode(node: ts.TypeNode | undefined, sf?: ts.SourceFile): string {
  if (!node) return 'f32';
  const txt = (sf ? node.getText(sf) : node.getText()).trim();
  const map: Record<string, string> = {
    number: 'f32',
    boolean: 'bool',
    void: 'void',
    'd.f32': 'f32',
    'd.u32': 'u32',
    'd.i32': 'i32',
    'd.v2f': 'vec2f',
    'd.v3f': 'vec3f',
    'd.v4f': 'vec4f',
    'd.v2u': 'vec2u',
    'd.v3u': 'vec3u',
    'd.v4u': 'vec4u',
    'd.v2i': 'vec2i',
    'd.v3i': 'vec3i',
    'd.v4i': 'vec4i',
    'd.vec2f': 'vec2f',
    'd.vec3f': 'vec3f',
    'd.vec4f': 'vec4f',
    'd.vec2i': 'vec2i',
    'd.vec3i': 'vec3i',
    'd.vec4i': 'vec4i',
    'd.m2x2f': 'mat2x2f',
    'd.m3x3f': 'mat3x3f',
    'd.m4x4f': 'mat4x4f',
    f32: 'f32',
    u32: 'u32',
    i32: 'i32',
    v2f: 'vec2f',
    v3f: 'vec3f',
    v4f: 'vec4f',
    v2i: 'vec2i',
    v3i: 'vec3i',
    v4i: 'vec4i',
    vec2f: 'vec2f',
    vec3f: 'vec3f',
    vec4f: 'vec4f',
    vec2u: 'vec2u',
    vec3u: 'vec3u',
    vec4u: 'vec4u',
    vec2i: 'vec2i',
    vec3i: 'vec3i',
    vec4i: 'vec4i',
    mat2x2f: 'mat2x2f',
    mat3x3f: 'mat3x3f',
    mat4x4f: 'mat4x4f',
  };
  return map[txt] ?? txt;
}

function mapSchemaExpr(
  expr: ts.Expression,
  sf?: ts.SourceFile,
  evalNum?: (e: ts.Expression) => number | null,
): string {
  const txt = (sf ? expr.getText(sf) : expr.getText()).trim();
  const direct: Record<string, string> = {
    'd.f32': 'f32',
    'd.u32': 'u32',
    'd.i32': 'i32',
    'd.bool': 'bool',
    'd.vec2f': 'vec2f',
    'd.vec3f': 'vec3f',
    'd.vec4f': 'vec4f',
    'd.vec2u': 'vec2u',
    'd.vec3u': 'vec3u',
    'd.vec4u': 'vec4u',
    'd.vec2i': 'vec2i',
    'd.vec3i': 'vec3i',
    'd.vec4i': 'vec4i',
    'd.mat2x2f': 'mat2x2f',
    'd.mat3x3f': 'mat3x3f',
    'd.mat4x4f': 'mat4x4f',
    f32: 'f32',
    u32: 'u32',
    i32: 'i32',
    bool: 'bool',
    vec2f: 'vec2f',
    vec3f: 'vec3f',
    vec4f: 'vec4f',
    vec2u: 'vec2u',
    vec3u: 'vec3u',
    vec4u: 'vec4u',
    vec2i: 'vec2i',
    vec3i: 'vec3i',
    vec4i: 'vec4i',
    mat2x2f: 'mat2x2f',
    mat3x3f: 'mat3x3f',
    mat4x4f: 'mat4x4f',
  };
  if (txt in direct) return direct[txt]!;
  if (ts.isCallExpression(expr)) {
    const callee = (sf ? expr.expression.getText(sf) : expr.expression.getText()).trim();
    if ((callee === 'd.atomic' || callee === 'atomic') && expr.arguments[0]) {
      const inner = mapSchemaExpr(expr.arguments[0], sf, evalNum);
      return `atomic<${inner}>`;
    }
    if ((callee === 'd.arrayOf' || callee === 'arrayOf') && expr.arguments[0]) {
      const elem = mapSchemaExpr(expr.arguments[0], sf, evalNum);
      if (expr.arguments[1]) {
        const n = evalNum ? evalNum(expr.arguments[1]) : null;
        const lenStr = n !== null ? String(Math.trunc(n)) : (sf ? expr.arguments[1].getText(sf) : expr.arguments[1].getText()).trim();
        return `array<${elem}, ${lenStr}>`;
      }
      return `array<${elem}>`;
    }
  }
  return txt;
}

function hasUseGpuDirective(body: ts.ConciseBody): boolean {
  if (!ts.isBlock(body) || body.statements.length === 0) return false;
  const first = body.statements[0]!;
  if (ts.isExpressionStatement(first) && ts.isStringLiteral(first.expression)) {
    return first.expression.text === 'use gpu';
  }
  return false;
}

class TgslTranspiler {
  private sf: ts.SourceFile;
  private readonly structs = new Map<string, StructInfo>();
  private readonly slots: Record<string, string>;
  private readonly accessors: Record<string, string>;
  private readonly injectedConsts = new Map<string, string>();
  private readonly constNums = new Map<string, number>();
  private readonly constSubstStack: Map<string, string>[] = [];
  private readonly accessorDefaults = new Map<string, string>();
  private readonly definedHelpers = new Set<string>();
  private readonly usedStdlib = new Set<string>();
  private readonly visitedImports = new Set<string>();
  private readonly baseDir?: string;
  private readonly resolveImport?: (specifier: string) => string | undefined;
  private readonly selectedVertexEntry?: string;
  private readonly selectedFragmentEntry?: string;
  private readonly selectedComputeEntry?: string;

  private readonly commonDecls: string[] = [];
  private readonly helperFns: string[] = [];
  private readonly vertexEntries = new Map<string, { decls: string[]; code: string }>();
  private readonly fragmentEntries = new Map<string, { decls: string[]; code: string }>();
  private readonly computeEntries = new Map<string, { decls: string[]; code: string }>();
  private nextBinding = 0;

  // Stage-specific resource declarations (uniforms/storages/textures)
  private readonly stageResources = new Map<string, string>(); // varName -> wgsl decl
  private readonly resourceStage = new Map<string, 'all' | 'vertex' | 'fragment' | 'compute'>();

  constructor(sf: ts.SourceFile, options?: TgslTranspileOptions) {
    this.sf = sf;
    this.slots = options?.slots ?? {};
    this.accessors = options?.accessors ?? {};
    this.baseDir = options?.baseDir;
    this.resolveImport = options?.resolveImport;
    this.selectedVertexEntry = options?.vertexEntry;
    this.selectedFragmentEntry = options?.fragmentEntry;
    this.selectedComputeEntry = options?.computeEntry;
    if (options?.constants) {
      for (const [k, v] of Object.entries(options.constants)) {
        if (typeof v === 'number') {
          this.constNums.set(k, v);
          this.injectedConsts.set(k, Number.isInteger(v) ? `${v}.0` : String(v));
        } else {
          this.injectedConsts.set(k, v);
        }
      }
    }
  }

  private lookupConstSubst(name: string): string | undefined {
    for (let i = this.constSubstStack.length - 1; i >= 0; i--) {
      const hit = this.constSubstStack[i]!.get(name);
      if (hit !== undefined) return hit;
    }
    return this.injectedConsts.get(name);
  }

  private evalCompileTimeNumber(node: ts.Expression): number | null {
    if (ts.isParenthesizedExpression(node)) return this.evalCompileTimeNumber(node.expression);
    if (ts.isNumericLiteral(node)) return Number(node.text);
    if (ts.isPrefixUnaryExpression(node) && node.operator === ts.SyntaxKind.MinusToken) {
      const v = this.evalCompileTimeNumber(node.operand);
      return v !== null ? -v : null;
    }
    if (ts.isIdentifier(node)) {
      const sub = this.lookupConstSubst(node.text);
      if (sub !== undefined && !Number.isNaN(Number(sub))) return Number(sub);
      const c = this.constNums.get(node.text);
      return c !== undefined ? c : null;
    }
    if (ts.isBinaryExpression(node)) {
      const l = this.evalCompileTimeNumber(node.left);
      const r = this.evalCompileTimeNumber(node.right);
      if (l === null || r === null) return null;
      const op = node.operatorToken.getText(this.sf);
      if (op === '+') return l + r;
      if (op === '-') return l - r;
      if (op === '*') return l * r;
      if (op === '/') return l / r;
    }
    return null;
  }

  private markStdlibUsed(name: string) {
    if (this.definedHelpers.has(name)) return;
    const entry = STDLIB_REGISTRY[name];
    if (!entry) return;
    if (this.usedStdlib.has(name)) return;
    for (const dep of entry.deps) {
      this.markStdlibUsed(dep);
    }
    this.usedStdlib.add(name);
  }

  private emitExpr(node: ts.Expression): string {
    if (ts.isParenthesizedExpression(node)) {
      return `(${this.emitExpr(node.expression)})`;
    }
    if (ts.isNumericLiteral(node)) {
      return node.text;
    }
    if (node.kind === ts.SyntaxKind.TrueKeyword) return 'true';
    if (node.kind === ts.SyntaxKind.FalseKeyword) return 'false';
    if (ts.isIdentifier(node)) {
      const name = node.text;
      const sub = this.lookupConstSubst(name);
      if (sub !== undefined) return sub;
      return this.slots[name] ?? this.accessors[name] ?? name;
    }
    if (ts.isPrefixUnaryExpression(node)) {
      const opMap: Partial<Record<ts.PrefixUnaryOperator, string>> = {
        [ts.SyntaxKind.MinusToken]: '-',
        [ts.SyntaxKind.PlusToken]: '+',
        [ts.SyntaxKind.ExclamationToken]: '!',
        [ts.SyntaxKind.TildeToken]: '~',
      };
      const op = opMap[node.operator] ?? '-';
      return `${op}${this.emitExpr(node.operand)}`;
    }
    if (ts.isPostfixUnaryExpression(node)) {
      const op = node.operator === ts.SyntaxKind.PlusPlusToken ? '++' : '--';
      return `${this.emitExpr(node.operand)}${op}`;
    }
    if (ts.isPropertyAccessExpression(node)) {
      const prop = node.name.text;
      // TypeGPU resource / slot / accessor dereference: `foo.$`
      if (prop === '$') {
        const rawBase = node.expression.getText(this.sf).trim();
        if (this.accessors[rawBase] !== undefined) return this.accessors[rawBase]!;
        if (this.slots[rawBase] !== undefined) return this.slots[rawBase]!;
        if (this.accessorDefaults.has(rawBase)) return this.accessorDefaults.get(rawBase)!;
        const base = this.emitExpr(node.expression);
        return this.accessors[base] ?? this.slots[base] ?? base;
      }
      return `${this.emitExpr(node.expression)}.${prop}`;
    }
    if (ts.isElementAccessExpression(node)) {
      return `${this.emitExpr(node.expression)}[${this.emitExpr(node.argumentExpression)}]`;
    }
    if (ts.isArrayLiteralExpression(node)) {
      const elems = node.elements.map((e) => this.emitExpr(e));
      let elemType = 'f32';
      const first = node.elements[0];
      if (first && ts.isCallExpression(first)) {
        const c = first.expression.getText(this.sf).trim();
        if (c === 'd.vec2f' || c === 'vec2f') elemType = 'vec2f';
        else if (c === 'd.vec3f' || c === 'vec3f') elemType = 'vec3f';
        else if (c === 'd.vec4f' || c === 'vec4f') elemType = 'vec4f';
      }
      return `array<${elemType}, ${elems.length}>(${elems.join(', ')})`;
    }
    if (ts.isBinaryExpression(node)) {
      if (node.operatorToken.kind === ts.SyntaxKind.AsteriskAsteriskToken) {
        return `pow(${this.emitExpr(node.left)}, ${this.emitExpr(node.right)})`;
      }
      let op = node.operatorToken.getText(this.sf);
      if (op === '===') op = '==';
      if (op === '!==') op = '!=';
      if (op === '=' || op === '+=' || op === '-=' || op === '*=' || op === '/=' || op === '|=' || op === '&=') {
        return `${this.emitExpr(node.left)} ${op} ${this.emitExpr(node.right)}`;
      }
      return `(${this.emitExpr(node.left)} ${op} ${this.emitExpr(node.right)})`;
    }
    if (ts.isConditionalExpression(node)) {
      return `select(${this.emitExpr(node.whenFalse)}, ${this.emitExpr(node.whenTrue)}, ${this.emitExpr(node.condition)})`;
    }
    if (ts.isCallExpression(node)) {
      return this.emitCall(node);
    }
    if (ts.isAsExpression(node)) {
      return this.emitExpr(node.expression);
    }
    throw new Error(`TGSL transpiler: unsupported expression '${node.getText(this.sf)}'`);
  }

  private emitCall(node: ts.CallExpression): string {
    const args = node.arguments;

    // TypeGPU vector method chaining: a.add(b), a.sub(b), a.mul(b), a.div(b)
    if (ts.isPropertyAccessExpression(node.expression) && args.length === 1) {
      const m = node.expression.name.text;
      const objRaw = node.expression.expression.getText(this.sf).trim();
      if (
        objRaw !== 'std' &&
        objRaw !== 'd' &&
        objRaw !== 'tgpu' &&
        objRaw !== 'color' &&
        objRaw !== 'sdf'
      ) {
        if (m === 'add') return `(${this.emitExpr(node.expression.expression)} + ${this.emitExpr(args[0]!)})`;
        if (m === 'sub') return `(${this.emitExpr(node.expression.expression)} - ${this.emitExpr(args[0]!)})`;
        if (m === 'mul') return `(${this.emitExpr(node.expression.expression)} * ${this.emitExpr(args[0]!)})`;
        if (m === 'div') return `(${this.emitExpr(node.expression.expression)} / ${this.emitExpr(args[0]!)})`;
      }
    }

    const rawCallee = node.expression.getText(this.sf).trim();

    // Strip `d.`, `std.`, `color.`, `sdf.` namespace prefixes
    let callee = rawCallee;
    if (callee.startsWith('d.')) callee = callee.slice(2);
    else if (callee.startsWith('std.')) callee = callee.slice(4);
    else if (callee.startsWith('color.')) callee = callee.slice(6);
    else if (callee.startsWith('sdf.')) callee = callee.slice(4);
    else if (callee.endsWith('.$')) {
      const base = callee.slice(0, -2);
      callee = this.slots[base] ?? this.accessors[base] ?? base;
    } else if (this.slots[callee]) {
      callee = this.slots[callee]!;
    } else if (this.accessors[callee]) {
      callee = this.accessors[callee]!;
    }

    // `std.neg(a)` -> unary minus
    if (args.length === 1 && callee === 'neg') {
      return `(-${this.emitExpr(args[0]!)})`;
    }

    // `std.mul(a, b)` / `std.add(a, b)` / `std.sub(a, b)` / `std.div(a, b)` -> WGSL operators
    if (args.length === 2) {
      if (callee === 'mul') return `(${this.emitExpr(args[0]!)} * ${this.emitExpr(args[1]!)})`;
      if (callee === 'add') return `(${this.emitExpr(args[0]!)} + ${this.emitExpr(args[1]!)})`;
      if (callee === 'sub') return `(${this.emitExpr(args[0]!)} - ${this.emitExpr(args[1]!)})`;
      if (callee === 'div') return `(${this.emitExpr(args[0]!)} / ${this.emitExpr(args[1]!)})`;
    }

    // Auto-inject built-in @typegpu/color or @typegpu/sdf helpers if called
    if (callee in STDLIB_REGISTRY) {
      this.markStdlibUsed(callee);
    }

    // WGSL atomic intrinsics: auto-prefix first arg with '&' pointer operator
    if (
      (callee === 'atomicAdd' ||
        callee === 'atomicSub' ||
        callee === 'atomicMax' ||
        callee === 'atomicMin' ||
        callee === 'atomicAnd' ||
        callee === 'atomicOr' ||
        callee === 'atomicXor' ||
        callee === 'atomicExchange' ||
        callee === 'atomicLoad' ||
        callee === 'atomicStore' ||
        callee === 'atomicCompareExchangeWeak') &&
      args.length >= 1
    ) {
      const a0 = this.emitExpr(args[0]!);
      const ptrArg = a0.startsWith('&') ? a0 : `&${a0}`;
      const rest = args.slice(1).map((a) => this.emitExpr(a));
      return `${callee}(${[ptrArg, ...rest].join(', ')})`;
    }

    // Special u32/i32/f32 literal casts
    if ((callee === 'u32' || callee === 'i32' || callee === 'f32') && args.length === 1 && ts.isNumericLiteral(args[0]!)) {
      const suf = callee === 'u32' ? 'u' : callee === 'i32' ? 'i' : '';
      return `${args[0]!.text}${suf}`;
    }

    // Struct construction with named object literal: StructName({ a: 1, b: 2 })
    const st = this.structs.get(callee);
    if (st && args.length === 1 && ts.isObjectLiteralExpression(args[0]!)) {
      const propMap = new Map<string, string>();
      for (const p of args[0]!.properties) {
        if (ts.isPropertyAssignment(p)) {
          propMap.set(p.name.getText(this.sf), this.emitExpr(p.initializer));
        } else if (ts.isShorthandPropertyAssignment(p)) {
          propMap.set(p.name.text, p.name.text);
        }
      }
      const ordered = st.fields.map((f) => propMap.get(f.name) ?? '0.0');
      return `${st.name}(${ordered.join(', ')})`;
    }

    return `${callee}(${args.map((a) => this.emitExpr(a)).join(', ')})`;
  }

  private emitUnroll(call: ts.CallExpression, indent: string, outStruct?: StructInfo): string {
    const countExpr = call.arguments[0];
    const bodyArg = call.arguments[1];
    if (!countExpr || !bodyArg || (!ts.isArrowFunction(bodyArg) && !ts.isFunctionExpression(bodyArg))) {
      throw new Error(`tgpu.unroll expects (count, (i) => { ... })`);
    }
    const countVal = this.evalCompileTimeNumber(countExpr);
    if (countVal === null || countVal < 0 || countVal > 256) {
      throw new Error(`tgpu.unroll count must be a compile-time constant in [0..256], got '${countExpr.getText(this.sf)}'`);
    }
    const count = Math.floor(countVal);
    const paramName = bodyArg.parameters[0]?.name.getText(this.sf);
    const chunks: string[] = [];

    for (let k = 0; k < count; k++) {
      const subst = new Map<string, string>();
      if (paramName) subst.set(paramName, `${k}.0`);
      this.constSubstStack.push(subst);
      if (ts.isBlock(bodyArg.body)) {
        const inner = bodyArg.body.statements
          .map((s) => this.emitStmt(s, indent + '  ', outStruct))
          .filter(Boolean)
          .join('\n');
        chunks.push(`${indent}{\n${inner}\n${indent}}`);
      } else {
        chunks.push(`${indent}${this.emitExpr(bodyArg.body)};`);
      }
      this.constSubstStack.pop();
    }
    return chunks.join('\n');
  }

  private emitStmt(stmt: ts.Statement, indent: string, outStruct?: StructInfo): string {
    if (ts.isExpressionStatement(stmt)) {
      if (ts.isStringLiteral(stmt.expression) && stmt.expression.text === 'use gpu') {
        return '';
      }
      // Compile-time unrolling: tgpu.unroll(N, (i) => { ... })
      if (ts.isCallExpression(stmt.expression)) {
        const c = stmt.expression.expression.getText(this.sf).trim();
        if (c === 'tgpu.unroll' || c === 'unroll') {
          return this.emitUnroll(stmt.expression, indent, outStruct);
        }
      }
      return `${indent}${this.emitExpr(stmt.expression)};`;
    }
    if (ts.isVariableStatement(stmt)) {
      const isConst = (stmt.declarationList.flags & ts.NodeFlags.Const) !== 0;
      const kw = isConst ? 'let' : 'var';
      const lines: string[] = [];
      for (const decl of stmt.declarationList.declarations) {
        const name = decl.name.getText(this.sf);
        const typeStr = decl.type ? `: ${mapTsTypeNode(decl.type, this.sf)}` : '';
        if (decl.initializer) {
          lines.push(`${indent}${kw} ${name}${typeStr} = ${this.emitExpr(decl.initializer)};`);
        } else {
          lines.push(`${indent}var ${name}${typeStr};`);
        }
      }
      return lines.join('\n');
    }
    if (ts.isReturnStatement(stmt)) {
      if (!stmt.expression) return `${indent}return;`;
      if (outStruct && ts.isObjectLiteralExpression(stmt.expression)) {
        const propMap = new Map<string, string>();
        for (const p of stmt.expression.properties) {
          if (ts.isPropertyAssignment(p)) {
            propMap.set(p.name.getText(this.sf), this.emitExpr(p.initializer));
          } else if (ts.isShorthandPropertyAssignment(p)) {
            propMap.set(p.name.text, p.name.text);
          }
        }
        const ordered = outStruct.fields.map((f) => propMap.get(f.name) ?? '0.0');
        return `${indent}return ${outStruct.name}(${ordered.join(', ')});`;
      }
      return `${indent}return ${this.emitExpr(stmt.expression)};`;
    }
    if (ts.isIfStatement(stmt)) {
      let out = `${indent}if (${this.emitExpr(stmt.expression)}) {\n`;
      out += this.emitStmtOrBlock(stmt.thenStatement, indent + '  ', outStruct);
      out += `\n${indent}}`;
      if (stmt.elseStatement) {
        if (ts.isIfStatement(stmt.elseStatement)) {
          out += ` else ${this.emitStmt(stmt.elseStatement, indent, outStruct).trimStart()}`;
        } else {
          out += ` else {\n${this.emitStmtOrBlock(stmt.elseStatement, indent + '  ', outStruct)}\n${indent}}`;
        }
      }
      return out;
    }
    if (ts.isForStatement(stmt)) {
      let initStr = '';
      if (stmt.initializer) {
        if (ts.isVariableDeclarationList(stmt.initializer)) {
          const d0 = stmt.initializer.declarations[0]!;
          const nm = d0.name.getText(this.sf);
          const tp = d0.type ? `: ${mapTsTypeNode(d0.type, this.sf)}` : ': f32';
          const iv = d0.initializer ? this.emitExpr(d0.initializer) : '0.0';
          initStr = `var ${nm}${tp} = ${iv}`;
        } else {
          initStr = this.emitExpr(stmt.initializer);
        }
      }
      const condStr = stmt.condition ? this.emitExpr(stmt.condition) : '';
      const incStr = stmt.incrementor ? this.emitExpr(stmt.incrementor) : '';
      const bodyStr = this.emitStmtOrBlock(stmt.statement, indent + '  ', outStruct);
      return `${indent}for (${initStr}; ${condStr}; ${incStr}) {\n${bodyStr}\n${indent}}`;
    }
    if (ts.isWhileStatement(stmt)) {
      const condStr = this.emitExpr(stmt.expression);
      const bodyStr = this.emitStmtOrBlock(stmt.statement, indent + '  ', outStruct);
      return `${indent}while (${condStr}) {\n${bodyStr}\n${indent}}`;
    }
    if (ts.isSwitchStatement(stmt)) {
      const exprStr = this.emitExpr(stmt.expression);
      const clauseLines: string[] = [];
      for (const cl of stmt.caseBlock.clauses) {
        // Unwrap single block `case X: { ... break; }` so break is cleanly stripped
        const rawStmts: readonly ts.Statement[] =
          cl.statements.length === 1 && ts.isBlock(cl.statements[0]!)
            ? cl.statements[0]!.statements
            : cl.statements;
        const bodyStmts = rawStmts
          .filter((s) => !ts.isBreakStatement(s))
          .map((s) => this.emitStmt(s, indent + '    ', outStruct))
          .filter(Boolean)
          .join('\n');
        if (ts.isCaseClause(cl)) {
          clauseLines.push(`${indent}  case ${this.emitExpr(cl.expression)}: {\n${bodyStmts}\n${indent}  }`);
        } else {
          clauseLines.push(`${indent}  default: {\n${bodyStmts}\n${indent}  }`);
        }
      }
      return `${indent}switch (${exprStr}) {\n${clauseLines.join('\n')}\n${indent}}`;
    }
    if (ts.isBreakStatement(stmt)) return `${indent}break;`;
    if (ts.isContinueStatement(stmt)) return `${indent}continue;`;
    if (ts.isBlock(stmt)) {
      const inner = stmt.statements
        .map((s) => this.emitStmt(s, indent + '  ', outStruct))
        .filter(Boolean)
        .join('\n');
      return `${indent}{\n${inner}\n${indent}}`;
    }
    throw new Error(`TGSL transpiler: unsupported statement '${stmt.getText(this.sf)}'`);
  }

  private emitStmtOrBlock(stmt: ts.Statement, indent: string, outStruct?: StructInfo): string {
    if (ts.isBlock(stmt)) {
      return stmt.statements
        .map((s) => this.emitStmt(s, indent, outStruct))
        .filter(Boolean)
        .join('\n');
    }
    return this.emitStmt(stmt, indent, outStruct);
  }

  private parseStructLiteral(name: string, obj: ts.ObjectLiteralExpression): StructInfo {
    const fields: StructFieldInfo[] = [];
    for (const p of obj.properties) {
      if (ts.isPropertyAssignment(p)) {
        const fname = p.name.getText(this.sf);
        const ftype = mapSchemaExpr(p.initializer, this.sf);
        fields.push({ name: fname, wgslType: ftype });
      }
    }
    const info: StructInfo = { name, fields };
    this.structs.set(name, info);
    return info;
  }

  private parseStageFn(
    stage: 'vertex' | 'fragment' | 'compute',
    varName: string,
    specArg: ts.ObjectLiteralExpression,
    bodyFn: ts.ArrowFunction | ts.FunctionExpression,
  ) {
    const stageDecls: string[] = [];
    const params: string[] = [];
    let retType = 'void';
    let retAttr = '';
    let outStruct: StructInfo | undefined;
    let workgroupSize = '64';

    const getProp = (obj: ts.ObjectLiteralExpression, key: string): ts.Expression | undefined => {
      for (const p of obj.properties) {
        if (ts.isPropertyAssignment(p) && p.name.getText(this.sf) === key) return p.initializer;
      }
      return undefined;
    };

    const inExpr = getProp(specArg, 'in');
    const outExpr = getProp(specArg, 'out');
    const wgExpr = getProp(specArg, 'workgroupSize');

    if (wgExpr && ts.isArrayLiteralExpression(wgExpr)) {
      workgroupSize = wgExpr.elements.map((e) => e.getText(this.sf)).join(', ');
    }

    let inputParamName = 'input';
    let destructured = false;
    const p0 = bodyFn.parameters[0];
    if (p0) {
      if (ts.isObjectBindingPattern(p0.name)) {
        destructured = true;
      } else {
        inputParamName = p0.name.getText(this.sf);
      }
    }

    if (stage === 'compute') {
      if (inExpr && ts.isObjectLiteralExpression(inExpr)) {
        const inFields: string[] = [];
        for (const prop of inExpr.properties) {
          if (!ts.isPropertyAssignment(prop)) continue;
          const fname = prop.name.getText(this.sf);
          const raw = prop.initializer.getText(this.sf).trim();
          let attr = '@builtin(global_invocation_id)';
          let ftype = 'vec3u';
          if (raw === 'd.builtin.localInvocationId') {
            attr = '@builtin(local_invocation_id)';
            ftype = 'vec3u';
          } else if (raw === 'd.builtin.workgroupId') {
            attr = '@builtin(workgroup_id)';
            ftype = 'vec3u';
          } else if (raw === 'd.builtin.localInvocationIndex') {
            attr = '@builtin(local_invocation_index)';
            ftype = 'u32';
          } else if (raw === 'd.builtin.numWorkgroups') {
            attr = '@builtin(num_workgroups)';
            ftype = 'vec3u';
          }
          if (destructured) {
            params.push(`${attr} ${fname}: ${ftype}`);
          } else {
            inFields.push(`  ${attr} ${fname}: ${ftype},`);
          }
        }
        if (!destructured && inFields.length > 0) {
          stageDecls.push(`struct ComputeIn {\n${inFields.join('\n')}\n};`);
          params.push(`${inputParamName}: ComputeIn`);
        }
      } else {
        const gidName = p0 && !destructured ? inputParamName : 'gid';
        params.push(`@builtin(global_invocation_id) ${gidName}: vec3u`);
      }
    } else if (inExpr && ts.isObjectLiteralExpression(inExpr)) {
      const inFields: string[] = [];
      let loc = 0;
      for (const prop of inExpr.properties) {
        if (!ts.isPropertyAssignment(prop)) continue;
        const fname = prop.name.getText(this.sf);
        const raw = prop.initializer.getText(this.sf).trim();
        let attr = '';
        let ftype = '';
        if (raw === 'd.builtin.vertexIndex') {
          attr = '@builtin(vertex_index)';
          ftype = 'u32';
        } else if (raw === 'd.builtin.instanceIndex') {
          attr = '@builtin(instance_index)';
          ftype = 'u32';
        } else if (raw === 'd.builtin.position') {
          attr = '@builtin(position)';
          ftype = 'vec4f';
        } else {
          attr = `@location(${loc++})`;
          ftype = mapSchemaExpr(prop.initializer, this.sf);
        }
        if (destructured) {
          params.push(`${attr} ${fname}: ${ftype}`);
        } else {
          inFields.push(`  ${attr} ${fname}: ${ftype},`);
        }
      }
      if (!destructured && inFields.length > 0) {
        const sname = stage === 'vertex' ? 'VertexIn' : 'FragmentIn';
        stageDecls.push(`struct ${sname} {\n${inFields.join('\n')}\n};`);
        params.push(`${inputParamName}: ${sname}`);
      }
    }

    if (stage === 'vertex' && outExpr && ts.isObjectLiteralExpression(outExpr)) {
      const fields: StructFieldInfo[] = [];
      const lines: string[] = [];
      let loc = 0;
      for (const prop of outExpr.properties) {
        if (!ts.isPropertyAssignment(prop)) continue;
        const fname = prop.name.getText(this.sf);
        const raw = prop.initializer.getText(this.sf).trim();
        if (raw === 'd.builtin.position') {
          lines.push(`  @builtin(position) ${fname}: vec4f,`);
          fields.push({ name: fname, wgslType: 'vec4f' });
        } else {
          const ft = mapSchemaExpr(prop.initializer, this.sf);
          lines.push(`  @location(${loc++}) ${fname}: ${ft},`);
          fields.push({ name: fname, wgslType: ft });
        }
      }
      outStruct = { name: 'VertexOut', fields };
      this.structs.set('VertexOut', outStruct);
      stageDecls.push(`struct VertexOut {\n${lines.join('\n')}\n};`);
      retType = 'VertexOut';
    } else if (stage === 'fragment') {
      retAttr = '@location(0) ';
      retType = outExpr ? mapSchemaExpr(outExpr, this.sf) : 'vec4f';
    }

    const bodyLines = ts.isBlock(bodyFn.body)
      ? bodyFn.body.statements.map((s) => this.emitStmt(s, '  ', outStruct)).filter(Boolean).join('\n')
      : `  return ${this.emitExpr(bodyFn.body)};`;

    const stageAttr =
      stage === 'compute' ? `@compute @workgroup_size(${workgroupSize})` : `@${stage}`;
    const retSig = retType === 'void' ? '' : ` -> ${retAttr}${retType}`;
    const code = `${stageAttr}\nfn main(${params.join(', ')})${retSig} {\n${bodyLines}\n}`;

    if (stage === 'vertex') this.vertexEntries.set(varName, { decls: stageDecls, code });
    else if (stage === 'fragment') this.fragmentEntries.set(varName, { decls: stageDecls, code });
    else this.computeEntries.set(varName, { decls: stageDecls, code });
  }

  private emitHelperFn(
    name: string,
    fn: ts.FunctionDeclaration | ts.ArrowFunction | ts.FunctionExpression,
    explicitParamTypes?: string[],
    explicitRetType?: string,
  ) {
    if (this.definedHelpers.has(name)) return;
    this.definedHelpers.add(name);
    const params = fn.parameters.map((p, idx) => {
      const t = explicitParamTypes?.[idx] ?? mapTsTypeNode(p.type, this.sf);
      return `${p.name.getText(this.sf)}: ${t}`;
    });
    const ret = explicitRetType ?? mapTsTypeNode(fn.type, this.sf);
    const body = fn.body!;
    const bodyLines = ts.isBlock(body)
      ? body.statements.map((s) => this.emitStmt(s, '  ')).filter(Boolean).join('\n')
      : `  return ${this.emitExpr(body)};`;
    const retSig = ret === 'void' ? '' : ` -> ${ret}`;
    this.helperFns.push(`fn ${name}(${params.join(', ')})${retSig} {\n${bodyLines}\n}`);
  }

  private processImport(stmt: ts.ImportDeclaration, curBaseDir?: string) {
    if (!ts.isStringLiteral(stmt.moduleSpecifier)) return;
    const spec = stmt.moduleSpecifier.text;

    // Built-in @typegpu/color & @typegpu/sdf imports
    if (spec === '@typegpu/color' || spec === '@typegpu/sdf') {
      const bindings = stmt.importClause?.namedBindings;
      if (bindings && ts.isNamedImports(bindings)) {
        for (const el of bindings.elements) {
          const origName = el.propertyName ? el.propertyName.text : el.name.text;
          if (origName in STDLIB_REGISTRY) {
            this.markStdlibUsed(origName);
          }
        }
      }
      return;
    }

    // Relative cross-file helper imports (skip runtime shader-dsl stubs)
    if ((spec.startsWith('./') || spec.startsWith('../')) && !spec.includes('shader-dsl')) {
      let importedSrc: string | undefined;
      let nextDir = curBaseDir;
      let cacheKey = spec;

      if (this.resolveImport) {
        importedSrc = this.resolveImport(spec);
      }
      if (importedSrc === undefined && curBaseDir) {
        const candidates = [
          resolve(curBaseDir, spec),
          resolve(curBaseDir, `${spec}.ts`),
          resolve(curBaseDir, `${spec}.tgpu.ts`),
        ];
        for (const cand of candidates) {
          if (existsSync(cand)) {
            cacheKey = cand;
            if (this.visitedImports.has(cacheKey)) return;
            importedSrc = readFileSync(cand, 'utf8');
            nextDir = dirname(cand);
            break;
          }
        }
      }

      if (importedSrc === undefined || this.visitedImports.has(cacheKey)) return;
      this.visitedImports.add(cacheKey);

      const prevSf = this.sf;
      const importedSf = ts.createSourceFile(cacheKey, importedSrc, ts.ScriptTarget.ES2022, true, ts.ScriptKind.TS);
      this.sf = importedSf;
      this.processSourceFile(importedSf, nextDir, true);
      this.sf = prevSf;
    }
  }

  private processSourceFile(sf: ts.SourceFile, curBaseDir: string | undefined, helpersOnly: boolean) {
    for (const stmt of sf.statements) {
      if (ts.isImportDeclaration(stmt)) {
        this.processImport(stmt, curBaseDir);
        continue;
      }

      // Top-level `function foo(...) { 'use gpu'; ... }`
      if (ts.isFunctionDeclaration(stmt) && stmt.name && stmt.body && hasUseGpuDirective(stmt.body)) {
        this.emitHelperFn(stmt.name.text, stmt);
        continue;
      }

      if (ts.isVariableStatement(stmt)) {
        for (const decl of stmt.declarationList.declarations) {
          const name = decl.name.getText(this.sf);
          const init = decl.initializer;
          if (!init) continue;

          // Arrow function helper with 'use gpu'
          if (ts.isArrowFunction(init) && hasUseGpuDirective(init.body)) {
            this.emitHelperFn(name, init);
            continue;
          }

          if (ts.isCallExpression(init)) {
            const callee = init.expression.getText(this.sf).trim();

            // d.struct({ ... })
            if ((callee === 'd.struct' || callee === 'struct') && init.arguments[0] && ts.isObjectLiteralExpression(init.arguments[0])) {
              if (!this.structs.has(name)) {
                const st = this.parseStructLiteral(name, init.arguments[0]);
                const body = st.fields.map((f) => `  ${f.name}: ${f.wgslType},`).join('\n');
                this.commonDecls.push(`struct ${st.name} {\n${body}\n};`);
              }
              continue;
            }

            // tgpu.uniform(Schema, stage?)
            if (callee === 'tgpu.uniform' && init.arguments[0]) {
              const t = mapSchemaExpr(init.arguments[0], this.sf);
              const stageHint = init.arguments[1] && ts.isStringLiteral(init.arguments[1])
                ? (init.arguments[1].text as 'vertex' | 'fragment' | 'compute')
                : 'all';
              const b = this.nextBinding++;
              this.stageResources.set(name, `@group(0) @binding(${b}) var<uniform> ${name}: ${t};`);
              this.resourceStage.set(name, stageHint);
              continue;
            }

            // tgpu.accessor(Schema, defaultVal?)
            if (callee === 'tgpu.accessor' && init.arguments[0]) {
              if (this.accessors[name] !== undefined || this.slots[name] !== undefined) {
                continue;
              }
              if (init.arguments[1]) {
                this.accessorDefaults.set(name, this.emitExpr(init.arguments[1]));
                continue;
              }
              const t = mapSchemaExpr(init.arguments[0], this.sf);
              const b = this.nextBinding++;
              this.stageResources.set(name, `@group(0) @binding(${b}) var<uniform> ${name}: ${t};`);
              this.resourceStage.set(name, 'all');
              continue;
            }

            // tgpu.storage(d.arrayOf(T), 'read' | 'read_write')
            if (callee === 'tgpu.storage' && init.arguments[0]) {
              const t = mapSchemaExpr(init.arguments[0], this.sf, (e) => this.evalCompileTimeNumber(e));
              const mode = init.arguments[1] && ts.isStringLiteral(init.arguments[1]) ? init.arguments[1].text : 'read';
              const b = this.nextBinding++;
              this.stageResources.set(name, `@group(0) @binding(${b}) var<storage, ${mode}> ${name}: ${t};`);
              this.resourceStage.set(name, 'compute');
              continue;
            }

            // tgpu.workgroupVar(Schema)
            if (callee === 'tgpu.workgroupVar' && init.arguments[0]) {
              const t = mapSchemaExpr(init.arguments[0], this.sf, (e) => this.evalCompileTimeNumber(e));
              this.stageResources.set(name, `var<workgroup> ${name}: ${t};`);
              this.resourceStage.set(name, 'compute');
              continue;
            }

            // tgpu.texture2d() / tgpu.texture3d() / tgpu.textureCube() / tgpu.sampler()
            if (callee === 'tgpu.texture2d') {
              const b = this.nextBinding++;
              this.stageResources.set(name, `@group(0) @binding(${b}) var ${name}: texture_2d<f32>;`);
              this.resourceStage.set(name, 'fragment');
              continue;
            }
            if (callee === 'tgpu.texture3d') {
              const b = this.nextBinding++;
              this.stageResources.set(name, `@group(0) @binding(${b}) var ${name}: texture_3d<f32>;`);
              this.resourceStage.set(name, 'fragment');
              continue;
            }
            if (callee === 'tgpu.textureCube') {
              const b = this.nextBinding++;
              this.stageResources.set(name, `@group(0) @binding(${b}) var ${name}: texture_cube<f32>;`);
              this.resourceStage.set(name, 'fragment');
              continue;
            }
            if (callee === 'tgpu.sampler') {
              const b = this.nextBinding++;
              this.stageResources.set(name, `@group(0) @binding(${b}) var ${name}: sampler;`);
              this.resourceStage.set(name, 'fragment');
              continue;
            }

            // tgpu.slot(...) — handled via options.slots
            if (callee === 'tgpu.slot') continue;

            // tgpu.fn([argSchemas], retSchema?)((params) => ...)
            if (ts.isCallExpression(init.expression)) {
              const outerCallee = init.expression.expression.getText(this.sf).trim();
              const bodyFn = init.arguments[0];

              if (outerCallee === 'tgpu.fn' && bodyFn && (ts.isArrowFunction(bodyFn) || ts.isFunctionExpression(bodyFn))) {
                const argList = init.expression.arguments[0];
                const retSchema = init.expression.arguments[1];
                const paramTypes =
                  argList && ts.isArrayLiteralExpression(argList)
                    ? argList.elements.map((el) => mapSchemaExpr(el, this.sf))
                    : undefined;
                const retType = retSchema ? mapSchemaExpr(retSchema, this.sf) : 'void';
                this.emitHelperFn(name, bodyFn, paramTypes, retType);
                continue;
              }

              // tgpu.vertexFn(spec)(fn) / tgpu.fragmentFn(spec)(fn) / tgpu.computeFn(spec)(fn)
              if (!helpersOnly) {
                const spec = init.expression.arguments[0];
                if (
                  spec && ts.isObjectLiteralExpression(spec) &&
                  bodyFn && (ts.isArrowFunction(bodyFn) || ts.isFunctionExpression(bodyFn))
                ) {
                  if (outerCallee === 'tgpu.vertexFn') {
                    this.parseStageFn('vertex', name, spec, bodyFn);
                    continue;
                  }
                  if (outerCallee === 'tgpu.fragmentFn') {
                    this.parseStageFn('fragment', name, spec, bodyFn);
                    continue;
                  }
                  if (outerCallee === 'tgpu.computeFn') {
                    this.parseStageFn('compute', name, spec, bodyFn);
                    continue;
                  }
                }
              }
            }
          }

          // Top-level constant (d.vec4f(...), number, etc.)
          const isConst = (stmt.declarationList.flags & ts.NodeFlags.Const) !== 0;
          if (isConst) {
            const cNum = this.evalCompileTimeNumber(init);
            if (cNum !== null) this.constNums.set(name, cNum);
            const typeStr = decl.type ? `: ${mapTsTypeNode(decl.type, this.sf)}` : '';
            this.commonDecls.push(`const ${name}${typeStr} = ${this.emitExpr(init)};`);
          }
        }
      }
    }
  }

  transpile(): TranspiledShaderStages {
    this.processSourceFile(this.sf, this.baseDir, false);

    // Emit built-in stdlib helpers (in dependency order) BEFORE user helpers
    const stdlibFns: string[] = [];
    for (const name of this.usedStdlib) {
      if (!this.definedHelpers.has(name) && STDLIB_REGISTRY[name]) {
        stdlibFns.push(STDLIB_REGISTRY[name]!.wgsl);
      }
    }
    const allHelpers = [...stdlibFns, ...this.helperFns];

    const resourcesFor = (
      stage: 'vertex' | 'fragment' | 'compute',
      entryCode?: string,
      filterComputeByUse = false,
    ) => {
      const out: string[] = [];
      const searchable = entryCode ? `${allHelpers.join('\n')}\n${entryCode}` : '';
      for (const [k, decl] of this.stageResources) {
        const st = this.resourceStage.get(k);
        if (st === 'all' || st === stage) {
          if (filterComputeByUse && stage === 'compute' && entryCode) {
            const re = new RegExp(`\\b${k}\\b`);
            if (!re.test(searchable)) continue;
          }
          out.push(decl);
        }
      }
      return out;
    };

    const buildStage = (
      stage: 'vertex' | 'fragment' | 'compute',
      entry?: { decls: string[]; code: string },
      filterComputeByUse = false,
    ) => {
      if (!entry) return undefined;
      return [
        ...this.commonDecls,
        ...resourcesFor(stage, entry.code, filterComputeByUse),
        ...entry.decls,
        ...allHelpers,
        entry.code,
      ].join('\n\n') + '\n';
    };

    const pickedVertex = this.selectedVertexEntry
      ? this.vertexEntries.get(this.selectedVertexEntry)
      : this.vertexEntries.values().next().value;
    const pickedFragment = this.selectedFragmentEntry
      ? this.fragmentEntries.get(this.selectedFragmentEntry)
      : this.fragmentEntries.values().next().value;
    const pickedCompute = this.selectedComputeEntry
      ? this.computeEntries.get(this.selectedComputeEntry)
      : this.computeEntries.values().next().value;

    const vertexWgsl = buildStage('vertex', pickedVertex);
    const fragmentWgsl = buildStage('fragment', pickedFragment);
    const computeWgsl = buildStage('compute', pickedCompute, this.computeEntries.size > 1);

    const fullWgsl = [
      ...this.commonDecls,
      ...[...this.stageResources.values()],
      ...(pickedVertex?.decls ?? []),
      ...(pickedFragment?.decls ?? []),
      ...(pickedCompute?.decls ?? []),
      ...allHelpers,
      pickedVertex?.code,
      pickedFragment?.code,
      pickedCompute?.code,
    ]
      .filter(Boolean)
      .join('\n\n') + '\n';

    return { vertexWgsl, fragmentWgsl, computeWgsl, fullWgsl };
  }
}

export function transpileTgslToWgsl(
  tsSource: string,
  options?: TgslTranspileOptions,
): TranspiledShaderStages {
  const sf = ts.createSourceFile('shader.tgpu.ts', tsSource, ts.ScriptTarget.ES2022, true, ts.ScriptKind.TS);
  const transpiler = new TgslTranspiler(sf, options);
  return transpiler.transpile();
}
