/**
 * Recursive-descent WGSL parser covering the full TypeGPU shader subset:
 * structs, uniforms, storage buffers, textures, samplers, functions,
 * control flow (if/else/for/break/continue/return/discard), swizzles,
 * matrix/vector constructors, and built-ins.
 */

import type {
  Attribute,
  ConstDecl,
  Expr,
  FnDecl,
  FnParam,
  GlobalVarDecl,
  ScalarType,
  Stmt,
  StructDecl,
  StructField,
  TopLevelDecl,
  WgslModule,
  WgslType,
} from './wgsl-ast.ts';

type TokenKind = 'ident' | 'number' | 'punct' | 'eof';

interface Token {
  kind: TokenKind;
  text: string;
  line: number;
  col: number;
}

const MULTI_CHAR_PUNCTS = [
  '->', '==', '!=', '<=', '>=', '&&', '||', '<<', '>>',
  '+=', '-=', '*=', '/=', '|=', '&=', '++', '--',
];

function tokenize(src: string): Token[] {
  const tokens: Token[] = [];
  let i = 0;
  let line = 1;
  let col = 1;

  const advance = (n = 1) => {
    for (let k = 0; k < n; k++) {
      if (src[i] === '\n') {
        line++;
        col = 1;
      } else {
        col++;
      }
      i++;
    }
  };

  while (i < src.length) {
    const ch = src[i]!;
    if (ch === ' ' || ch === '\t' || ch === '\r' || ch === '\n') {
      advance();
      continue;
    }
    // Line comment
    if (ch === '/' && src[i + 1] === '/') {
      while (i < src.length && src[i] !== '\n') advance();
      continue;
    }
    // Block comment
    if (ch === '/' && src[i + 1] === '*') {
      advance(2);
      while (i < src.length && !(src[i] === '*' && src[i + 1] === '/')) advance();
      if (i < src.length) advance(2);
      continue;
    }
    // Identifier / keyword
    if (/[A-Za-z_]/.test(ch)) {
      const startLine = line;
      const startCol = col;
      let text = '';
      while (i < src.length && /[A-Za-z0-9_]/.test(src[i]!)) {
        text += src[i]!;
        advance();
      }
      tokens.push({ kind: 'ident', text, line: startLine, col: startCol });
      continue;
    }
    // Number (hex, float, scientific, f/u/i suffix)
    if (/[0-9]/.test(ch) || (ch === '.' && i + 1 < src.length && /[0-9]/.test(src[i + 1]!))) {
      const startLine = line;
      const startCol = col;
      let text = '';
      if (ch === '0' && (src[i + 1] === 'x' || src[i + 1] === 'X')) {
        text += src[i]! + src[i + 1]!;
        advance(2);
        while (i < src.length && /[0-9a-fA-F]/.test(src[i]!)) {
          text += src[i]!;
          advance();
        }
      } else {
        while (i < src.length && /[0-9]/.test(src[i]!)) {
          text += src[i]!;
          advance();
        }
        if (src[i] === '.' && /[0-9]/.test(src[i + 1] ?? '')) {
          text += '.';
          advance();
          while (i < src.length && /[0-9]/.test(src[i]!)) {
            text += src[i]!;
            advance();
          }
        } else if (src[i] === '.') {
          text += '.';
          advance();
        }
        if (src[i] === 'e' || src[i] === 'E') {
          text += src[i]!;
          advance();
          if (src[i] === '+' || src[i] === '-') {
            text += src[i]!;
            advance();
          }
          while (i < src.length && /[0-9]/.test(src[i]!)) {
            text += src[i]!;
            advance();
          }
        }
      }
      if (src[i] === 'f' || src[i] === 'u' || src[i] === 'i') {
        text += src[i]!;
        advance();
      }
      tokens.push({ kind: 'number', text, line: startLine, col: startCol });
      continue;
    }
    // Multi-char punct
    const startLine = line;
    const startCol = col;
    const two = src.slice(i, i + 2);
    if (MULTI_CHAR_PUNCTS.includes(two)) {
      tokens.push({ kind: 'punct', text: two, line: startLine, col: startCol });
      advance(2);
      continue;
    }
    tokens.push({ kind: 'punct', text: ch, line: startLine, col: startCol });
    advance();
  }

  tokens.push({ kind: 'eof', text: '', line, col });
  return tokens;
}

const SCALAR_MAP: Record<string, ScalarType> = {
  f32: 'f32',
  i32: 'i32',
  u32: 'u32',
  bool: 'bool',
};

const VEC_ALIAS: Record<string, { size: 2 | 3 | 4; scalar: ScalarType }> = {
  vec2f: { size: 2, scalar: 'f32' },
  vec3f: { size: 3, scalar: 'f32' },
  vec4f: { size: 4, scalar: 'f32' },
  vec2i: { size: 2, scalar: 'i32' },
  vec3i: { size: 3, scalar: 'i32' },
  vec4i: { size: 4, scalar: 'i32' },
  vec2u: { size: 2, scalar: 'u32' },
  vec3u: { size: 3, scalar: 'u32' },
  vec4u: { size: 4, scalar: 'u32' },
};

const MAT_ALIAS: Record<string, { cols: 2 | 3 | 4; rows: 2 | 3 | 4 }> = {
  mat2x2f: { cols: 2, rows: 2 },
  mat3x3f: { cols: 3, rows: 3 },
  mat4x4f: { cols: 4, rows: 4 },
};

class Parser {
  private pos = 0;

  constructor(private readonly tokens: Token[]) {}

  private peek(offset = 0): Token {
    return this.tokens[Math.min(this.pos + offset, this.tokens.length - 1)]!;
  }

  private next(): Token {
    const t = this.peek();
    if (this.pos < this.tokens.length - 1) this.pos++;
    return t;
  }

  private match(text: string): boolean {
    if (this.peek().text === text) {
      this.next();
      return true;
    }
    return false;
  }

  private expect(text: string): Token {
    const t = this.peek();
    if (text === '>' && t.text === '>>') {
      // Split '>>' into two '>' tokens for nested WGSL template types like array<atomic<u32>>
      this.tokens[this.pos] = { kind: 'punct', text: '>', line: t.line, col: t.col + 1 };
      return { kind: 'punct', text: '>', line: t.line, col: t.col };
    }
    if (t.text !== text) {
      throw new Error(`WGSL parse error at ${t.line}:${t.col}: expected '${text}', got '${t.text}'`);
    }
    return this.next();
  }

  private expectIdent(): string {
    const t = this.peek();
    if (t.kind !== 'ident') {
      throw new Error(`WGSL parse error at ${t.line}:${t.col}: expected identifier, got '${t.text}'`);
    }
    this.next();
    return t.text;
  }

  private readonly typeAliases = new Map<string, WgslType>();

  parseModule(): WgslModule {
    const decls: TopLevelDecl[] = [];
    while (this.peek().kind !== 'eof') {
      if (this.match(';')) continue;
      if (this.peek().text === 'diagnostic' || this.peek().text === 'enable') {
        while (this.peek().kind !== 'eof' && this.peek().text !== ';') this.next();
        this.match(';');
        continue;
      }
      const attrs = this.parseAttributes();
      const kw = this.peek().text;
      if (kw === 'alias') {
        this.next();
        const aliasName = this.expectIdent();
        this.expect('=');
        const aliasedType = this.parseType();
        this.match(';');
        this.typeAliases.set(aliasName, aliasedType);
      } else if (kw === 'struct') {
        decls.push(this.parseStruct());
      } else if (kw === 'const' || kw === 'override') {
        decls.push(this.parseConst());
      } else if (kw === 'var') {
        decls.push(this.parseGlobalVar(attrs));
      } else if (kw === 'fn') {
        decls.push(this.parseFn(attrs));
      } else {
        const t = this.peek();
        throw new Error(`WGSL parse error at ${t.line}:${t.col}: unexpected top-level token '${t.text}'`);
      }
    }
    return { decls };
  }

  private parseAttributes(): Attribute[] {
    const attrs: Attribute[] = [];
    while (this.match('@')) {
      const name = this.expectIdent();
      const args: string[] = [];
      if (this.match('(')) {
        while (!this.match(')')) {
          args.push(this.next().text);
          this.match(',');
        }
      }
      attrs.push({ name, args });
    }
    return attrs;
  }

  private parseType(): WgslType {
    const name = this.expectIdent();
    if (name in SCALAR_MAP) {
      return { kind: 'scalar', scalar: SCALAR_MAP[name]! };
    }
    if (name in VEC_ALIAS) {
      const v = VEC_ALIAS[name]!;
      return { kind: 'vec', size: v.size, scalar: v.scalar };
    }
    if (name in MAT_ALIAS) {
      const m = MAT_ALIAS[name]!;
      return { kind: 'mat', cols: m.cols, rows: m.rows, scalar: 'f32' };
    }
    if (name === 'vec2' || name === 'vec3' || name === 'vec4') {
      const size = Number(name[3]) as 2 | 3 | 4;
      this.expect('<');
      const inner = this.expectIdent();
      this.expect('>');
      const scalar = SCALAR_MAP[inner];
      if (!scalar) throw new Error(`Unsupported vec scalar type '${inner}'`);
      return { kind: 'vec', size, scalar };
    }
    if (name === 'mat2x2' || name === 'mat3x3' || name === 'mat4x4') {
      const n = Number(name[3]) as 2 | 3 | 4;
      this.expect('<');
      this.expect('f32');
      this.expect('>');
      return { kind: 'mat', cols: n, rows: n, scalar: 'f32' };
    }
    if (name === 'atomic') {
      this.expect('<');
      const inner = this.expectIdent();
      this.expect('>');
      if (inner !== 'u32' && inner !== 'i32') {
        throw new Error(`Unsupported atomic scalar type '${inner}'`);
      }
      return { kind: 'atomic', scalar: inner };
    }
    if (name === 'array') {
      this.expect('<');
      const elem = this.parseType();
      let length: number | null = null;
      if (this.match(',')) {
        const lenTok = this.next();
        length = parseInt(lenTok.text, 10);
      }
      this.expect('>');
      return { kind: 'array', elem, length };
    }
    if (name === 'texture_2d' || name === 'texture_3d' || name === 'texture_cube') {
      this.expect('<');
      const inner = this.expectIdent();
      this.expect('>');
      const scalar = SCALAR_MAP[inner] ?? 'f32';
      return { kind: name, scalar };
    }
    if (name === 'sampler') {
      return { kind: 'sampler' };
    }
    const aliased = this.typeAliases.get(name);
    if (aliased) return aliased;
    return { kind: 'struct', name };
  }

  private parseStruct(): StructDecl {
    this.expect('struct');
    const name = this.expectIdent();
    this.expect('{');
    const fields: StructField[] = [];
    while (!this.match('}')) {
      const attrs = this.parseAttributes();
      const fname = this.expectIdent();
      this.expect(':');
      const ftype = this.parseType();
      this.match(',');
      fields.push({ name: fname, type: ftype, attrs });
    }
    this.match(';');
    return { kind: 'struct', name, fields };
  }

  private parseConst(): ConstDecl {
    if (!this.match('const')) this.expect('override');
    const name = this.expectIdent();
    let type: WgslType | null = null;
    if (this.match(':')) {
      type = this.parseType();
    }
    this.expect('=');
    const init = this.parseExpr();
    this.expect(';');
    return { kind: 'const', name, type, init };
  }

  private parseGlobalVar(attrs: Attribute[]): GlobalVarDecl {
    this.expect('var');
    let addressSpace: GlobalVarDecl['addressSpace'] = 'handle';
    let accessMode: GlobalVarDecl['accessMode'];
    if (this.match('<')) {
      const sp = this.expectIdent();
      if (sp === 'uniform' || sp === 'storage' || sp === 'private' || sp === 'workgroup') {
        addressSpace = sp;
      }
      if (this.match(',')) {
        const mode = this.expectIdent();
        if (mode === 'read' || mode === 'read_write') accessMode = mode;
      }
      this.expect('>');
    }
    const name = this.expectIdent();
    this.expect(':');
    const type = this.parseType();
    let init: Expr | undefined;
    if (this.match('=')) {
      init = this.parseExpr();
    }
    this.expect(';');

    let group: number | undefined;
    let binding: number | undefined;
    for (const a of attrs) {
      if (a.name === 'group' && a.args[0]) group = parseInt(a.args[0], 10);
      if (a.name === 'binding' && a.args[0]) binding = parseInt(a.args[0], 10);
    }

    return { kind: 'var', name, addressSpace, accessMode, type, group, binding, init };
  }

  private parseFn(attrs: Attribute[]): FnDecl {
    this.expect('fn');
    const name = this.expectIdent();
    this.expect('(');
    const params: FnParam[] = [];
    while (!this.match(')')) {
      const pattrs = this.parseAttributes();
      const pname = this.expectIdent();
      this.expect(':');
      const ptype = this.parseType();
      params.push({ name: pname, type: ptype, attrs: pattrs });
      this.match(',');
    }
    let returnType: WgslType = { kind: 'void' };
    let returnAttrs: Attribute[] = [];
    if (this.match('->')) {
      returnAttrs = this.parseAttributes();
      returnType = this.parseType();
    }
    const body = this.parseBlock();
    return { kind: 'fn', name, attrs, params, returnType, returnAttrs, body };
  }

  private parseBlock(): Stmt[] {
    this.expect('{');
    const stmts: Stmt[] = [];
    while (!this.match('}')) {
      if (this.match(';')) continue;
      stmts.push(this.parseStmt());
    }
    return stmts;
  }

  private parseStmt(): Stmt {
    const kw = this.peek().text;
    if (kw === '{') {
      return { kind: 'block', stmts: this.parseBlock() };
    }
    if (kw === 'let' || kw === 'const' || kw === 'var') {
      const s = this.parseVarStmt();
      this.expect(';');
      return s;
    }
    if (kw === 'if') {
      return this.parseIfStmt();
    }
    if (kw === 'for') {
      return this.parseForStmt();
    }
    if (kw === 'while') {
      return this.parseWhileStmt();
    }
    if (kw === 'switch') {
      return this.parseSwitchStmt();
    }
    if (kw === 'break') {
      this.next();
      this.expect(';');
      return { kind: 'break' };
    }
    if (kw === 'continue') {
      this.next();
      this.expect(';');
      return { kind: 'continue' };
    }
    if (kw === 'discard') {
      this.next();
      this.expect(';');
      return { kind: 'discard' };
    }
    if (kw === 'return') {
      this.next();
      let value: Expr | null = null;
      if (this.peek().text !== ';') {
        value = this.parseExpr();
      }
      this.expect(';');
      return { kind: 'return', value };
    }
    const s = this.parseSimpleStmt();
    this.expect(';');
    return s;
  }

  private parseVarStmt(): Stmt {
    const kw = this.next().text;
    const mutable = kw === 'var';
    const name = this.expectIdent();
    let type: WgslType | null = null;
    if (this.match(':')) {
      type = this.parseType();
    }
    let init: Expr | null = null;
    if (this.match('=')) {
      init = this.parseExpr();
    }
    return { kind: 'var', name, mutable, type, init };
  }

  private parseSimpleStmt(): Stmt {
    const kw = this.peek().text;
    if (kw === 'let' || kw === 'const' || kw === 'var') {
      return this.parseVarStmt();
    }
    const lhs = this.parseExpr();
    const op = this.peek().text;
    if (op === '++' || op === '--') {
      this.next();
      return { kind: 'inc', target: lhs, delta: op === '++' ? 1 : -1 };
    }
    if (op === '=' || op === '+=' || op === '-=' || op === '*=' || op === '/=' || op === '|=' || op === '&=') {
      this.next();
      const rhs = this.parseExpr();
      return { kind: 'assign', op, lhs, rhs };
    }
    return { kind: 'expr', expr: lhs };
  }

  private parseIfStmt(): Stmt {
    this.expect('if');
    const hasParen = this.match('(');
    const cond = this.parseExpr();
    if (hasParen) this.expect(')');
    const thenBody = this.parseBlock();
    let elseBody: Stmt[] | null = null;
    if (this.match('else')) {
      if (this.peek().text === 'if') {
        elseBody = [this.parseIfStmt()];
      } else {
        elseBody = this.parseBlock();
      }
    }
    return { kind: 'if', cond, thenBody, elseBody };
  }

  private parseForStmt(): Stmt {
    this.expect('for');
    this.expect('(');
    let init: Stmt | null = null;
    if (this.peek().text !== ';') {
      init = this.parseSimpleStmt();
    }
    this.expect(';');
    let cond: Expr | null = null;
    if (this.peek().text !== ';') {
      cond = this.parseExpr();
    }
    this.expect(';');
    let step: Stmt | null = null;
    if (this.peek().text !== ')') {
      step = this.parseSimpleStmt();
    }
    this.expect(')');
    const body = this.parseBlock();
    return { kind: 'for', init, cond, step, body };
  }

  private parseWhileStmt(): Stmt {
    this.expect('while');
    const hasParen = this.match('(');
    const cond = this.parseExpr();
    if (hasParen) this.expect(')');
    const body = this.parseBlock();
    return { kind: 'while', cond, body };
  }

  private parseSwitchStmt(): Stmt {
    this.expect('switch');
    const hasParen = this.match('(');
    const expr = this.parseExpr();
    if (hasParen) this.expect(')');
    this.expect('{');
    const cases: { selectors: Expr[] | null; body: Stmt[] }[] = [];
    while (!this.match('}')) {
      if (this.match(';')) continue;
      let selectors: Expr[] | null = null;
      if (this.match('case')) {
        selectors = [];
        let hasDefault = false;
        do {
          if (this.match('default')) {
            hasDefault = true;
          } else {
            selectors.push(this.parseExpr());
          }
        } while (this.match(','));
        if (hasDefault && selectors.length === 0) selectors = null;
        this.match(':');
      } else if (this.match('default')) {
        this.match(':');
        selectors = null;
      } else {
        const t = this.peek();
        throw new Error(`WGSL parse error at ${t.line}:${t.col}: expected 'case' or 'default' in switch, got '${t.text}'`);
      }

      let body: Stmt[];
      if (this.peek().text === '{') {
        body = this.parseBlock();
      } else {
        body = [];
        while (
          this.peek().kind !== 'eof' &&
          this.peek().text !== '}' &&
          this.peek().text !== 'case' &&
          this.peek().text !== 'default'
        ) {
          if (this.match(';')) continue;
          body.push(this.parseStmt());
        }
      }
      cases.push({ selectors, body });
    }
    return { kind: 'switch', expr, cases };
  }

  private parseExpr(): Expr {
    return this.parseLogicalOr();
  }

  private parseLogicalOr(): Expr {
    let left = this.parseLogicalAnd();
    while (this.match('||')) {
      left = { kind: 'binary', op: '||', left, right: this.parseLogicalAnd() };
    }
    return left;
  }

  private parseLogicalAnd(): Expr {
    let left = this.parseBitOr();
    while (this.match('&&')) {
      left = { kind: 'binary', op: '&&', left, right: this.parseBitOr() };
    }
    return left;
  }

  private parseBitOr(): Expr {
    let left = this.parseBitXor();
    while (this.match('|')) {
      left = { kind: 'binary', op: '|', left, right: this.parseBitXor() };
    }
    return left;
  }

  private parseBitXor(): Expr {
    let left = this.parseBitAnd();
    while (this.match('^')) {
      left = { kind: 'binary', op: '^', left, right: this.parseBitAnd() };
    }
    return left;
  }

  private parseBitAnd(): Expr {
    let left = this.parseEquality();
    while (this.match('&')) {
      left = { kind: 'binary', op: '&', left, right: this.parseEquality() };
    }
    return left;
  }

  private parseEquality(): Expr {
    let left = this.parseRelational();
    while (this.peek().text === '==' || this.peek().text === '!=') {
      const op = this.next().text;
      left = { kind: 'binary', op, left, right: this.parseRelational() };
    }
    return left;
  }

  private parseRelational(): Expr {
    let left = this.parseShift();
    while (
      this.peek().text === '<' ||
      this.peek().text === '<=' ||
      this.peek().text === '>' ||
      this.peek().text === '>='
    ) {
      const op = this.next().text;
      left = { kind: 'binary', op, left, right: this.parseShift() };
    }
    return left;
  }

  private parseShift(): Expr {
    let left = this.parseAdditive();
    while (this.peek().text === '<<' || this.peek().text === '>>') {
      const op = this.next().text;
      left = { kind: 'binary', op, left, right: this.parseAdditive() };
    }
    return left;
  }

  private parseAdditive(): Expr {
    let left = this.parseMultiplicative();
    while (this.peek().text === '+' || this.peek().text === '-') {
      const op = this.next().text;
      left = { kind: 'binary', op, left, right: this.parseMultiplicative() };
    }
    return left;
  }

  private parseMultiplicative(): Expr {
    let left = this.parseUnary();
    while (this.peek().text === '*' || this.peek().text === '/' || this.peek().text === '%') {
      const op = this.next().text;
      left = { kind: 'binary', op, left, right: this.parseUnary() };
    }
    return left;
  }

  private parseUnary(): Expr {
    const t = this.peek().text;
    if (t === '-' || t === '!' || t === '~' || t === '&') {
      this.next();
      return { kind: 'unary', op: t, operand: this.parseUnary() };
    }
    return this.parsePostfix();
  }

  private parsePostfix(): Expr {
    let expr = this.parsePrimary();
    for (;;) {
      if (this.match('.')) {
        const property = this.expectIdent();
        expr = { kind: 'member', object: expr, property };
      } else if (this.match('[')) {
        const index = this.parseExpr();
        this.expect(']');
        expr = { kind: 'index', object: expr, index };
      } else {
        break;
      }
    }
    return expr;
  }

  private parsePrimary(): Expr {
    const t = this.peek();
    if (t.kind === 'number') {
      this.next();
      let raw = t.text;
      let suffix: 'f' | 'u' | 'i' | undefined;
      if (raw.endsWith('f') || raw.endsWith('u') || raw.endsWith('i')) {
        suffix = raw[raw.length - 1] as 'f' | 'u' | 'i';
        raw = raw.slice(0, -1);
      }
      const value = raw.startsWith('0x') || raw.startsWith('0X') ? parseInt(raw, 16) : Number(raw);
      return { kind: 'number', value, suffix };
    }
    if (t.text === 'true' || t.text === 'false') {
      this.next();
      return { kind: 'bool', value: t.text === 'true' };
    }
    if (this.match('(')) {
      const e = this.parseExpr();
      this.expect(')');
      return e;
    }
    if (t.kind === 'ident') {
      const name = this.next().text;
      // Parameterized constructor like vec3<f32>(...), array<vec2f, 3>(...), or bitcast<u32>(...)
      let typeArgs: WgslType[] | undefined;
      if (
        (name === 'vec2' || name === 'vec3' || name === 'vec4' ||
         name === 'mat2x2' || name === 'mat3x3' || name === 'mat4x4' ||
         name === 'array' || name === 'bitcast') &&
        this.peek().text === '<'
      ) {
        const saved = this.pos;
        try {
          this.expect('<');
          typeArgs = [];
          const first = this.parseType();
          typeArgs.push(first);
          if (name === 'array' && this.match(',')) {
            const lenTok = this.next();
            const len = parseInt(lenTok.text, 10);
            typeArgs = [{ kind: 'array', elem: first, length: len }];
          }
          this.expect('>');
        } catch {
          this.pos = saved;
          typeArgs = undefined;
        }
      }
      if (this.match('(')) {
        const args: Expr[] = [];
        while (!this.match(')')) {
          args.push(this.parseExpr());
          this.match(',');
        }
        // Resolve type aliases used as constructor calls (e.g. alias Float4 = vec4<f32>; Float4(...))
        let callee = name;
        const aliased = !typeArgs ? this.typeAliases.get(name) : undefined;
        if (aliased) {
          if (aliased.kind === 'vec') {
            const sfx = aliased.scalar === 'u32' ? 'u' : aliased.scalar === 'i32' ? 'i' : 'f';
            callee = `vec${aliased.size}${sfx}`;
          } else if (aliased.kind === 'mat') {
            callee = `mat${aliased.cols}x${aliased.rows}f`;
          } else if (aliased.kind === 'scalar') {
            callee = aliased.scalar;
          } else if (aliased.kind === 'struct') {
            callee = aliased.name;
          } else if (aliased.kind === 'array') {
            callee = 'array';
            typeArgs = [aliased];
          }
        }
        return { kind: 'call', callee, typeArgs, args };
      }
      return { kind: 'ident', name };
    }
    throw new Error(`WGSL parse error at ${t.line}:${t.col}: unexpected token '${t.text}'`);
  }
}

export function parseWgsl(source: string): WgslModule {
  const tokens = tokenize(source);
  const parser = new Parser(tokens);
  return parser.parseModule();
}
