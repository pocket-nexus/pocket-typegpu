/**
 * Typed WGSL AST for pocket-typegpu cross-compilation.
 */

export type ScalarType = 'f32' | 'i32' | 'u32' | 'bool';

export type WgslType =
  | { kind: 'void' }
  | { kind: 'scalar'; scalar: ScalarType }
  | { kind: 'atomic'; scalar: 'u32' | 'i32' }
  | { kind: 'vec'; size: 2 | 3 | 4; scalar: ScalarType }
  | { kind: 'mat'; cols: 2 | 3 | 4; rows: 2 | 3 | 4; scalar: 'f32' }
  | { kind: 'array'; elem: WgslType; length: number | null }
  | { kind: 'struct'; name: string }
  | { kind: 'texture_2d'; scalar: ScalarType }
  | { kind: 'texture_3d'; scalar: ScalarType }
  | { kind: 'texture_cube'; scalar: ScalarType }
  | { kind: 'sampler' };

export interface Attribute {
  name: string;
  args: string[];
}

export interface StructField {
  name: string;
  type: WgslType;
  attrs: Attribute[];
}

export interface StructDecl {
  kind: 'struct';
  name: string;
  fields: StructField[];
}

export interface ConstDecl {
  kind: 'const';
  name: string;
  type: WgslType | null;
  init: Expr;
}

export interface GlobalVarDecl {
  kind: 'var';
  name: string;
  addressSpace: 'uniform' | 'storage' | 'private' | 'workgroup' | 'handle';
  accessMode?: 'read' | 'read_write';
  type: WgslType;
  group?: number;
  binding?: number;
  init?: Expr;
}

export interface FnParam {
  name: string;
  type: WgslType;
  attrs: Attribute[];
}

export interface FnDecl {
  kind: 'fn';
  name: string;
  attrs: Attribute[];
  params: FnParam[];
  returnType: WgslType;
  returnAttrs: Attribute[];
  body: Stmt[];
}

export type TopLevelDecl = StructDecl | ConstDecl | GlobalVarDecl | FnDecl;

export interface WgslModule {
  decls: TopLevelDecl[];
}

export type Stmt =
  | { kind: 'var'; name: string; mutable: boolean; type: WgslType | null; init: Expr | null }
  | { kind: 'assign'; op: '=' | '+=' | '-=' | '*=' | '/=' | '|=' | '&='; lhs: Expr; rhs: Expr }
  | { kind: 'inc'; target: Expr; delta: 1 | -1 }
  | { kind: 'if'; cond: Expr; thenBody: Stmt[]; elseBody: Stmt[] | null }
  | { kind: 'for'; init: Stmt | null; cond: Expr | null; step: Stmt | null; body: Stmt[] }
  | { kind: 'while'; cond: Expr; body: Stmt[] }
  | { kind: 'switch'; expr: Expr; cases: { selectors: Expr[] | null; body: Stmt[] }[] }
  | { kind: 'break' }
  | { kind: 'continue' }
  | { kind: 'discard' }
  | { kind: 'return'; value: Expr | null }
  | { kind: 'expr'; expr: Expr }
  | { kind: 'block'; stmts: Stmt[] };

export type Expr =
  | { kind: 'number'; value: number; suffix?: 'f' | 'u' | 'i' }
  | { kind: 'bool'; value: boolean }
  | { kind: 'ident'; name: string }
  | { kind: 'unary'; op: '-' | '!' | '~' | '&'; operand: Expr }
  | { kind: 'binary'; op: string; left: Expr; right: Expr }
  | { kind: 'call'; callee: string; typeArgs?: WgslType[]; args: Expr[] }
  | { kind: 'member'; object: Expr; property: string }
  | { kind: 'index'; object: Expr; index: Expr };

export function typeToString(t: WgslType): string {
  switch (t.kind) {
    case 'void': return 'void';
    case 'scalar': return t.scalar;
    case 'atomic': return `atomic<${t.scalar}>`;
    case 'vec': return `vec${t.size}<${t.scalar}>`;
    case 'mat': return `mat${t.cols}x${t.rows}<${t.scalar}>`;
    case 'array': return t.length !== null ? `array<${typeToString(t.elem)}, ${t.length}>` : `array<${typeToString(t.elem)}>`;
    case 'struct': return t.name;
    case 'texture_2d': return `texture_2d<${t.scalar}>`;
    case 'texture_3d': return `texture_3d<${t.scalar}>`;
    case 'texture_cube': return `texture_cube<${t.scalar}>`;
    case 'sampler': return 'sampler';
  }
}

export function isVec(t: WgslType): t is Extract<WgslType, { kind: 'vec' }> {
  return t.kind === 'vec';
}

export function isScalar(t: WgslType): t is Extract<WgslType, { kind: 'scalar' }> {
  return t.kind === 'scalar';
}

export function isMat(t: WgslType): t is Extract<WgslType, { kind: 'mat' }> {
  return t.kind === 'mat';
}
