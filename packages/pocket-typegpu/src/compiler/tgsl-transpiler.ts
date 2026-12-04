/**
 * TypeGPU 'use gpu' TypeScript (TGSL) -> Standard WGSL Frontend Transpiler.
 *
 * Parses real TypeScript shader modules containing `'use gpu'` functions, `d.*` schemas,
 * `std.*` builtins, `tgpu.vertexFn` / `tgpu.fragmentFn` / `tgpu.computeFn`, `u.$` uniform
 * accessors, struct object constructors, and `tgpu.slot` specializations, and emits clean
 * standard WGSL ready for pocket-typegpu's NV40 (PS3 RSX) and Cell 6xSPU backends.
 */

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
}

interface StructFieldInfo {
  name: string;
  wgslType: string;
}

interface StructInfo {
  name: string;
  fields: StructFieldInfo[];
}

function mapTsTypeNode(node: ts.TypeNode | undefined): string {
  if (!node) return 'f32';
  const txt = node.getText().trim();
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
    'd.vec2f': 'vec2f',
    'd.vec3f': 'vec3f',
    'd.vec4f': 'vec4f',
    'd.m2x2f': 'mat2x2f',
    'd.m3x3f': 'mat3x3f',
    'd.m4x4f': 'mat4x4f',
    f32: 'f32',
    u32: 'u32',
    i32: 'i32',
    vec2f: 'vec2f',
    vec3f: 'vec3f',
    vec4f: 'vec4f',
    vec2u: 'vec2u',
    vec3u: 'vec3u',
    vec4u: 'vec4u',
    mat2x2f: 'mat2x2f',
    mat3x3f: 'mat3x3f',
    mat4x4f: 'mat4x4f',
  };
  return map[txt] ?? txt;
}

function mapSchemaExpr(expr: ts.Expression): string {
  const txt = expr.getText().trim();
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
    'd.mat2x2f': 'mat2x2f',
    'd.mat3x3f': 'mat3x3f',
    'd.mat4x4f': 'mat4x4f',
  };
  if (txt in direct) return direct[txt]!;
  if (ts.isCallExpression(expr)) {
    const callee = expr.expression.getText().trim();
    if (callee === 'd.arrayOf' && expr.arguments[0]) {
      const elem = mapSchemaExpr(expr.arguments[0]);
      if (expr.arguments[1]) {
        return `array<${elem}, ${expr.arguments[1].getText().trim()}>`;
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
  private readonly structs = new Map<string, StructInfo>();
  private readonly slots: Record<string, string>;
  private readonly commonDecls: string[] = [];
  private readonly helperFns: string[] = [];
  private vertexEntry?: { decls: string[]; code: string };
  private fragmentEntry?: { decls: string[]; code: string };
  private computeEntry?: { decls: string[]; code: string };
  private nextBinding = 0;

  // Stage-specific resource declarations (uniforms/storages/textures)
  private readonly stageResources = new Map<string, string>(); // varName -> wgsl decl
  private readonly resourceStage = new Map<string, 'all' | 'vertex' | 'fragment' | 'compute'>();

  constructor(private readonly sf: ts.SourceFile, options?: TgslTranspileOptions) {
    this.slots = options?.slots ?? {};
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
      return this.slots[name] ?? name;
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
      // TypeGPU resource / slot dereference: `foo.$` -> `foo` (or substituted slot name)
      if (prop === '$') {
        const base = this.emitExpr(node.expression);
        return this.slots[base] ?? base;
      }
      return `${this.emitExpr(node.expression)}.${prop}`;
    }
    if (ts.isElementAccessExpression(node)) {
      return `${this.emitExpr(node.expression)}[${this.emitExpr(node.argumentExpression)}]`;
    }
    if (ts.isArrayLiteralExpression(node)) {
      const elems = node.elements.map((e) => this.emitExpr(e));
      // Infer element type from first element constructor (e.g., d.vec2f(...))
      let elemType = 'f32';
      const first = node.elements[0];
      if (first && ts.isCallExpression(first)) {
        const c = first.expression.getText().trim();
        if (c === 'd.vec2f') elemType = 'vec2f';
        else if (c === 'd.vec3f') elemType = 'vec3f';
        else if (c === 'd.vec4f') elemType = 'vec4f';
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
      // cond ? a : b -> select(b, a, cond)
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
    const rawCallee = node.expression.getText(this.sf).trim();
    const args = node.arguments;

    // Strip `d.` or `std.` namespace prefixes
    let callee = rawCallee;
    if (callee.startsWith('d.')) callee = callee.slice(2);
    else if (callee.startsWith('std.')) callee = callee.slice(4);
    else if (callee.endsWith('.$')) {
      const base = callee.slice(0, -2);
      callee = this.slots[base] ?? base;
    } else if (this.slots[callee]) {
      callee = this.slots[callee]!;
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

  private emitStmt(stmt: ts.Statement, indent: string, outStruct?: StructInfo): string {
    if (ts.isExpressionStatement(stmt)) {
      if (ts.isStringLiteral(stmt.expression) && stmt.expression.text === 'use gpu') {
        return '';
      }
      return `${indent}${this.emitExpr(stmt.expression)};`;
    }
    if (ts.isVariableStatement(stmt)) {
      const isConst = (stmt.declarationList.flags & ts.NodeFlags.Const) !== 0;
      const kw = isConst ? 'let' : 'var';
      const lines: string[] = [];
      for (const decl of stmt.declarationList.declarations) {
        const name = decl.name.getText(this.sf);
        const typeStr = decl.type ? `: ${mapTsTypeNode(decl.type)}` : '';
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
          const tp = d0.type ? `: ${mapTsTypeNode(d0.type)}` : ': f32';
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
        const ftype = mapSchemaExpr(p.initializer);
        fields.push({ name: fname, wgslType: ftype });
      }
    }
    const info: StructInfo = { name, fields };
    this.structs.set(name, info);
    return info;
  }

  private parseStageFn(
    stage: 'vertex' | 'fragment' | 'compute',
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

    // Parse stage inputs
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
      const gidName = p0 && !destructured ? inputParamName : 'gid';
      params.push(`@builtin(global_invocation_id) ${gidName}: vec3u`);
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
          ftype = mapSchemaExpr(prop.initializer);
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

    // Parse stage outputs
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
          const ft = mapSchemaExpr(prop.initializer);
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
      retType = outExpr ? mapSchemaExpr(outExpr) : 'vec4f';
    }

    const bodyLines = ts.isBlock(bodyFn.body)
      ? bodyFn.body.statements.map((s) => this.emitStmt(s, '  ', outStruct)).filter(Boolean).join('\n')
      : `  return ${this.emitExpr(bodyFn.body)};`;

    const stageAttr =
      stage === 'compute' ? `@compute @workgroup_size(${workgroupSize})` : `@${stage}`;
    const retSig = retType === 'void' ? '' : ` -> ${retAttr}${retType}`;
    const code = `${stageAttr}\nfn main(${params.join(', ')})${retSig} {\n${bodyLines}\n}`;

    if (stage === 'vertex') this.vertexEntry = { decls: stageDecls, code };
    else if (stage === 'fragment') this.fragmentEntry = { decls: stageDecls, code };
    else this.computeEntry = { decls: stageDecls, code };
  }

  private emitHelperFn(name: string, fn: ts.FunctionDeclaration | ts.ArrowFunction | ts.FunctionExpression) {
    const params = fn.parameters.map((p) => `${p.name.getText(this.sf)}: ${mapTsTypeNode(p.type)}`);
    const ret = mapTsTypeNode(fn.type);
    const body = fn.body!;
    const bodyLines = ts.isBlock(body)
      ? body.statements.map((s) => this.emitStmt(s, '  ')).filter(Boolean).join('\n')
      : `  return ${this.emitExpr(body)};`;
    const retSig = ret === 'void' ? '' : ` -> ${ret}`;
    this.helperFns.push(`fn ${name}(${params.join(', ')})${retSig} {\n${bodyLines}\n}`);
  }

  transpile(): TranspiledShaderStages {
    for (const stmt of this.sf.statements) {
      if (ts.isImportDeclaration(stmt)) continue;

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
            if (callee === 'd.struct' && init.arguments[0] && ts.isObjectLiteralExpression(init.arguments[0])) {
              const st = this.parseStructLiteral(name, init.arguments[0]);
              const body = st.fields.map((f) => `  ${f.name}: ${f.wgslType},`).join('\n');
              this.commonDecls.push(`struct ${st.name} {\n${body}\n};`);
              continue;
            }

            // tgpu.uniform(Schema, stage?)
            if (callee === 'tgpu.uniform' && init.arguments[0]) {
              const t = mapSchemaExpr(init.arguments[0]);
              const stageHint = init.arguments[1] && ts.isStringLiteral(init.arguments[1])
                ? (init.arguments[1].text as 'vertex' | 'fragment' | 'compute')
                : 'all';
              const b = this.nextBinding++;
              this.stageResources.set(name, `@group(0) @binding(${b}) var<uniform> ${name}: ${t};`);
              this.resourceStage.set(name, stageHint);
              continue;
            }

            // tgpu.storage(d.arrayOf(T), 'read' | 'read_write')
            if (callee === 'tgpu.storage' && init.arguments[0]) {
              const t = mapSchemaExpr(init.arguments[0]);
              const mode = init.arguments[1] && ts.isStringLiteral(init.arguments[1]) ? init.arguments[1].text : 'read';
              const b = this.nextBinding++;
              this.stageResources.set(name, `@group(0) @binding(${b}) var<storage, ${mode}> ${name}: ${t};`);
              this.resourceStage.set(name, 'compute');
              continue;
            }

            // tgpu.texture2d() / tgpu.sampler()
            if (callee === 'tgpu.texture2d') {
              const b = this.nextBinding++;
              this.stageResources.set(name, `@group(0) @binding(${b}) var ${name}: texture_2d<f32>;`);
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

            // tgpu.vertexFn(spec)(fn) / tgpu.fragmentFn(spec)(fn) / tgpu.computeFn(spec)(fn)
            if (ts.isCallExpression(init.expression)) {
              const outerCallee = init.expression.expression.getText(this.sf).trim();
              const spec = init.expression.arguments[0];
              const bodyFn = init.arguments[0];
              if (
                spec && ts.isObjectLiteralExpression(spec) &&
                bodyFn && (ts.isArrowFunction(bodyFn) || ts.isFunctionExpression(bodyFn))
              ) {
                if (outerCallee === 'tgpu.vertexFn') {
                  this.parseStageFn('vertex', spec, bodyFn);
                  continue;
                }
                if (outerCallee === 'tgpu.fragmentFn') {
                  this.parseStageFn('fragment', spec, bodyFn);
                  continue;
                }
                if (outerCallee === 'tgpu.computeFn') {
                  this.parseStageFn('compute', spec, bodyFn);
                  continue;
                }
              }
            }
          }

          // Top-level constant (d.vec4f(...), number, etc.)
          const isConst = (stmt.declarationList.flags & ts.NodeFlags.Const) !== 0;
          if (isConst) {
            const typeStr = decl.type ? `: ${mapTsTypeNode(decl.type)}` : '';
            this.commonDecls.push(`const ${name}${typeStr} = ${this.emitExpr(init)};`);
          }
        }
      }
    }

    const resourcesFor = (stage: 'vertex' | 'fragment' | 'compute') => {
      const out: string[] = [];
      for (const [k, decl] of this.stageResources) {
        const st = this.resourceStage.get(k);
        if (st === 'all' || st === stage) out.push(decl);
      }
      return out;
    };

    const buildStage = (stage: 'vertex' | 'fragment' | 'compute', entry?: { decls: string[]; code: string }) => {
      if (!entry) return undefined;
      return [
        ...this.commonDecls,
        ...resourcesFor(stage),
        ...entry.decls,
        ...this.helperFns,
        entry.code,
      ].join('\n\n') + '\n';
    };

    const vertexWgsl = buildStage('vertex', this.vertexEntry);
    const fragmentWgsl = buildStage('fragment', this.fragmentEntry);
    const computeWgsl = buildStage('compute', this.computeEntry);

    const fullWgsl = [
      ...this.commonDecls,
      ...[...this.stageResources.values()],
      ...(this.vertexEntry?.decls ?? []),
      ...(this.fragmentEntry?.decls ?? []),
      ...(this.computeEntry?.decls ?? []),
      ...this.helperFns,
      this.vertexEntry?.code,
      this.fragmentEntry?.code,
      this.computeEntry?.code,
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
