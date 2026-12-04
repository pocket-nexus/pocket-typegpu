#!/usr/bin/env bun
/**
 * Compile app/main.tsx + compiled RSX .vpo/.fpo shaders into .build/app.pkb via PocketJS compiler.
 */
import { mkdirSync } from 'node:fs';
import { resolve } from 'node:path';

const ROOT = resolve(import.meta.dir, '..');
const POCKETJS_ROOT = resolve(ROOT, '../pocketjs');
const OUT_DIR = resolve(ROOT, '.build');
const OUT_PKB = resolve(OUT_DIR, 'app.pkb');
const CONFIG_PATH = resolve(ROOT, 'app/pocket.host.config.ts');

mkdirSync(OUT_DIR, { recursive: true });

console.log('[build-app] Compiling Pocket TypeGPU app bundle (.pkb)...');
const proc = Bun.spawn(
  [
    'bun',
    resolve(POCKETJS_ROOT, 'tools/pocket.ts'),
    'compile',
    '--config',
    CONFIG_PATH,
    '--target',
    'ps3-runtime',
    '--output',
    OUT_PKB,
  ],
  { cwd: POCKETJS_ROOT, stdout: 'inherit', stderr: 'inherit' },
);
const code = await proc.exited;
if (code !== 0) {
  throw new Error(`PocketJS app compile failed (exit ${code})`);
}
console.log(`[build-app] Bundle ready -> ${OUT_PKB}`);
