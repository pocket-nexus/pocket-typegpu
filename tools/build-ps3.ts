#!/usr/bin/env bun
/**
 * Build standalone PS3 Homebrew EBOOT.BIN & pocket-typegpu-ps3.pkg (APPID: TGPU00001).
 */
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';

const ROOT = resolve(import.meta.dir, '..');
const POCKETJS_ROOT = resolve(ROOT, '../pocketjs');
const PS3_IMAGE = process.env.POCKET_PS3_IMAGE ?? 'hldtux/ps3dev:latest';
const BUNDLE_PATH = resolve(ROOT, '.build/app.pkb');

const extraEnv = existsSync(BUNDLE_PATH) ? ['TGPU_BUNDLE_FILE=/work/.build/app.pkb'] : [];

const args = [
  'docker', 'run', '--rm',
  '-v', `${ROOT}:/work`,
  '-v', `${POCKETJS_ROOT}:/pocketjs:ro`,
  '-w', '/work/native/ps3',
  PS3_IMAGE,
  'make', '-j4', 'POCKETJS_ROOT=/pocketjs', 'TGPU_ROOT=/work', ...extraEnv,
];

console.log('[build-ps3] Building standalone PS3 Homebrew (TGPU00001: Pocket TypeGPU)...');
const child = Bun.spawn(args, { stdout: 'inherit', stderr: 'inherit' });
const code = await child.exited;
if (code !== 0) {
  throw new Error(`PS3 native build failed (exit ${code})`);
}
console.log('[build-ps3] Built:');
console.log(`  EBOOT: ${resolve(ROOT, '.build/ps3-out/EBOOT.BIN')}`);
console.log(`  PKG  : ${resolve(ROOT, '.build/ps3-out/pocket-typegpu-ps3.pkg')}`);
