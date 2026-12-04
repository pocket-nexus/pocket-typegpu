#!/usr/bin/env bun
/**
 * Deploy standalone PS3 Homebrew TGPU00001 (Pocket TypeGPU) directly to real PS3 over LAN.
 * Installs /dev_hdd0/game/TGPU00001/{PARAM.SFO,ICON0.PNG,USRDIR/EBOOT.BIN,USRDIR/app.pkb}
 * via webMAN FTP, refreshes XMB if needed, and launches via webMAN /play.ps3?TGPU00001.
 */
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';

const ROOT = resolve(import.meta.dir, '..');
const PS3_IP = process.env.PS3_IP ?? '192.168.8.143';
const PKG_STAGE = resolve(ROOT, '.build/ps3-native/pkg');
const EBOOT = resolve(ROOT, '.build/ps3-out/EBOOT.BIN');
const PKB = resolve(ROOT, '.build/app.pkb');
const SFO = resolve(PKG_STAGE, 'PARAM.SFO');
const ICON = resolve(PKG_STAGE, 'ICON0.PNG');

for (const f of [EBOOT, PKB, SFO, ICON]) {
  if (!existsSync(f)) throw new Error(`Missing build artifact: ${f}`);
}

async function curl(args: string[]): Promise<string> {
  const proc = Bun.spawn(['curl', '-sS', ...args], { stdout: 'pipe', stderr: 'pipe' });
  const out = await new Response(proc.stdout).text();
  const err = await new Response(proc.stderr).text();
  const code = await proc.exited;
  if (code !== 0) throw new Error(`curl failed (${code}): ${err}`);
  return out;
}

console.log(`[deploy-ps3] Target PS3: ${PS3_IP} (APPID: TGPU00001)`);

// 1. Gracefully exit any running PocketJS/TypeGPU app back to XMB
try {
  await curl([`http://${PS3_IP}/xmb.ps3$exit`]);
  await Bun.sleep(2500);
} catch {
  // Ignore if already on XMB
}

// 2. Upload standalone homebrew directory structure via FTP (--ftp-create-dirs)
const uploads: [string, string][] = [
  [SFO,   `ftp://${PS3_IP}/dev_hdd0/game/TGPU00001/PARAM.SFO`],
  [ICON,  `ftp://${PS3_IP}/dev_hdd0/game/TGPU00001/ICON0.PNG`],
  [EBOOT, `ftp://${PS3_IP}/dev_hdd0/game/TGPU00001/USRDIR/EBOOT.BIN`],
  [PKB,   `ftp://${PS3_IP}/dev_hdd0/game/TGPU00001/USRDIR/app.pkb`],
];

for (const [local, remote] of uploads) {
  console.log(`  FTP PUT -> ${remote}`);
  await curl(['--ftp-create-dirs', '-T', local, remote]);
}

// 3. Launch standalone homebrew TGPU00001 via webMAN MOD
console.log('  Launching TGPU00001 via webMAN /play.ps3?TGPU00001 ...');
await curl([`http://${PS3_IP}/play.ps3?TGPU00001`]);
console.log('[deploy-ps3] Launch command sent! Waiting 8s for PS3 boot...');
await Bun.sleep(8000);
console.log('[deploy-ps3] Done.');
