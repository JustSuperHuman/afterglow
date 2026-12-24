// npm run install:app — build the current source, install it for this Windows user, and put it in the Start menu.
// Settings live in %APPDATA%\Afterglow and are never touched; songs added to the installed copy are carried over.
import { execFileSync, spawnSync } from 'node:child_process';
import { cp, mkdir, rename, rm } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url)), programs = path.join(process.env.LOCALAPPDATA, 'Programs');
const home = path.join(programs, 'Afterglow'), staging = path.join(programs, 'Afterglow.new'), previous = path.join(programs, 'Afterglow.old');
const open = () => /Afterglow\.exe/i.test(execFileSync('tasklist', ['/FI', 'IMAGENAME eq Afterglow.exe', '/NH'], { encoding: 'utf8', windowsHide: true }));
const run = (script, args = [], env = {}) => { const { status } = spawnSync(process.execPath, [path.join(root, script), ...args], { cwd: root, stdio: 'inherit', windowsHide: true, env: { ...process.env, ...env } }); if (status) process.exit(status); };

if (open()) { console.error('Afterglow is open. Close it, then run this again.'); process.exit(1); }
run('node_modules/typescript/bin/tsc', ['--noEmit']);
run('node_modules/vite/bin/vite.js', ['build', '--logLevel', 'warn']);
await rm(staging, { recursive: true, force: true });
run('scripts/package.mjs', [], { AFTERGLOW_PACKAGE_OUT: staging });
const fresh = path.join(staging, 'Afterglow-win32-x64');
if (existsSync(path.join(home, 'MP3s'))) await cp(path.join(home, 'MP3s'), path.join(fresh, 'MP3s'), { recursive: true, force: false });
// The working copy is only replaced once the new one is complete.
if (open()) { console.error('Afterglow was opened during the build. Close it, then run this again.'); process.exit(1); }
await mkdir(programs, { recursive: true }); await rm(previous, { recursive: true, force: true });
if (existsSync(home)) await rename(home, previous);
try { await rename(fresh, home); } catch (error) { if (existsSync(previous)) await rename(previous, home); throw error; }
await rm(previous, { recursive: true, force: true }); await rm(staging, { recursive: true, force: true });
const link = path.join(process.env.APPDATA, 'Microsoft/Windows/Start Menu/Programs/Afterglow.lnk'), exe = path.join(home, 'Afterglow.exe');
execFileSync('powershell', ['-NoProfile', '-Command', "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:LINK);$s.TargetPath=$env:EXE;$s.WorkingDirectory=Split-Path $env:EXE;$s.IconLocation=\"$env:EXE,0\";$s.Description='A dancer for your desktop, in time with your music';$s.Save()"], { env: { ...process.env, LINK: link, EXE: exe }, windowsHide: true });
console.log(`Installed: ${exe}\nStart menu: ${link}`);
