import { spawn } from 'node:child_process';
import electron from 'electron';
import { fileURLToPath } from 'node:url';
const root = fileURLToPath(new URL('../', import.meta.url));
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE; delete env.AFTERGLOW_DEV_URL;
// Electron is the interactive app, not a background helper. SW_HIDE can hide
// its first BrowserWindow on Windows even while the renderer keeps running.
const child = spawn(electron, [root, ...process.argv.slice(2)], { cwd: root, env, stdio: 'inherit', windowsHide: false });
child.once('error', error => { console.error('Could not start Afterglow:', error.message); process.exit(1); });
child.once('exit', code => process.exit(code ?? 1));
