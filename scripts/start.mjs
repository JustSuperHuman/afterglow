import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url));
// Run the checkout's own tools, regardless of the caller's working directory
// or whether start was invoked through Bun, npm, or Node.
for (const [script, args] of [
  ['../node_modules/typescript/bin/tsc', ['--noEmit']],
  ['../node_modules/vite/bin/vite.js', ['build']],
]) {
  const code = await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [fileURLToPath(new URL(script, import.meta.url)), ...args], { cwd: root, stdio: 'inherit', windowsHide: true });
    child.once('error', reject);
    child.once('exit', code => resolve(code ?? 1));
  });
  if (code !== 0) process.exit(code);
}
await import('./launch.mjs');
