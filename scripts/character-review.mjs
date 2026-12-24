import http from 'node:http';
import { promises as fs, createReadStream } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { randomBytes } from 'node:crypto';
import { spawn } from 'node:child_process';
import { listCharacters, setKept, allowedMedia, safePath } from './character-library.mjs';
import { deleteCharacters, listDeleted } from './character-cleanup.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const port = Number(process.env.CHARACTER_REVIEW_PORT ?? 4318);
const origin = `http://127.0.0.1:${port}`;
const csrf = randomBytes(32).toString('hex');
let mutations = Promise.resolve();
const serialized = work => { const operation = mutations.then(work); mutations = operation.catch(() => {}); return operation; };
const mime = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.png': 'image/png', '.jpg': 'image/jpeg', '.webp': 'image/webp', '.glb': 'model/gltf-binary', '.blend': 'application/octet-stream' };
const json = (response, status, body) => { response.writeHead(status, { 'content-type': 'application/json', 'cache-control': 'no-store' }); response.end(JSON.stringify(body)); };
async function payload(request) {
  let data = '';
  for await (const chunk of request) { data += chunk; if (data.length > 64000) throw new Error('Request is too large'); }
  return JSON.parse(data);
}

async function sendFile(request, response, filename) {
  const stat = await fs.stat(filename);
  const headers = { 'content-type': mime[path.extname(filename).toLowerCase()] ?? 'application/octet-stream', 'cache-control': 'no-cache', 'accept-ranges': 'bytes' };
  const match = /^bytes=(\d+)-(\d*)$/.exec(request.headers.range ?? '');
  let start = 0, end = stat.size - 1;
  if (match) { start = Number(match[1]); end = Math.min(Number(match[2] || end), end); }
  if (start > end || start >= stat.size) { response.writeHead(416); response.end(); return; }
  if (match) headers['content-range'] = `bytes ${start}-${end}/${stat.size}`;
  headers['content-length'] = end - start + 1;
  response.writeHead(match ? 206 : 200, headers);
  const stream = createReadStream(filename, { start, end });
  stream.on('error', () => response.destroy());
  response.on('close', () => stream.destroy());
  stream.pipe(response);
}

const server = http.createServer(async (request, response) => {
  response.setHeader('X-Content-Type-Options', 'nosniff');
  response.setHeader('Referrer-Policy', 'no-referrer');
  try {
    if (![new URL(origin).host, `localhost:${port}`].includes(request.headers.host)) { json(response, 403, { error: 'Use the local character review address' }); return; }
    const url = new URL(request.url, origin);
    if (request.method === 'GET' && url.pathname === '/api/health') { json(response, 200, { app: 'afterglow-character-review', root }); return; }
    if (request.method === 'GET' && url.pathname === '/api/library') {
      const [characters, deleted] = await Promise.all([listCharacters(root), listDeleted(root)]);
      json(response, 200, { characters, deleted, csrf, workspace: root }); return;
    }
    if (request.method === 'POST' && url.pathname.startsWith('/api/')) {
      if (![origin, `http://localhost:${port}`].includes(request.headers.origin) || request.headers['x-character-review-token'] !== csrf || !request.headers['content-type']?.startsWith('application/json')) { json(response, 403, { error: 'Refresh the character display and try again' }); return; }
      const body = await payload(request);
      await serialized(async () => {
        if (url.pathname === '/api/keep') await setKept(root, body.ids, Boolean(body.kept));
        else if (url.pathname === '/api/remove') {
          if (body.permanent !== true) throw new Error('Refresh the display to review permanent deletion');
          await deleteCharacters(root, body.ids);
        }
        else if (url.pathname === '/api/open') {
          const character = (await listCharacters(root)).find(c => c.id === body.id);
          if (!character) throw new Error('Character no longer exists');
          if (body.target === 'blender' && character.format === 'Blender') {
            const executable = process.env.BLENDER_PATH ?? 'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe';
            await fs.access(executable);
            const child = spawn(executable, [await safePath(root, character.file)], { detached: true, stdio: 'ignore' });
            child.unref();
          } else {
            const child = spawn('explorer.exe', [await safePath(root, character.folder)], { detached: true, stdio: 'ignore' });
            child.unref();
          }
        } else throw new Error('Unknown action');
      });
      json(response, 200, { ok: true }); return;
    }
    if (request.method === 'GET' && url.pathname === '/media') { await sendFile(request, response, await allowedMedia(root, url.searchParams.get('path'))); return; }
    if (request.method === 'GET' && url.pathname.startsWith('/vendor/three/')) {
      const relative = decodeURIComponent(url.pathname.slice('/vendor/three/'.length));
      if (!relative.endsWith('.js')) throw new Error('Only browser modules are available');
      await sendFile(request, response, await safePath(path.join(root, 'node_modules/three'), relative)); return;
    }
    const files = { '/': 'index.html', '/app.js': 'app.js', '/viewer.js': 'viewer.js', '/style.css': 'style.css' };
    if (request.method === 'GET' && files[url.pathname]) { await sendFile(request, response, path.join(root, 'character-review', files[url.pathname])); return; }
    json(response, 404, { error: 'Not found' });
  } catch (error) { json(response, error.code === 'ENOENT' ? 404 : 400, { error: error.message }); }
});

function openBrowser() { const child = spawn('cmd.exe', ['/d', '/c', 'start', '', origin], { detached: true, stdio: 'ignore', windowsHide: true }); child.unref(); }
server.on('error', async error => {
  if (error.code === 'EADDRINUSE') {
    const health = await fetch(origin + '/api/health').then(r => r.json()).catch(() => null);
    if (health?.app === 'afterglow-character-review' && health.root === root) { if (process.argv.includes('--open')) openBrowser(); console.log(`Character display already running: ${origin}`); return; }
  }
  console.error(error.message); process.exitCode = 1;
});
server.listen(port, '127.0.0.1', () => { console.log(`Character display: ${origin}`); if (process.argv.includes('--open')) openBrowser(); });
