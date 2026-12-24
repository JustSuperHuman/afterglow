// Runs the production bundle offscreen on the real GPU, for measuring and
// checking. A dev server would crawl and watch the whole asset tree, and a
// normal build copies it, so this bundles without assets and serves them from
// where they are.
import { build } from 'vite';
import { chromium } from 'playwright';
import { createServer } from 'node:http';
import { createReadStream, existsSync, readdirSync, realpathSync, statSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = realpathSync.native(path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'));
const assets = path.join(root, 'assets/public');
const types = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.glb': 'model/gltf-binary', '.css': 'text/css', '.png': 'image/png', '.jpg': 'image/jpeg', '.webp': 'image/webp', '.m4a': 'audio/mp4' };

/** Bundle the current source; returns the bundle folder. */
export async function bundleApp(outDir = path.join(root, '.cache/harness', String(process.pid))) {
  await build({ configFile: path.join(root, 'vite.config.ts'), root, logLevel: 'error', build: { outDir, emptyOutDir: true, copyPublicDir: false, chunkSizeWarningLimit: 4000 } });
  return outDir;
}

export async function serveApp(bundle) {
  const server = createServer((request, response) => {
    const name = decodeURIComponent(new URL(request.url, 'http://local').pathname), relative = name === '/' ? 'index.html' : name.slice(1);
    const file = [bundle, assets].map(base => path.resolve(base, relative)).find(file => existsSync(file) && statSync(file).isFile() && [bundle, assets].some(base => file.startsWith(path.resolve(base) + path.sep)));
    if (!file) { response.writeHead(404).end(); return; }
    response.writeHead(200, { 'content-type': types[path.extname(file)] ?? 'application/octet-stream', 'content-length': statSync(file).size });
    createReadStream(file).pipe(response);
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  return { url: `http://127.0.0.1:${server.address().port}/`, close: () => server.close() };
}

/** The newest browser Playwright has installed, whichever version it asks for. */
export function launchBrowser(...extra) {
  const store = path.join(process.env.LOCALAPPDATA ?? path.join(os.homedir(), 'AppData/Local'), 'ms-playwright');
  const builds = existsSync(store) ? readdirSync(store).filter(d => /^chromium-\d+$/.test(d)).sort((a, b) => Number(b.slice(9)) - Number(a.slice(9))).flatMap(d => ['chrome-win64', 'chrome-win'].map(f => path.join(store, d, f, 'chrome.exe'))).filter(existsSync) : [];
  return chromium.launch({ headless: true, ...(builds.length ? { executablePath: builds[0] } : { channel: 'chromium' }), args: ['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist', '--force_high_performance_gpu', '--autoplay-policy=no-user-gesture-required', ...extra] });
}

/** Open the studio, wait for its performer, and park the app's own render loop: `window.__render(time)` draws one frame. */
export async function openStudio(browser, url, { width = 1600, height = 1000 } = {}) {
  const page = await browser.newPage({ viewport: { width, height } }), errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error' && !/favicon|404/.test(m.text())) errors.push(m.text()); });
  page.setDefaultTimeout(60000);
  await page.goto(url);
  await page.waitForFunction(() => window.__afterglow?.stage?.model);
  await page.evaluate(() => {
    const { stage, getAnalysis, sampleAt } = window.__afterglow, draw = stage.render.bind(stage);
    stage.render = () => {};
    window.__draw = draw;
    window.__render = time => { const data = getAnalysis(); draw(time, data ? sampleAt(data, time, stage.settings.lookahead) : undefined); };
  });
  return { page, errors };
}

/** Load a demo song by file name (from assets/public/audio) and wait for its plan. */
export async function loadSong(page, file) {
  await page.evaluate(async file => { const bytes = await (await fetch(`./audio/${file}`)).arrayBuffer(); await window.__afterglow.loadTrack(bytes, file); }, file);
  await page.waitForFunction(() => window.__afterglow.getAnalysis()?.choreography?.length);
}
