// Render a captured clip on a studio character, optionally beside its source video.
//   node scripts/mocap/review.mjs --clip artifacts/captured-dances/x.json --out x.mp4
//        [--video src.mp4 --start 12.4 --rate 1.08] [--model aj] [--view front] [--mode raw] [--seconds 20]
// --rate is clip seconds per video second (source BPM / 120) so both stay in step.
// The review page is bundled once and served from memory-free static files: a
// dev server would crawl and watch the whole asset tree.
import { build } from 'vite';
import { chromium } from 'playwright';
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { createReadStream, existsSync, readdirSync, realpathSync, statSync } from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { fileURLToPath } from 'node:url';
import { findTool } from './beats.mjs';

// The folder's true spelling: started from a shell whose path differs in letter case, vite cannot match its own module ids.
const here = realpathSync.native(path.dirname(fileURLToPath(import.meta.url))), root = path.resolve(here, '../..');
// REVIEW_APP_DIR: a separate bundle folder, so two sessions rendering at once do not rebuild over each other.
const bundle = process.env.REVIEW_APP_DIR ? path.resolve(process.env.REVIEW_APP_DIR) : path.join(root, '.cache/mocap/review-app');

export async function prepareReviewApp() {
  const sources = [...readdirSync(here).filter(n => /\.(ts|html)$/.test(n)).map(n => path.join(here, n)), ...readdirSync(path.join(root, 'src')).map(n => path.join(root, 'src', n))];
  const built = path.join(bundle, 'review.html');
  if (existsSync(built) && sources.every(file => statSync(file).mtimeMs < statSync(built).mtimeMs)) return;
  await build({ configFile: false, root: here, base: './', publicDir: false, logLevel: 'error', build: { outDir: bundle, emptyOutDir: true, target: 'es2022', rollupOptions: { input: path.join(here, 'review.html') }, chunkSizeWarningLimit: 4000 } });
}

const types = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.glb': 'model/gltf-binary', '.css': 'text/css' };
export function serveReview() {
  const server = createServer((request, response) => {
    const url = new URL(request.url, 'http://local');
    let file;
    if (url.pathname === '/clip') file = path.resolve(url.searchParams.get('path'));
    else if (url.pathname === '/rig.json') file = path.join(here, 'rig.json');
    else if (url.pathname.startsWith('/models/')) file = path.join(root, 'assets/public', url.pathname);
    else file = path.join(bundle, url.pathname);
    if (!existsSync(file) || !statSync(file).isFile() || !realpathSync.native(file).startsWith(root)) { response.writeHead(404).end(); return; }
    response.writeHead(200, { 'content-type': types[path.extname(file)] ?? 'application/octet-stream', 'cache-control': 'no-store' });
    createReadStream(file).pipe(response);
  });
  return new Promise(resolve => server.listen(0, '127.0.0.1', () => resolve(server)));
}

export async function launchBrowser() {
  // Use whichever Playwright Chromium build is installed; the pinned one may not be.
  const cache = path.join(os.homedir(), 'AppData/Local/ms-playwright');
  const builds = existsSync(cache) ? readdirSync(cache).filter(n => /^chromium-\d+$/.test(n)).sort().reverse().map(n => path.join(cache, n, 'chrome-win64', 'chrome.exe')).filter(existsSync) : [];
  return chromium.launch({ headless: true, ...(builds.length ? { executablePath: builds[0] } : {}), args: ['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist', '--enable-unsafe-swiftshader'] });
}

/** Render one clip to a video file. `options`: clip, out, video, start, rate, model, view, mode, seconds, fps, size, still;
 *  for exercise clips also width, height, theme, pulse, planted, prop, period, top (see review.ts). */
export async function renderReview(browser, origin, options) {
  const fps = Number(options.fps ?? 30), size = Number(options.size ?? 720), rate = Number(options.rate ?? 1), start = Number(options.start ?? 0);
  const width = Number(options.width ?? size), height = Number(options.height ?? size);
  const page = await browser.newPage({ viewport: { width, height } });
  try {
    page.on('pageerror', error => console.error('page error:', error.message));
    const extra = Object.fromEntries(['theme', 'pulse', 'planted', 'prop', 'period', 'top', 'yaw'].filter(key => options[key] !== undefined && options[key] !== '').map(key => [key, String(options[key])]));
    const query = new URLSearchParams({ clip: `/clip?path=${encodeURIComponent(path.resolve(options.clip))}`, w: width, h: height, model: options.model ?? 'aj', view: options.view ?? 'front', ...(options.mode ? { mode: options.mode } : {}), ...(options.still ? { still: '1' } : {}), ...extra });
    await page.goto(`${origin}/review.html?${query}`);
    await page.waitForFunction(() => window.ready, null, { timeout: 120000 });
    const info = await page.evaluate(() => window.info);
    const seconds = Number(options.seconds ?? info.duration / rate), frames = Math.round(seconds * fps);
    const inputs = ['-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'mjpeg', '-i', '-'];
    let filter = '[0:v]null[v]', maps = ['-map', '[v]'];
    if (options.video) {
      inputs.push('-ss', String(start), '-t', String(seconds), '-i', path.resolve(options.video));
      filter = `[1:v]fps=${fps},scale=-2:${size}[a];[a][0:v]hstack=inputs=2[v]`;
      maps = ['-map', '[v]', '-map', '1:a?', '-shortest'];
    } else if (options.audio) {
      inputs.push('-i', path.resolve(options.audio));
      maps = ['-map', '[v]', '-map', '1:a', '-shortest'];
    }
    const ffmpeg = spawn(findTool('ffmpeg'), ['-v', 'error', '-y', ...inputs, '-filter_complex', filter, ...maps, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-preset', 'veryfast', '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', path.resolve(options.out)], { stdio: ['pipe', 'inherit', 'inherit'] });
    const done = new Promise((resolve, reject) => { ffmpeg.on('exit', code => code ? reject(new Error(`ffmpeg exited ${code}`)) : resolve()); });
    for (let frame = 0; frame < frames; frame++) {
      const url = await page.evaluate(time => window.renderAt(time), frame / fps * rate);
      const bytes = Buffer.from(url.slice(url.indexOf(',') + 1), 'base64');
      if (!ffmpeg.stdin.write(bytes)) await new Promise(resolve => ffmpeg.stdin.once('drain', resolve));
    }
    ffmpeg.stdin.end(); await done;
    return { out: options.out, frames, seconds, beats: info.beats, clipSeconds: info.duration };
  } finally { await page.close(); }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = Object.fromEntries(process.argv.slice(2).join(' ').split('--').filter(Boolean).map(part => { const [key, ...rest] = part.trim().split(' '); return [key, rest.join(' ') || true]; }));
  await prepareReviewApp();
  const server = await serveReview(), browser = await launchBrowser();
  try { console.log(JSON.stringify(await renderReview(browser, `http://127.0.0.1:${server.address().port}`, args))); }
  finally { await browser.close(); server.close(); }
}
