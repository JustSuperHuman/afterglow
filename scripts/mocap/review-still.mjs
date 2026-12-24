// Single frames of a clip on a character, for close inspection: a contact sheet and, optionally, measurements.
//   node scripts/mocap/review-still.mjs --clip x.json --model ms-color --times 0,1.5,3 --out sheet.jpg
//        [--columns 4] [--probe leftfoot,lefttoebase] [any review.ts option: mode, planted, prop, theme, top,
//         view, camera x,y,z, target x,y,z, follow <bone>, fov, width, height, period, posture, pulse]
// --probe prints each named bone's world position and rotation at every time (JSON), after the same
// pose, planting and grip the render uses. --skin <bone,bone> prints where the skin each bone moves
// lies relative to its joint (a fingertip's skin belongs ahead of its last joint, not behind it).
import { spawnSync } from 'node:child_process';
import { mkdirSync, writeFileSync, rmSync } from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { findTool } from './beats.mjs';
import { prepareReviewApp, serveReview, launchBrowser } from './review.mjs';

const args = Object.fromEntries(process.argv.slice(2).join(' ').split('--').filter(Boolean).map(part => { const [key, ...rest] = part.trim().split(' '); return [key, rest.join(' ') || '1']; }));
const times = String(args.times ?? '0').split(',').map(Number), width = Number(args.width ?? 720), height = Number(args.height ?? 720);
const { clip, out, columns, probe, times: _, ...rest } = args;
await prepareReviewApp();
const server = await serveReview(), browser = await launchBrowser();
try {
  const page = await browser.newPage({ viewport: { width, height } });
  page.on('pageerror', error => console.error('page error:', error.message));
  page.on('console', message => { if (message.type() === 'error' || message.text().startsWith('[review]')) console.error(message.text()); });
  const query = new URLSearchParams({ clip: `/clip?path=${encodeURIComponent(path.resolve(clip))}`, w: width, h: height, ...rest });
  await page.goto(`http://127.0.0.1:${server.address().port}/review.html?${query}`);
  await page.waitForFunction(() => window.ready, null, { timeout: 180000 });
  const folder = path.join(os.tmpdir(), `review-still-${process.pid}`); mkdirSync(folder, { recursive: true });
  const measured = [];
  for (const [index, time] of times.entries()) {
    const url = await page.evaluate(t => window.renderAt(t), time);
    writeFileSync(path.join(folder, `${String(index).padStart(3, '0')}.jpg`), Buffer.from(url.slice(url.indexOf(',') + 1), 'base64'));
    if (probe) measured.push({ time, bones: await page.evaluate(keys => window.probe(keys), probe.split(',')) });
    if (rest.skin) console.error('[skin]', time, JSON.stringify(await page.evaluate(keys => keys.map(key => window.skinStats(key)), rest.skin.split(','))));
  }
  if (out) {
    const across = Number(columns ?? Math.min(times.length, 4)), down = Math.ceil(times.length / across);
    mkdirSync(path.dirname(path.resolve(out)), { recursive: true });
    const result = spawnSync(findTool('ffmpeg'), ['-v', 'error', '-y', '-framerate', '1', '-i', path.join(folder, '%03d.jpg'), '-vf', `tile=${across}x${down}`, '-frames:v', '1', '-q:v', '3', path.resolve(out)], { encoding: 'utf8' });
    if (result.status !== 0) throw new Error(result.stderr);
  }
  rmSync(folder, { recursive: true, force: true });
  if (probe) console.log(JSON.stringify(measured));
  else console.log(out);
} finally { await browser.close(); server.close(); }
