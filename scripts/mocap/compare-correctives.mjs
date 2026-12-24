// The same frames of a clip with the pose correctives off (left) and on (right): the raised-arm, arms-down and
// deep-bend shapes of a Color dancer. A close-up that follows the neck.
//   node scripts/mocap/compare-correctives.mjs <clip.json> <model> <t,t> <out.jpg> <camera x,y,z> [prop] [glb]
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { mkdirSync, writeFileSync, rmSync } from 'node:fs';
import os from 'node:os';
import { findTool } from './beats.mjs';
import { prepareReviewApp, serveReview, launchBrowser } from './review.mjs';
const [clip, model, times, out, cam, prop, glb] = process.argv.slice(2);
await prepareReviewApp();
const server = await serveReview(), browser = await launchBrowser();
try {
  const page = await browser.newPage({ viewport: { width: 900, height: 900 } });
  page.on('pageerror', e => console.error('page error:', e.message));
  const query = new URLSearchParams({ clip: `/clip?path=${encodeURIComponent(path.resolve(clip))}`, w: 900, h: 900, model, mode: 'raw', planted: '1', theme: 'light', pulse: '0', follow: 'neck', camera: cam, target: '0,0.2,0', ...(prop ? { prop } : {}), ...(glb ? { glb } : {}) });
  await page.goto(`http://127.0.0.1:${server.address().port}/review.html?${query}`);
  await page.waitForFunction(() => window.ready, null, { timeout: 180000 });
  const folder = path.join(os.tmpdir(), `ab-${process.pid}`); mkdirSync(folder, { recursive: true }); let n = 0;
  for (const t of times.split(',').map(Number)) for (const off of [true, false]) {
    await page.evaluate(off => { window.correctivesOff = off; }, off);
    const url = await page.evaluate(t => window.renderAt(t), t);
    writeFileSync(path.join(folder, `${String(n++).padStart(3, '0')}.jpg`), Buffer.from(url.slice(url.indexOf(',') + 1), 'base64'));
  }
  const r = spawnSync(findTool('ffmpeg'), ['-v', 'error', '-y', '-framerate', '1', '-i', path.join(folder, '%03d.jpg'), '-vf', `tile=2x${n / 2}`, '-frames:v', '1', '-q:v', '3', path.resolve(out)], { encoding: 'utf8' });
  if (r.status !== 0) throw new Error(r.stderr);
  rmSync(folder, { recursive: true, force: true }); console.log(out);
} finally { await browser.close(); server.close(); }
