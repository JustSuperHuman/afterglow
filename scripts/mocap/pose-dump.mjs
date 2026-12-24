// The body's joint skin matrices and pose-corrective weights at chosen times of a clip, as the review player poses
// them (planted feet, grip and hand contact included). scripts/audit-color-poses.py replays them on the model file.
//   node scripts/mocap/pose-dump.mjs <clip.json> <model> <t,t,...> <out.json> [prop] [glb path]
import path from 'node:path';
import { writeFileSync } from 'node:fs';
import { prepareReviewApp, serveReview, launchBrowser } from './review.mjs';
const [clip, model, times, out, prop, glb] = process.argv.slice(2);
await prepareReviewApp();
const server = await serveReview(), browser = await launchBrowser();
try {
  const page = await browser.newPage({ viewport: { width: 256, height: 256 } });
  page.on('pageerror', e => console.error('page error:', e.message));
  const query = new URLSearchParams({ clip: `/clip?path=${encodeURIComponent(path.resolve(clip))}`, w: 256, h: 256, model, mode: 'raw', planted: '1', theme: 'light', pulse: '0', ...(prop ? { prop } : {}), ...(glb ? { glb } : {}) });
  await page.goto(`http://127.0.0.1:${server.address().port}/review.html?${query}`);
  await page.waitForFunction(() => window.ready, null, { timeout: 180000 });
  const frames = [];
  for (const t of times.split(',').map(Number)) { await page.evaluate(t => window.renderAt(t), t); frames.push({ time: t, ...(await page.evaluate(() => window.poseDump())) }); }
  writeFileSync(out, JSON.stringify(frames));
} finally { await browser.close(); server.close(); }
