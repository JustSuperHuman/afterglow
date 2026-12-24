// A stretch of a beat-synced take on a studio character, beside the source video it was measured from.
//   node scripts/mocap/review-take.mjs VIDEO_ID --from 9 --counts 32 [--model claudia] [--mirror] [--sheet 12]
// Writes artifacts/captured-dances/review/take-<id>-<from>.mp4, plus a contact sheet
// of evenly spaced frames (--sheet N) for a quick look without playing the video.
import { spawnSync } from 'node:child_process';
import { mkdirSync } from 'node:fs';
import path from 'node:path';
import { findTool } from './beats.mjs';
import { prepareReviewApp, serveReview, launchBrowser, renderReview } from './review.mjs';

const flag = (name, fallback) => { const i = process.argv.indexOf(`--${name}`); return i > 0 ? process.argv[i + 1] ?? true : fallback; };
const id = process.argv[2], from = Number(flag('from', 1)), counts = Number(flag('counts', 32)), model = flag('model', 'claudia'), sheet = Number(flag('sheet', 0));
if (!id || id.startsWith('--')) throw new Error('usage: review-take.mjs VIDEO_ID --from BEAT --counts N');
const python = path.resolve('.cache/mocap/venv/Scripts/python.exe'), dir = 'artifacts/captured-dances/review';
mkdirSync(dir, { recursive: true }); mkdirSync('.cache/mocap/review-take', { recursive: true });
const name = `take-${id}-${from}${process.argv.includes('--mirror') ? 'm' : ''}`, json = path.resolve(`.cache/mocap/review-take/${name}.json`), out = `${dir}/${name}.mp4`;
const composed = spawnSync(python, ['scripts/mocap/compose.py', '--source', id, '--from', String(from), '--counts', String(counts), ...(process.argv.includes('--mirror') ? ['--mirror'] : []), '--out', json], { encoding: 'utf8' });
if (composed.status !== 0) throw new Error(composed.stderr);
const info = JSON.parse(composed.stdout.trim().split('\n').at(-1));
await prepareReviewApp();
const server = await serveReview(), browser = await launchBrowser();
try {
  const result = await renderReview(browser, `http://127.0.0.1:${server.address().port}`, { clip: json, out, video: `assets/reference/dance-videos/${id}/video.mp4`, start: info.video_start, rate: info.review_rate, seconds: counts / 2 / info.review_rate, model, still: 1, size: Number(flag('size', 720)) });
  console.log(JSON.stringify({ ...result, video_start: info.video_start }));
} finally { await browser.close(); server.close(); }
if (sheet) {
  // One frame per count, on the count, so a pose can be compared with its source at a glance.
  const columns = Math.min(sheet, 3), rows = Math.ceil(sheet / columns), seconds = counts / 2 / info.review_rate;
  const made = spawnSync(findTool('ffmpeg'), ['-v', 'error', '-y', '-i', out, '-vf', `fps=${sheet / seconds},scale=640:-2,tile=${columns}x${rows}`, '-frames:v', '1', '-q:v', '4', `${dir}/${name}.jpg`], { encoding: 'utf8' });
  if (made.status !== 0) throw new Error(made.stderr);
  console.log(`${dir}/${name}.jpg`);
}
