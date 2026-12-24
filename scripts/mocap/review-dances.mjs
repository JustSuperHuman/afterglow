// Render every composed dance (or the ones named) for review.
//   node scripts/mocap/review-dances.mjs [id ...] [--model claudia] [--view front]
import { readFileSync, mkdirSync } from 'node:fs';
import { prepareReviewApp, serveReview, launchBrowser, renderReview } from './review.mjs';
const argv = process.argv.slice(2);
const names = argv.filter((a, i) => !a.startsWith('--') && !(argv[i - 1] ?? '').startsWith('--'));
const flag = name => { const i = process.argv.indexOf(`--${name}`); return i > 0 ? process.argv[i + 1] : undefined; };
const sheet = JSON.parse(readFileSync('scripts/mocap/dances.json', 'utf8'));
mkdirSync('artifacts/captured-dances/review', { recursive: true });
await prepareReviewApp();
const server = await serveReview(), browser = await launchBrowser();
try {
  for (const dance of sheet.dances.filter(d => !names.length || names.includes(d.id))) {
    const view = flag('view') ?? 'front';
    const result = await renderReview(browser, `http://127.0.0.1:${server.address().port}`, { clip: `assets/reference/motions/captured-dances/${dance.id}.json`, out: `artifacts/captured-dances/review/${dance.id}-${view}.mp4`, model: flag('model') ?? 'aj', view, size: flag('size') ?? 720 });
    console.log(JSON.stringify(result));
  }
} finally { await browser.close(); server.close(); }
