// Look at the built exercise page before publishing it: serve the site folder, open it in the headless browser at a
// phone's and a desktop's size, and save what each exercise looks like.
//   node scripts/mocap/exercise-web-check.mjs [--site artifacts/exercise-web/site] [--out artifacts/exercise-web/check]
//        [--exercises 1,3] [--url https://...]   (--url checks a published copy instead of the local folder)
//        [--query "at=0&orbit=60,10,2.2,0,1.3,0"] [--clip] [--scheme dark] [--only phone|desktop] [--tag name]
// --query adds the page's own link parameters (a held moment, a camera), --clip opens the library clip inset.
// --tour also walks one visit through every exercise (performers change places), the clip inset, half speed and pause.
// Prints page errors, failed requests and the bytes each view downloaded; exits 1 if a view did not come up.
import { createReadStream, existsSync, mkdirSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import path from 'node:path';
import { launchBrowser } from './review.mjs';

const flag = (name, fallback) => { const i = process.argv.indexOf(`--${name}`); return i > 0 ? process.argv[i + 1] : fallback; };
const site = path.resolve(flag('site', 'artifacts/exercise-web/site')), out = path.resolve(flag('out', 'artifacts/exercise-web/check')); mkdirSync(out, { recursive: true });
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.glb': 'model/gltf-binary', '.mp4': 'video/mp4', '.woff2': 'font/woff2', '.clip': 'application/octet-stream' };
let origin = flag('url', ''), server;
if (!origin) {
  server = createServer((request, response) => {
    const name = decodeURIComponent(new URL(request.url, 'http://local').pathname), file = path.join(site, name === '/' ? 'index.html' : name);
    if (!file.startsWith(site) || !existsSync(file) || !statSync(file).isFile()) { response.writeHead(404).end(); return; }
    response.writeHead(200, { 'content-type': types[path.extname(file)] ?? 'application/octet-stream', 'content-length': statSync(file).size });
    createReadStream(file).pipe(response);
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve)); origin = `http://127.0.0.1:${server.address().port}/`;
}
const views = [{ name: 'phone', width: 390, height: 844, deviceScaleFactor: 2, isMobile: true, hasTouch: true }, { name: 'desktop', width: 1440, height: 900, deviceScaleFactor: 1 }];
const wanted = flag('exercises', '1').split(',').map(Number), browser = await launchBrowser(); let failed = 0;
if (flag('only', '')) views.splice(0, views.length, ...views.filter(view => view.name === flag('only', '')));
try {
  for (const view of views) for (const exercise of wanted) {
    const context = await browser.newContext({ viewport: { width: view.width, height: view.height }, deviceScaleFactor: view.deviceScaleFactor, isMobile: Boolean(view.isMobile), hasTouch: Boolean(view.hasTouch), colorScheme: flag('scheme', 'light') });
    const page = await context.newPage(), problems = []; let bytes = 0;
    page.on('pageerror', error => problems.push(`error: ${error.message}`));
    page.on('console', message => { if (message.type() === 'error') problems.push(`console: ${message.text()}`); });
    page.on('requestfailed', request => problems.push(`failed: ${request.url()}`));
    page.on('response', async response => { try { bytes += (await response.body()).length; } catch {} });
    const started = Date.now();
    await page.goto(`${origin}${origin.includes('?') ? '&' : '?'}exercise=${exercise}${flag('query', '') ? '&' + flag('query', '') : ''}`);
    const up = await page.waitForFunction(() => document.getElementById('stage')?.getAttribute('aria-busy') === 'false' && document.getElementById('wait')?.hidden, null, { timeout: 120000 }).then(() => true, () => false);
    if (process.argv.includes('--clip')) await page.click('#clip-toggle');
    await page.waitForTimeout(1200);
    const file = path.join(out, `${view.name}-${exercise}${flag('tag', '') ? '-' + flag('tag', '') : ''}.png`); await page.screenshot({ path: file });
    let toured = true;
    if (process.argv.includes('--tour') && up) {
      const settled = () => page.waitForFunction(() => document.getElementById('stage')?.getAttribute('aria-busy') === 'false' && document.getElementById('wait')?.hidden, null, { timeout: 120000 }).then(() => true, () => false);
      const count = await page.locator('.xd-item').count();
      for (let i = 0; i < count && toured; i++) { await page.locator('.xd-item').nth(i).click(); await page.waitForTimeout(150); toured = await settled() && await page.evaluate(() => document.getElementById('fail')?.hidden); await page.waitForTimeout(400); }
      await page.click('#clip-toggle'); await page.click('[data-rate="0.5"]'); await page.waitForTimeout(600); await page.click('#play'); await page.waitForTimeout(300);
      const state = await page.evaluate(() => ({ film: !document.getElementById('clip').hidden && document.getElementById('film').readyState > 1, paused: document.getElementById('play').getAttribute('aria-label') === 'Play', current: [...document.querySelectorAll('.xd-item')].findIndex(item => item.getAttribute('aria-current') === 'true') + 1 }));
      console.log(`   tour: ${count} exercises ${toured ? 'all came up' : 'FAILED'}; clip inset ${state.film ? 'playing' : 'NOT READY'}, ${state.paused ? 'paused' : 'NOT PAUSED'}, on exercise ${state.current}`);
      await page.screenshot({ path: path.join(out, `${view.name}-tour.png`) }); toured = toured && state.film && state.paused;
    }
    const shown = up && toured && await page.evaluate(() => document.getElementById('fail')?.hidden);
    if (!shown) failed++;
    console.log(`${view.name} exercise ${exercise}: ${shown ? 'up' : 'DID NOT COME UP'} in ${((Date.now() - started) / 1000).toFixed(1)} s, ${(bytes / 1e6).toFixed(2)} MB downloaded, ${file}${problems.length ? '\n   ' + problems.join('\n   ') : ''}`);
    await context.close();
  }
} finally { await browser.close(); server?.close(); }
process.exit(failed ? 1 : 0);
