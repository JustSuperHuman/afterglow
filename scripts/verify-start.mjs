import { spawn } from 'node:child_process';
import { open, readFile, stat, writeFile, mkdir } from 'node:fs/promises';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';

const root = fileURLToPath(new URL('../', import.meta.url)), keepOpen = process.argv.includes('--keep-open');
await mkdir(path.join(root, 'artifacts'), { recursive: true });
const logPath = path.join(root, 'artifacts/start-verification.log'), log = await open(logPath, 'w'), started = Date.now();
// Deliberately inherit a stale development override: start must ignore it.
const child = spawn('bun', ['run', 'start', '--remote-debugging-port=0'], { cwd: root, env: { ...process.env, AFTERGLOW_DEV_URL: 'http://127.0.0.1:5173' }, windowsHide: true, detached: true, stdio: ['ignore', log.fd, log.fd] });
let launchError; child.once('error', error => { launchError = error; }); child.unref(); await log.close();
let browser;
try {
  let endpoint;
  for (let i = 0; i < 180; i++) {
    if (launchError) throw launchError;
    const output = await readFile(logPath, 'utf8'); endpoint = output.match(/DevTools listening on (ws:\/\/\S+)/)?.[1];
    if (endpoint) break;
    if (child.exitCode !== null) throw new Error(`bun run start exited ${child.exitCode}: ${output}`);
    await new Promise(resolve => setTimeout(resolve, 500));
  }
  assert.ok(endpoint, 'The freshly built app did not open a debugging endpoint');
  assert.ok((await stat(path.join(root, 'dist/index.html'))).mtimeMs >= started, 'Start did not regenerate dist');
  browser = await chromium.connectOverCDP(endpoint);
  let page = browser.contexts()[0].pages()[0];
  if (!page) page = await browser.contexts()[0].waitForEvent('page');
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  assert.equal(page.url(), pathToFileURL(path.join(root, 'dist/index.html')).href);
  await page.evaluate(() => window.__afterglow.stage.ready);
  assert.equal(await page.locator('#color-mode').inputValue(), 'phrase');
  assert.equal(await page.evaluate(() => window.__afterglow.stage.actions.length), 20);
  await page.locator('#demo-track').selectOption('tNHXDNaNqsU'); await page.locator('#demo').click();
  await page.waitForFunction(() => window.__afterglow.getAnalysis()?.choreography?.length, null, { timeout: 90000 });
  await page.locator('#dance-style').selectOption('club');
  await page.locator('#play').click(); await page.waitForFunction(() => window.__afterglow.audio.time > 1);
  await page.locator('#play').click();
  await page.evaluate(() => window.__afterglow.audio.seek(36));
  await page.bringToFront();
  const report = { command: 'bun run start', url: page.url(), rebuilt: true, ignoredStaleDevUrl: true, moves: 20, song: await page.locator('#track-name').textContent(), keepOpen, launcherPid: child.pid };
  await page.screenshot({ path: path.join(root, 'artifacts/latest-start.png') });
  await writeFile(path.join(root, 'artifacts/start-verification.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report));
  if (!keepOpen) { const session = await browser.newBrowserCDPSession(); await session.send('Browser.close'); }
} catch (error) {
  if (browser) { const session = await browser.newBrowserCDPSession(); await session.send('Browser.close').catch(() => {}); }
  throw error;
} finally { await browser?.close(); }
