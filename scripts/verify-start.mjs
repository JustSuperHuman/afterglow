import { spawn } from 'node:child_process';
import { open, readFile, stat, writeFile, mkdir } from 'node:fs/promises';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { control, findWindow, loadSong } from './app-windows.mjs';
import { moveCatalog } from '../src/moves.mjs';

const root = fileURLToPath(new URL('../', import.meta.url)), keepOpen = process.argv.includes('--keep-open');
await mkdir(path.join(root, 'artifacts'), { recursive: true });
const logPath = path.join(root, 'artifacts/start-verification.log'), log = await open(logPath, 'w'), started = Date.now();
// Deliberately inherit a stale development override: start must ignore it.
// --verify gives this run its own profile, so it never saves over the user's settings.
const child = spawn('bun', ['run', 'start', '--verify', '--remote-debugging-port=0'], { cwd: root, env: { ...process.env, AFTERGLOW_DEV_URL: 'http://127.0.0.1:5173' }, windowsHide: true, detached: true, stdio: ['ignore', log.fd, log.fd] });
let launchError; child.once('error', error => { launchError = error; }); child.unref(); await log.close();
let browser;
// The answer to Browser.close may never come: the app is gone by then.
const closeApp = () => Promise.race([browser.newBrowserCDPSession().then(session => session.send('Browser.close')).catch(() => {}), new Promise(resolve => setTimeout(resolve, 5000))]);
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
  const page = await findWindow({ windows: () => browser.contexts()[0].pages() }, 'dancer');
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  assert.equal(page.url(), pathToFileURL(path.join(root, 'dist/index.html')).href);
  await page.evaluate(() => window.__afterglow.stage.ready);
  assert.equal(await control(page, '#color-mode').inputValue(), 'phrase');
  assert.equal(await page.evaluate(() => window.__afterglow.stage.actions.length), moveCatalog.length);
  await loadSong(page, 'tNHXDNaNqsU');
  await page.waitForFunction(() => !window.__afterglow.isLive() && window.__afterglow.getAnalysis()?.choreography?.length, null, { timeout: 90000 });
 await control(page, '[data-style="jumpstyle"]').click();
  await control(page, '#play').click(); await page.waitForFunction(() => window.__afterglow.audio.time > 1);
  await control(page, '#play').click();
  await page.evaluate(() => window.__afterglow.audio.seek(36));
  await page.bringToFront();
  const report = { command: 'bun run start', url: page.url(), rebuilt: true, ignoredStaleDevUrl: true, moves: moveCatalog.length, song: await control(page, '#track-name').textContent(), keepOpen, launcherPid: child.pid };
  await page.screenshot({ path: path.join(root, 'artifacts/latest-start.png') });
  await writeFile(path.join(root, 'artifacts/start-verification.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report));
  if (!keepOpen) await closeApp();
} catch (error) {
  console.error(error); // Closing the app can hang, and must not hide why.
  if (browser) await closeApp();
  throw error;
} finally { await Promise.race([browser?.close(), new Promise(resolve => setTimeout(resolve, 5000))]); }
