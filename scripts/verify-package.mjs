import { moveCatalog } from '../src/moves.mjs';
import { _electron as electron } from 'playwright';
import { control, dancerWindow } from './app-windows.mjs';
import { writeFile, stat } from 'node:fs/promises';
import assert from 'node:assert/strict';
import path from 'node:path';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ executablePath: path.resolve(process.env.AFTERGLOW_PACKAGE_PATH || 'release/Afterglow-win32-x64/Afterglow.exe'), args: ['--verify'], env });
const errors = [], output = path.resolve(`artifacts/package-recording-${Date.now()}.webm`);
try {
  const page = await dancerWindow(app);
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  await page.evaluate(() => window.__afterglow.stage.ready);
  assert.equal(await page.evaluate(() => window.__afterglow.stage.characterId), 'spider-man-bnd');
  assert.equal(await control(page, '#performer-name').textContent(), 'Debbie');
  await page.locator('#audio-file').setInputFiles('artifacts/import-test.mp3');
  await page.waitForFunction(() => !window.__afterglow.isLive() && !!window.__afterglow.getAnalysis());
  await app.evaluate(({ dialog }, output) => { dialog.showSaveDialog = async () => ({ canceled: false, filePath: output }); }, output);
  await control(page, '#record-start').click();
  await page.waitForFunction(() => window.__afterglow.getRecording() === 'recording');
  console.log('Packaged default Spider-Man recording started');
  // Reaching the actual track end must finalize and save automatically.
  await page.waitForFunction(() => window.__afterglow.getRecording() === 'inactive', null, { timeout: 30000 });
  await page.waitForFunction(() => /saved|Could not|failed|No frames/.test(document.querySelector('#toast').textContent), null, { timeout: 30000 }).catch(async e => { console.log('Recorder diagnostic', await page.evaluate(() => ({ toast: document.querySelector('#toast').textContent, state: window.__afterglow.getRecording(), time: window.__afterglow.audio.time }))); throw e; });
  const result = await page.evaluate(() => ({ toast: document.querySelector('#toast').textContent, renderer: window.__afterglow.stage.rendererName, character: window.__afterglow.stage.characterId, clips: window.__afterglow.stage.actions.length, duration: window.__afterglow.audio.duration }));
  console.log(result);
  assert.equal(result.toast, 'Performance saved.'); assert.equal(result.character, 'spider-man-bnd'); assert.equal(result.clips, moveCatalog.length); assert.ok((await stat(output)).size > 10000); assert.deepEqual(errors, []);
  await page.screenshot({ path: 'artifacts/packaged-spider-man.png' });
  await writeFile('artifacts/package-verification.json', JSON.stringify({ ...result, output, errors }, null, 2));
} finally { await app.close(); }
