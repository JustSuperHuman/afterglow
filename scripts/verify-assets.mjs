import { _electron as electron } from 'playwright';
import { addDancer, control, dancerWindow, loadSong, openSettings, setView } from './app-windows.mjs';
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { assetManifest } from './asset-manifest.mjs';
import { moveCatalog } from '../src/moves.mjs';
import path from 'node:path';

await mkdir('artifacts', { recursive: true });
const minimal = process.argv.includes('--minimal');
const assets = assetManifest(path.resolve('assets/public'));
if (minimal) {
  assert.deepEqual(assets.models, ['chibi-dance.glb']);
  assert.deepEqual(assets.audio, ['0ociyIXY5cA.m4a']);
}
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE; delete env.AFTERGLOW_DEV_URL;
const executablePath = process.env.AFTERGLOW_PACKAGE_PATH;
const app = await electron.launch(executablePath ? { executablePath: path.resolve(executablePath), args: ['--verify'], env, timeout: 60000 } : { args: ['.', '--verify'], env, timeout: 60000 });
const errors = [], failed = [];
try {
  const page = await dancerWindow(app);
  page.on('pageerror', error => errors.push(error.message));
  page.on('requestfailed', request => failed.push(request.url()));
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 120000 });
  await page.evaluate(() => window.__afterglow.stage.ready);
  const initial = await page.evaluate(() => ({ character: window.__afterglow.stage.characterId, clips: window.__afterglow.stage.actions.length }));
  assert.equal(initial.clips, moveCatalog.length);
  assert.equal(initial.character, minimal ? 'chibi-idle' : 'spider-man-bnd');
  assert.equal(await control(page, '[data-character]').count(), minimal ? 1 : assets.models.length);
  const settings = await openSettings(app, page, 'dancer');
  for (const shelf of ['installed', 'discover', 'pending']) {
    await settings.locator(`[data-shelf="${shelf}"]`).first().click();
    await settings.locator('#cast img').evaluateAll(images => Promise.all(images.map(image => image.decode())));
  }
  await loadSong(page, '0ociyIXY5cA');
  await page.waitForFunction(() => !window.__afterglow.isLive() && !!window.__afterglow.getAnalysis(), null, { timeout: 120000 });
  await control(page, '#play').click();
  await page.waitForFunction(() => window.__afterglow.audio.time > 1);
  await control(page, '#play').click();
  const pose = await page.evaluate(() => {
    const { stage, audio, getAnalysis, sampleAt } = window.__afterglow;
    const snap = time => { audio.seek(time); stage.render(time, sampleAt(getAnalysis(), time)); return [...stage.rig.values()].flatMap(bone => bone.node.quaternion.toArray()); };
    const first = snap(70); snap(3); const again = snap(70);
    return { finite: first.every(Number.isFinite), seekError: Math.max(...first.map((value, i) => Math.abs(value - again[i]))), duration: audio.duration };
  });
  assert.ok(pose.finite); assert.ok(pose.seekError < 1e-5); assert.ok(pose.duration > 200);
  if (minimal) {
    await setView(page, 'desktop');
    const secondary = await addDancer(app, page);
    secondary.on('pageerror', error => errors.push(error.message));
    secondary.on('requestfailed', request => failed.push(request.url()));
    await secondary.waitForFunction(() => window.__afterglow?.stage?.model && window.__afterglow.getAnalysis(), null, { timeout: 60000 });
    assert.equal(await secondary.evaluate(() => window.__afterglow.stage.characterId), 'chibi-idle');
    assert.equal(await secondary.evaluate(() => window.__afterglow.stage.actions.length), moveCatalog.length);
  }
  // Saved selections from a full installation must recover on the minimal clone.
  if (minimal) {
    await page.evaluate(() => localStorage.setItem('afterglow.preferences.v1.character', '"spider-man-bnd"'));
    await page.reload();
    await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
    assert.equal(await page.evaluate(() => window.__afterglow.stage.characterId), 'chibi-idle');
  }
  assert.deepEqual(errors, []); assert.deepEqual(failed, []);
  await page.screenshot({ path: 'artifacts/asset-layout.png' });
  const result = { minimal, executablePath, assets, initial, pose, errors, failed };
  await writeFile('artifacts/asset-layout.json', JSON.stringify(result, null, 2));
  console.log(JSON.stringify(result));
} finally { await app.close(); }
