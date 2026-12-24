import { _electron as electron } from 'playwright';
import { addDancer, control, dancerWindow, loadSong, setView } from './app-windows.mjs';
import assert from 'node:assert/strict';
import { moveCatalog } from '../src/moves.mjs';
import { mkdir, writeFile } from 'node:fs/promises';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
await mkdir('artifacts/duet', { recursive: true });
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [], checks = [];
try {
  const primary = await dancerWindow(app);
  primary.on('pageerror', e => errors.push(e.message));
  await primary.waitForFunction(() => window.__afterglow?.stage?.model);
  await primary.evaluate(() => window.__afterglow.stage.ready);
  await loadSong(primary, 'tNHXDNaNqsU');
  await primary.waitForFunction(() => window.__afterglow.getAnalysis() && !window.__afterglow.isLive());
  const lead = await primary.evaluate(() => window.__afterglow.stage.characterId);
  await primary.evaluate(() => window.__afterglow.audio.seek(36));
  await app.evaluate(({ globalShortcut }) => { const original = globalShortcut.register.bind(globalShortcut); globalShortcut.register = (key, callback) => { globalThis.recoverOverlay = callback; return original(key, callback); }; });
  await setView(primary, 'desktop');
  const secondary = await addDancer(app, primary, 'leon');
  secondary.on('pageerror', e => errors.push(e.message));
  await secondary.waitForFunction(() => window.__afterglow?.stage?.model && window.__afterglow.getAnalysis());
  await secondary.waitForFunction(() => window.__afterglow.getTime() === 36);
  assert.equal(await primary.evaluate(() => window.__afterglow.stage.characterId), lead);
  for (const page of [primary, secondary]) {
    assert.equal(await page.evaluate(() => window.__afterglow.stage.actions.length), moveCatalog.length);
    assert.equal(await page.evaluate(() => window.__afterglow.stage.actions.some(a => /booty shake|twerk/i.test(a.getClip().name))), false);
  }
  checks.push('Two different characters load the same analyzed song and the whole move library without hip shake or twerking');
  const primaryId = await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().find(w => !/controls=1|dancer=2|about:blank/.test(w.webContents.getURL())).id);
  const bounds = async () => {
    const windows = await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().filter(w => !w.webContents.getURL().includes('controls=1')).map(w => ({ id: w.id, bounds: w.getBounds(), top: w.isAlwaysOnTop() })).sort((a, b) => a.id - b.id));
    for (const [i, page] of [primary, secondary].entries()) {
      const frame = (await page.evaluate(() => window.desktop.windowMode())).frame;
      windows[i].bounds = { x: windows[i].bounds.x + frame.x, y: windows[i].bounds.y + frame.y, width: frame.width, height: frame.height };
    }
    return windows;
  };
  const before = await bounds(); assert.ok(before.every(w => w.top));
  const corner = await secondary.locator('.edge-se').boundingBox();
  await secondary.mouse.move(corner.x + 11, corner.y + 11); await secondary.mouse.down(); await secondary.mouse.move(corner.x - 66, corner.y - 46); await secondary.mouse.up();
  const resized = await bounds();
  assert.deepEqual(resized.find(w => w.id === primaryId), before.find(w => w.id === primaryId));
  assert.ok(resized.find(w => w.id !== primaryId).bounds.width < before.find(w => w.id !== primaryId).bounds.width);
  await secondary.evaluate(() => { window.desktop.resizeStart('move', { x: 0, y: 0 }); window.desktop.resizeMove({ x: 90, y: 70 }); window.desktop.resizeEnd(); });
  await secondary.waitForTimeout(150);
  const moved = await bounds();
  assert.deepEqual(moved.find(w => w.id === primaryId), before.find(w => w.id === primaryId));
  assert.equal(moved.find(w => w.id !== primaryId).bounds.x, resized.find(w => w.id !== primaryId).bounds.x + 90);
  assert.equal(moved.find(w => w.id !== primaryId).bounds.y, resized.find(w => w.id !== primaryId).bounds.y + 70);
  checks.push('Dragging and resizing the second dancer frame leaves the first frame unchanged; both native surfaces stay on top');
  await control(primary, '#play').click();
  await primary.waitForFunction(() => window.__afterglow.audio.time > 37);
  const drift = [];
  for (let i = 0; i < 8; i++) {
    const source = await primary.evaluate(() => ({ time: window.__afterglow.audio.time, at: performance.timeOrigin + performance.now() }));
    drift.push(await secondary.evaluate(source => Math.abs(window.__afterglow.getTime() - (source.time + (performance.timeOrigin + performance.now() - source.at) / 1000)), source));
  }
  assert.ok(Math.max(...drift) < .12, JSON.stringify(drift));
  const audible = await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().map(w => ({ id: w.id, audible: w.webContents.isCurrentlyAudible() })));
  assert.equal(audible.find(w => w.id !== primaryId).audible, false);
  await control(primary, '#play').click();
  await primary.waitForFunction(() => !window.__afterglow.audio.playing);
  const paused = await primary.evaluate(() => window.__afterglow.audio.time);
  await secondary.waitForFunction(time => window.__afterglow.getTime() === time, paused);
  for (const time of [80, 5, 36]) {
    await primary.evaluate(time => window.__afterglow.audio.seek(time), time);
    await secondary.waitForFunction(time => window.__afterglow.getTime() === time, time);
  }
  checks.push('Single audio owner; playback stays synchronized; pause and forward/backward seeks match exactly');
  await control(primary, '#second-character').selectOption('vixen');
  await secondary.waitForFunction(() => window.__afterglow.stage.characterId === 'vixen');
  assert.equal(await secondary.evaluate(() => window.__afterglow.getTime()), 36);
  assert.equal(await primary.evaluate(() => window.__afterglow.stage.characterId), lead);
  checks.push('Changing the second character preserves song time and the first character');
  await control(primary, '#overlay-content').selectOption('performer');
  for (const lock of [() => secondary.evaluate(() => window.desktop.lockDancer(true)), () => control(primary, '#lock-dancer').check()]) {
    await lock();
    for (const page of [primary, secondary]) {
      await page.waitForFunction(() => document.documentElement.classList.contains('dancer-locked'));
      assert.ok((await page.evaluate(() => window.desktop.windowMode())).clickThrough);
      assert.equal(await page.locator('#dancer-frame').isVisible(), false);
    }
    await primary.screenshot({ path: 'artifacts/duet/first-clean.png', omitBackground: true });
    await secondary.screenshot({ path: 'artifacts/duet/second-clean.png', omitBackground: true });
    await app.evaluate(() => globalThis.recoverOverlay());
    for (const page of [primary, secondary]) await page.waitForFunction(() => !document.documentElement.classList.contains('dancer-locked'));
  }
  checks.push('Locking from either window hides both frames and lets clicks through; the shortcut unlocks both');
  await setView(primary, 'stage');
  assert.equal(await app.evaluate(({ BrowserWindow }, id) => BrowserWindow.getAllWindows().find(w => w.webContents.getURL().includes('dancer=2')).isVisible(), primaryId), false);
 await control(primary, '[data-style="krump"]').click();
  await loadSong(primary, '0ociyIXY5cA');
  await primary.waitForFunction(() => window.__afterglow.getAnalysis()?.duration > 210);
  const duration = await primary.evaluate(() => window.__afterglow.getAnalysis().duration);
  await secondary.waitForFunction(duration => window.__afterglow.getAnalysis()?.duration === duration && window.__afterglow.stage.settings.danceStyle === 'krump', duration);
  await primary.evaluate(() => window.__afterglow.audio.seek(50));
  await secondary.waitForFunction(() => window.__afterglow.getTime() === 50);
  checks.push('Replacing the song and changing dance style also update the second window');
  await setView(primary, 'desktop');
  await secondary.waitForFunction(() => window.__afterglow.stage.overlayMode);
  assert.equal(await secondary.evaluate(() => window.__afterglow.stage.characterId), 'vixen');
  await control(primary, '#second-dancer').uncheck();
  await primary.waitForFunction(async () => !(await window.desktop.windowMode()).second);
  assert.equal(await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().filter(w => w.webContents.getURL().includes('dancer=2')).length), 0);
  checks.push('Studio hides the second window, re-entry restores its character, and Remove closes only that dancer');
  const addedAgain = await addDancer(app, primary);
  assert.equal(await addedAgain.evaluate(() => window.__afterglow.stage.characterId), 'vixen');
  await addedAgain.waitForFunction(() => window.__afterglow?.getAnalysis());
  await control(primary, '#second-dancer').uncheck();
  assert.deepEqual(errors, []);
  await writeFile('artifacts/duet/verification.json', JSON.stringify({ checks, drift, audible, errors }, null, 2));
  console.log(JSON.stringify({ checks, drift, errors }));
} finally { await app.close(); }
