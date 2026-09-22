import { _electron as electron } from 'playwright';
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
await mkdir('artifacts/duet', { recursive: true });
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [], checks = [];
try {
  const primary = await app.firstWindow();
  primary.on('pageerror', e => errors.push(e.message));
  await primary.waitForFunction(() => window.__afterglow?.stage?.model);
  await primary.evaluate(() => window.__afterglow.stage.ready);
  await primary.locator('#demo-track').selectOption('tNHXDNaNqsU'); await primary.locator('#demo').click();
  await primary.waitForFunction(() => window.__afterglow.getAnalysis());
  await primary.evaluate(() => window.__afterglow.audio.seek(36));
  await app.evaluate(({ globalShortcut }) => { const original = globalShortcut.register.bind(globalShortcut); globalShortcut.register = (key, callback) => { globalThis.recoverOverlay = callback; return original(key, callback); }; });
  await primary.locator('#overlay-open').click();
  const secondWindow = app.waitForEvent('window');
  await primary.locator('#overlay-add-dancer').click();
  const secondary = await secondWindow;
  secondary.on('pageerror', e => errors.push(e.message));
  await secondary.waitForFunction(() => window.__afterglow?.stage?.characterId === 'arissa' && window.__afterglow.getAnalysis());
  await secondary.waitForFunction(() => window.__afterglow.getTime() === 36);
  assert.equal(await primary.evaluate(() => window.__afterglow.stage.characterId), 'debbie');
  for (const page of [primary, secondary]) {
    assert.equal(await page.evaluate(() => window.__afterglow.stage.actions.length), 20);
    assert.equal(await page.evaluate(() => window.__afterglow.stage.actions.some(a => /booty shake|twerk/i.test(a.getClip().name))), false);
  }
  checks.push('Two different characters load the same analyzed song and the 20-move library without hip shake or twerking');
  const primaryId = await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().find(w => !w.webContents.getURL().includes('dancer=2')).id);
  const bounds = async () => {
    const windows = await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().map(w => ({ id: w.id, bounds: w.getBounds(), top: w.isAlwaysOnTop() })).sort((a, b) => a.id - b.id));
    for (const [i, page] of [primary, secondary].entries()) {
      const frame = (await page.evaluate(() => window.desktop.windowMode())).frame;
      windows[i].bounds = { x: windows[i].bounds.x + frame.x, y: windows[i].bounds.y + frame.y, width: frame.width, height: frame.height };
    }
    return windows;
  };
  const before = await bounds(); assert.ok(before.every(w => w.top));
  const corner = await secondary.locator('.resize-se').boundingBox();
  await secondary.mouse.move(corner.x + 4, corner.y + 4); await secondary.mouse.down(); await secondary.mouse.move(corner.x - 66, corner.y - 46); await secondary.mouse.up();
  const resized = await bounds();
  assert.deepEqual(resized.find(w => w.id === primaryId), before.find(w => w.id === primaryId));
  assert.ok(resized.find(w => w.id !== primaryId).bounds.width < before.find(w => w.id !== primaryId).bounds.width);
  const grip = await secondary.locator('.overlay-grip').boundingBox();
  await secondary.mouse.move(grip.x + 35, grip.y + 12); await secondary.mouse.down();
  await secondary.mouse.move(grip.x + 125, grip.y + 82); await secondary.mouse.up();
  const moved = await bounds();
  assert.deepEqual(moved.find(w => w.id === primaryId), before.find(w => w.id === primaryId));
  assert.equal(moved.find(w => w.id !== primaryId).bounds.x, resized.find(w => w.id !== primaryId).bounds.x + 90);
  assert.equal(moved.find(w => w.id !== primaryId).bounds.y, resized.find(w => w.id !== primaryId).bounds.y + 70);
  checks.push('Dragging and resizing the second dancer frame leaves the first frame unchanged; both native surfaces stay on top');
  await secondary.locator('#overlay-play').click();
  await primary.waitForFunction(() => window.__afterglow.audio.time > 37);
  const drift = [];
  for (let i = 0; i < 8; i++) {
    const source = await primary.evaluate(() => ({ time: window.__afterglow.audio.time, at: performance.timeOrigin + performance.now() }));
    drift.push(await secondary.evaluate(source => Math.abs(window.__afterglow.getTime() - (source.time + (performance.timeOrigin + performance.now() - source.at) / 1000)), source));
  }
  assert.ok(Math.max(...drift) < .12, JSON.stringify(drift));
  const audible = await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().map(w => ({ id: w.id, audible: w.webContents.isCurrentlyAudible() })));
  assert.equal(audible.find(w => w.id !== primaryId).audible, false);
  await secondary.locator('#overlay-play').click();
  await primary.waitForFunction(() => !window.__afterglow.audio.playing);
  const paused = await primary.evaluate(() => window.__afterglow.audio.time);
  await secondary.waitForFunction(time => window.__afterglow.getTime() === time, paused);
  for (const time of [80, 5, 36]) {
    await primary.evaluate(time => window.__afterglow.audio.seek(time), time);
    await secondary.waitForFunction(time => window.__afterglow.getTime() === time, time);
  }
  checks.push('Single audio owner; playback stays synchronized; pause and forward/backward seeks match exactly');
  await secondary.locator('#overlay-character').selectOption('eve-by-j-gonzales');
  await secondary.waitForFunction(() => window.__afterglow.stage.characterId === 'eve-by-j-gonzales');
  assert.equal(await secondary.evaluate(() => window.__afterglow.getTime()), 36);
  assert.equal(await primary.evaluate(() => window.__afterglow.stage.characterId), 'debbie');
  checks.push('Changing the second character preserves song time and the first character');
  for (const page of [primary, secondary]) await page.locator('#overlay-content').selectOption('performer');
  for (const initiator of [secondary, primary]) {
    await initiator.locator('#overlay-clean').click();
    for (const page of [primary, secondary]) {
      await page.waitForFunction(() => document.documentElement.classList.contains('overlay-clean'));
      assert.ok((await page.evaluate(() => window.desktop.windowMode())).clickThrough);
      assert.equal(await page.locator('#overlay-toolbar').isVisible(), false);
    }
    await primary.screenshot({ path: 'artifacts/duet/first-clean.png', omitBackground: true });
    await secondary.screenshot({ path: 'artifacts/duet/second-clean.png', omitBackground: true });
    await app.evaluate(() => globalThis.recoverOverlay());
    for (const page of [primary, secondary]) await page.waitForFunction(() => !document.documentElement.classList.contains('overlay-clean'));
  }
  checks.push('Clean capture from either window hides both toolbars and enables click-through; shared recovery restores both');
  await secondary.locator('#overlay-studio').click();
  assert.equal(await app.evaluate(({ BrowserWindow }, id) => BrowserWindow.getAllWindows().find(w => w.id !== id).isVisible(), primaryId), false);
  await primary.locator('#dance-style').selectOption('street');
  await primary.locator('#demo-track').selectOption('0ociyIXY5cA'); await primary.locator('#demo').click();
  await primary.waitForFunction(() => window.__afterglow.getAnalysis()?.duration > 210);
  const duration = await primary.evaluate(() => window.__afterglow.getAnalysis().duration);
  await secondary.waitForFunction(duration => window.__afterglow.getAnalysis()?.duration === duration && window.__afterglow.stage.settings.danceStyle === 'street', duration);
  await primary.evaluate(() => window.__afterglow.audio.seek(50));
  await secondary.waitForFunction(() => window.__afterglow.getTime() === 50);
  checks.push('Replacing the song and changing dance style also update the second window');
  await primary.locator('#overlay-open').click();
  await secondary.waitForFunction(() => window.__afterglow.stage.overlayMode);
  assert.equal(await secondary.evaluate(() => window.__afterglow.stage.characterId), 'eve-by-j-gonzales');
  await primary.locator('#overlay-remove-dancer').click();
  await primary.waitForFunction(async () => !(await window.desktop.windowMode()).second);
  assert.equal(await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().length), 1);
  checks.push('Studio hides the second window, re-entry restores its character, and Remove closes only that dancer');
  const nextWindow = app.waitForEvent('window'); await primary.locator('#overlay-add-dancer').click(); const addedAgain = await nextWindow;
  await addedAgain.waitForFunction(() => window.__afterglow?.getAnalysis());
  await primary.locator('#overlay-remove-dancer').click();
  assert.deepEqual(errors, []);
  await writeFile('artifacts/duet/verification.json', JSON.stringify({ checks, drift, audible, errors }, null, 2));
  console.log(JSON.stringify({ checks, drift, errors }));
} finally { await app.close(); }
