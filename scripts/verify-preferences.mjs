// Everything chosen is there again after a full restart, and nothing broken in storage can stop the app.
import assert from 'node:assert/strict';
import { mkdtemp, readFile, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { addDancer, control, findWindow, openApp, openSettings, setView } from './app-windows.mjs';

const profile = await mkdtemp(path.join(tmpdir(), 'afterglow-persistence-')), errors = [], checks = [];
let app, page; const launch = async () => { ({ app, page } = await openApp({ view: null, errors, profile })); };
const values = { intensity: '43', bloom: '112', effects: '27', environment: '5', 'color-mode': 'spectrum', 'color-pace': '1.15', camera: 'locked', quality: 'balanced', lookahead: '16', 'dance-pace': 'half', fluidity: '61', complexity: '37', 'joint-sync': '21', volume: '39', 'model-lighting': '130', 'overlay-content': 'soft' };
const state = () => page.evaluate(ids => { const { stage, control } = window.__afterglow, s = stage.settings; return { character: stage.characterId, settings: s, controls: Object.fromEntries(ids.map(id => [id, control(`#${id}`).value])), loop: control('#loop').getAttribute('aria-pressed'), trails: stage.overlayHandTrails, soft: stage.overlaySoftExplosions, second: control('#second-character').value }; }, Object.keys(values));
const bounds = match => app.evaluate(({ BrowserWindow }, match) => BrowserWindow.getAllWindows().find(w => match === 'dancer' ? !/controls=1|dancer=2|about:blank/.test(w.webContents.getURL()) : w.getTitle() === match).getBounds(), match);
try {
  await launch(); assert.equal(await page.evaluate(() => window.__afterglow.stage.characterId), 'spider-man-bnd'); assert.equal((await page.evaluate(() => window.desktop.windowMode())).enabled, true);
  checks.push('A clean profile starts with Spider-Man on the desktop');
  for (const [id, value] of Object.entries(values)) await control(page, `#${id}`).selectOption(value);
  await control(page, '[data-style="krump"]').click(); await control(page, '[data-palette="candy"]').click(); await control(page, '#loop').click(); await control(page, '#layer-foreground').uncheck(); await control(page, '#moment-ripples').uncheck(); await control(page, '#overlay-hand-trails').uncheck();
  await control(page, '[data-character="mario"]').click(); await page.waitForFunction(() => window.__afterglow.stage.characterId === 'mario', null, { timeout: 25000 });
  await page.locator('#audio-file').setInputFiles('artifacts/import-test.mp3'); await page.waitForFunction(() => window.__afterglow.getAnalysis() && !window.__afterglow.isLive() && window.__afterglow.audio.playing, null, { timeout: 25000 }); await page.evaluate(() => window.__afterglow.audio.pause());
  await control(page, '#bpm').fill('133'); await control(page, '#offset').fill('0.12'); await control(page, '#apply-timing').click(); assert.equal(await page.evaluate(() => window.__afterglow.getAnalysis().bpm), 133);
  await setView(page, 'stage'); await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().find(w => !/controls=1|dancer=2|about:blank/.test(w.webContents.getURL())).setBounds({ x: 70, y: 60, width: 1200, height: 850 })); await page.waitForTimeout(150);
  const stageBounds = await bounds('dancer'); await setView(page, 'desktop'); const second = await addDancer(app, page, 'grace'); second.on('pageerror', e => errors.push(e.message));
  await control(page, '#second-stagger').check(); await page.evaluate(() => { window.desktop.resizeStart('se', { x: 0, y: 0 }); window.desktop.resizeMove({ x: -35, y: 25 }); window.desktop.resizeEnd(); }); await second.evaluate(() => { window.desktop.resizeStart('se', { x: 0, y: 0 }); window.desktop.resizeMove({ x: -35, y: 45 }); window.desktop.resizeEnd(); });
  await openSettings(app, page, 'effects'); await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().find(w => w.getTitle() === 'Afterglow Settings').setBounds({ x: 140, y: 120, width: 940, height: 620 })); await page.waitForTimeout(150);
  const settingsBounds = await bounds('Afterglow Settings'); await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().find(w => w.getTitle() === 'Afterglow Settings').close());
  const controls = await findWindow(app, 'controls'); await controls.evaluate(() => window.desktop.controllerCommand({ action: 'volume', value: 24 })); await page.waitForFunction(() => window.__afterglow.control('#volume').value === '24');
  await control(page, '#lock-dancer').check(); await page.waitForTimeout(200);
  const expected = await state(), mode = await page.evaluate(() => window.desktop.windowMode()), secondMode = await second.evaluate(() => window.desktop.windowMode()); await app.close(); app = undefined;
  const native = JSON.parse(await readFile(path.join(profile, 'preferences-v1.json'), 'utf8')); assert.equal(native.windows.view, 'desktop'); assert.equal(native.windows.second, true); assert.equal(native.windows.controls, false);

  await launch(); await page.waitForFunction(() => window.__afterglow.stage.characterId === 'mario', null, { timeout: 25000 }); assert.deepEqual(await state(), expected);
  assert.ok(Math.abs(await page.evaluate(() => window.__afterglow.audio.gain.gain.value) - .24) < .001);
  const restored = await page.evaluate(() => window.desktop.windowMode()); for (const key of ['enabled', 'controls', 'second', 'staggerEffects', 'frame']) assert.deepEqual(restored[key], mode[key], key);
  assert.equal(await control(page, '#lock-dancer').isChecked(), true); const other = await findWindow(app, 'second'); await other.waitForFunction(() => window.__afterglow.stage.characterId === 'grace' && window.__afterglow.stage.overlaySoftExplosions && !window.__afterglow.stage.overlayHandTrails, null, { timeout: 25000 });
  assert.deepEqual((await other.evaluate(() => window.desktop.windowMode())).frame, secondMode.frame); await openSettings(app, page); assert.deepEqual(await bounds('Afterglow Settings'), settingsBounds);
  checks.push('Every setting, both dancers, their places, the lock, volume, repeat and the settings window survive a full restart');

  await page.evaluate(() => window.desktop.lockDancer(false)); await setView(page, 'stage'); assert.deepEqual(await bounds('dancer'), stageBounds);
  const bytes = await readFile('artifacts/import-test.mp3'); await page.locator('#audio-file').setInputFiles({ name: 'renamed-track.mp3', mimeType: 'audio/mpeg', buffer: bytes }); await page.waitForFunction(() => window.__afterglow.getAnalysis() && !window.__afterglow.isLive(), null, { timeout: 25000 });
  assert.deepEqual(await page.evaluate(() => { const a = window.__afterglow.getAnalysis(); return [a.bpm, a.offset]; }), [133, .12]);
  checks.push('Timing fixed by hand comes back with the song even after renaming it, and the stage keeps its own size');

  await page.evaluate(() => { const set = (key, value) => localStorage.setItem(`afterglow.preferences.v1.${key}`, value); set('studio.quality', '"invalid"'); set('studio.intensity', '"99999"'); set('character', '"missing"'); set('palette', 'broken-json'); set('controls.place', '{"dock":"moon","u":"x"}'); set('secondCharacter', '42'); });
  await page.reload(); await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 25000 }); const safe = await page.evaluate(() => ({ character: window.__afterglow.stage.characterId, quality: window.__afterglow.stage.settings.quality, intensity: window.__afterglow.stage.settings.intensity, palette: window.__afterglow.stage.settings.palette }));
  assert.equal(safe.character, 'spider-man-bnd'); assert.equal(safe.quality, 'auto'); assert.ok(safe.intensity >= 0 && safe.intensity <= 1); assert.ok(typeof safe.palette === 'string');
  const panel = await findWindow(app, 'controls'); await panel.reload(); await panel.waitForFunction(() => window.__controls && document.querySelector('.hud')?.hasAttribute('data-ready')); const rect = await panel.evaluate(() => ({ ...window.__controls.rect(), w: innerWidth, h: innerHeight })); assert.ok(rect.x >= 0 && rect.y >= 0 && rect.x + rect.width <= rect.w && rect.y + rect.height <= rect.h, JSON.stringify(rect));
  checks.push('Damaged, out-of-range and removed choices fall back safely, and the controls always land on screen');
  assert.deepEqual(errors, []); await writeFile('artifacts/preferences-verification.json', JSON.stringify({ checks, errors, expected, native }, null, 2)); console.log(JSON.stringify({ checks, errors }, null, 2));
} finally { if (app) await app.close(); }
