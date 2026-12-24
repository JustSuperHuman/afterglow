// Changing either desktop dancer while music plays: models, names, saved choices, slow and failed loads.
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { addDancer, control, findWindow, loadSong, openApp, openSettings, setView } from './app-windows.mjs';

await mkdir('artifacts/overlay-characters', { recursive: true });
const errors = [], checks = [], { app, page: first } = await openApp({ view: null, errors });
const current = page => page.evaluate(() => window.__afterglow.stage.characterId), is = (page, id) => page.waitForFunction(id => window.__afterglow.stage.characterId === id, id, { timeout: 25000 });
const pick = async id => { await control(first, `[data-character="${id}"]`).click(); await is(first, id); await first.waitForFunction(() => !window.__afterglow.settings.root.querySelector('[data-character]:disabled')); };
try {
  await first.waitForFunction(() => window.__afterglow.live.running, null, { timeout: 25000 });
  const controls = await findWindow(app, 'controls'), captured = await first.evaluate(() => window.__afterglow.live.analyzer.total);
  await openSettings(app, first, 'dancer'); await pick('grace');
  assert.ok(await first.evaluate(total => window.__afterglow.live.running && window.__afterglow.live.analyzer.total > total, captured));
  assert.equal(await control(first, '#performer-name').textContent(), 'Grace'); assert.equal(await first.evaluate(() => JSON.parse(localStorage.getItem('afterglow.preferences.v1.character'))), 'grace');
  await controls.waitForFunction(() => /^Grace/.test(document.querySelector('#hud-dancer').title) && document.querySelector('#hud-dancer img').src.includes('grace'));
  checks.push('The gallery changes the desktop dancer, their name, the controls and the saved choice while listening goes on');

  const second = await addDancer(app, first, 'leon'); second.on('pageerror', e => errors.push(e.message)); assert.equal(await current(first), 'grace');
  await pick('spider-man-bnd'); assert.equal(await current(second), 'leon');
  await control(first, '#second-character').selectOption('vixen'); await is(second, 'vixen'); assert.equal(await current(first), 'spider-man-bnd');
  checks.push('Each dancer is chosen on their own');

  // An older, slower request must not replace a newer choice, and a failure keeps the dancer who works.
  await first.evaluate(() => { const s = window.__afterglow.stage; window.__load = s.loadCharacter.bind(s); s.loadCharacter = async () => { throw new Error('Test load failure'); }; });
  await control(first, '[data-character="grace"]').click(); await first.waitForFunction(() => /Test load failure/.test(window.__afterglow.control('#character-feedback').textContent));
  assert.equal(await current(first), 'spider-man-bnd'); assert.equal(await control(first, '#performer-name').textContent(), 'Spider-Man'); await first.evaluate(() => { window.__afterglow.stage.loadCharacter = window.__load; });
  await second.evaluate(() => { const { models } = window.__afterglow.stage, take = models.take.bind(models); models.take = async file => { if (/grace/.test(file)) await new Promise(resolve => setTimeout(resolve, 900)); return take(file); }; });
  await control(first, '#second-character').selectOption('grace'); await second.waitForTimeout(150); await control(first, '#second-character').selectOption('aj'); await is(second, 'aj'); await second.waitForTimeout(1800); assert.equal(await current(second), 'aj');
  checks.push('A failed load keeps the dancer who works, and a late one never replaces a newer choice');

  await loadSong(first); await first.evaluate(() => window.__afterglow.audio.seek(12)); await pick('grace'); assert.equal(await first.evaluate(() => window.__afterglow.audio.time), 12);
  await control(first, '#play').click(); await first.waitForFunction(() => window.__afterglow.audio.time > 12.1); await pick('aj'); assert.ok(await first.evaluate(() => window.__afterglow.audio.playing && window.__afterglow.audio.time > 12.1)); await control(first, '#play').click();
  await setView(first, 'stage'); assert.equal(await current(first), 'aj'); await setView(first, 'desktop'); await first.screenshot({ path: 'artifacts/overlay-characters/primary.png', omitBackground: true });
  checks.push('Paused and playing positions, and the move between desktop and stage, survive a new dancer');

  await control(first, '#second-dancer').uncheck(); await first.waitForFunction(async () => !(await window.desktop.windowMode()).second);
  const again = await addDancer(app, first); again.on('pageerror', e => errors.push(e.message)); await is(again, 'aj');
  await first.reload(); await first.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 25000 }); assert.equal(await current(first), 'aj'); assert.equal(await control(first, '#second-character').inputValue(), 'aj');
  checks.push('Both choices come back after a reload and when the second dancer returns');

  await first.locator('#model-file').setInputFiles('assets/public/models/chibi-dance.glb'); await is(first, ''); assert.equal(await control(first, '#performer-name').textContent(), 'chibi-dance');
  await pick('spider-man-bnd'); assert.equal(await control(first, '#performer-name').textContent(), 'Spider-Man');
  checks.push('A character of your own takes the stage under its own name and can be swapped back');
  assert.deepEqual(errors, []); await writeFile('artifacts/overlay-characters/verification.json', JSON.stringify({ checks, errors }, null, 2)); console.log(JSON.stringify({ checks, errors }, null, 2));
} finally { await app.close(); }
