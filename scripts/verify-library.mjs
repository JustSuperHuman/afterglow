// The settings window: every page, the dancer gallery, real clicks, and every size it can take.
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { findWindow, loadSong, openApp, openSettings } from './app-windows.mjs';

await mkdir('artifacts/settings', { recursive: true });
const errors = [], checks = [], { app, page } = await openApp({ errors });
try {
  await page.evaluate(() => localStorage.removeItem('afterglow.cast.favorites'));
  let settings = await openSettings(app, page, 'music'); settings.on('pageerror', error => errors.push(error.message));
  const panes = await settings.locator('.side-list [data-pane]').evaluateAll(tabs => tabs.map(tab => tab.dataset.pane));
  assert.equal(panes.length, 8);
  await settings.locator('#tab-music').focus();
  for (const [i, pane] of panes.entries()) {
    assert.equal(await settings.locator('.pane:visible').count(), 1); assert.ok(await settings.locator(`#pane-${pane}`).isVisible());
    assert.equal(await settings.locator(`#tab-${pane}`).getAttribute('aria-selected'), 'true'); assert.equal(await settings.evaluate(() => document.activeElement.id), `tab-${pane}`);
    if (i < panes.length - 1) await settings.keyboard.press('ArrowDown');
  }
  await settings.keyboard.press('Home'); assert.ok(await settings.locator('#pane-music').isVisible());
  const unnamed = await settings.evaluate(() => [...document.querySelectorAll('button,input,select')].filter(el => !(el.getAttribute('aria-label') || el.labels?.length || el.getAttribute('aria-labelledby') || el.title || el.textContent.trim())).map(el => el.outerHTML.slice(0, 120)));
  assert.deepEqual(unnamed, []);
  checks.push('Eight pages open one at a time by mouse and by arrow keys, and every control has a name');

  await settings.locator('#tab-dancer').click(); await settings.locator('#shelf-installed').click();
  const installed = await settings.locator('[data-character]').count(); assert.ok(installed > 0);
  await settings.locator('#cast-search').fill('Robin'); assert.equal(await settings.locator('[data-character]').count(), 1);
  assert.ok(await settings.locator('[data-character="robin-teen-titans"] img').evaluate(image => image.decode().then(() => image.naturalWidth > 0)));
  await settings.locator('[data-character="robin-teen-titans"]').click(); await page.waitForFunction(() => window.__afterglow.stage.characterId === 'robin-teen-titans', null, { timeout: 60000 });
  await settings.waitForFunction(() => document.querySelector('#performer-name').textContent === 'Robin');
  await settings.locator('#cast-search').fill('Resident Evil'); assert.equal(await settings.locator('[data-character]').count(), 2);
  await settings.locator('#cast-search').fill('not-a-character-729'); assert.equal(await settings.locator('[data-character]').count(), 0);
  await settings.locator('#cast-reset').click(); assert.equal(await settings.locator('[data-character]').count(), installed);
  await settings.locator('.cast-card:has([data-character="debbie"])').hover(); await settings.locator('[data-favorite="debbie"]').click();
  assert.equal(await settings.locator('[data-favorite="debbie"]').getAttribute('aria-pressed'), 'true');
  await settings.locator('#cast-favorites').click(); assert.equal(await settings.locator('[data-character]').count(), 1); await settings.locator('#cast-favorites').click();
  checks.push('Search covers names and franchises, an empty result clears in one click, and favorites filter');

  // Changing dancer never touches the song.
  await loadSong(page); await page.evaluate(() => window.__afterglow.audio.seek(3));
  await settings.locator('[data-character="aj"]').click(); await page.waitForFunction(() => window.__afterglow.stage.characterId === 'aj', null, { timeout: 60000 });
  assert.equal(await page.evaluate(() => window.__afterglow.audio.time), 3);
  await settings.waitForFunction(() => document.querySelector('.cast-card[data-on] [data-character]')?.dataset.character === 'aj' && !document.querySelector('[data-character="aj"]').disabled);
  await page.evaluate(() => { const stage = window.__afterglow.stage; window.originalLoad = stage.loadCharacter; stage.loadCharacter = async () => { throw new Error('Test model unavailable.'); }; });
  await settings.locator('[data-character="robin-teen-titans"]').click(); await settings.waitForFunction(() => document.querySelector('#character-feedback').textContent.includes('Test model unavailable'));
  assert.equal(await page.evaluate(() => window.__afterglow.stage.characterId), 'aj');
  await page.evaluate(() => { const stage = window.__afterglow.stage; stage.loadCharacter = () => new Promise(resolve => { window.finishLoad = () => resolve(false); }); });
  await settings.locator('[data-character="robin-teen-titans"]').click(); await settings.locator('#shelf-discover').click();
  await page.evaluate(async () => { window.finishLoad(); await new Promise(resolve => setTimeout(resolve, 0)); window.__afterglow.stage.loadCharacter = window.originalLoad; });
  assert.equal(await settings.locator('#shelf-discover').getAttribute('aria-selected'), 'true');
  checks.push('A new dancer keeps the song position; a failed or late load says so and keeps the dancer who works');

  await settings.locator('[data-inspect="discover-spider-man"]').click(); assert.equal(await settings.locator('[data-character]').count(), 0);
  assert.deepEqual(await settings.locator('#cast img').evaluateAll(images => Promise.all(images.map(image => image.decode().then(() => '', () => image.src)))).then(list => list.filter(Boolean)), []);
  await app.evaluate(({ shell }) => { globalThis.opened = []; shell.openExternal = async url => { globalThis.opened.push(url); }; });
  await settings.locator('#cast-detail [data-source]').click(); await settings.waitForTimeout(100);
  assert.deepEqual(await app.evaluate(() => globalThis.opened), ['https://lowresjpg.gumroad.com/l/sm2004']);
  assert.ok(await page.evaluate(() => window.desktop.openSource('https://lowresjpg.gumroad.com.evil.invalid/l/sm2004').then(() => false, () => true)));
  await settings.locator('#shelf-discover').press('ArrowRight'); assert.equal(await settings.locator('[data-inspect]').count(), 3);
  checks.push('Dancers that still need work stay on their own shelves, and creator links pass the allowlist');

  // Files are picked from this window, by a real click.
  await settings.locator('#tab-music').click();
  const chooser = Promise.any([page, settings].map(target => target.waitForEvent('filechooser', { timeout: 8000 })));
  await settings.locator('#import').click(); const picked = await chooser; await picked.setFiles('artifacts/import-test.mp3');
  await page.waitForFunction(() => window.__afterglow.getAnalysis()?.duration < 10 && window.__afterglow.audio.playing, null, { timeout: 60000 }); await page.evaluate(() => window.__afterglow.audio.pause());
  checks.push('Add a song opens the file picker, and the song plays as soon as it is ready');

  const native = visible => app.evaluate(({ BrowserWindow }) => { const w = BrowserWindow.getAllWindows().find(w => w.getTitle() === 'Afterglow Settings'); return { visible: w?.isVisible(), bounds: w?.getBounds() }; });
  await settings.locator('#tab-music').focus(); await settings.keyboard.press('Escape'); await settings.waitForTimeout(150); assert.equal((await native()).visible, false);
  settings = await openSettings(app, page, 'look'); assert.equal((await native()).visible, true);
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().find(w => w.getTitle() === 'Afterglow Settings').close()); await page.waitForTimeout(150);
  assert.equal((await native()).visible, false); assert.ok(await page.evaluate(() => window.__afterglow.stage.model.visible !== false));
  settings = await openSettings(app, page, 'look'); await settings.locator('[data-palette="lagoon"]').click(); assert.equal(await page.evaluate(() => window.__afterglow.stage.settings.palette), 'lagoon');
  checks.push('Escape and the close button only put settings away; reopening brings the same live controls back');

  for (const [width, height] of [[720, 480], [880, 680], [1300, 900]]) {
    await app.evaluate(({ BrowserWindow }, size) => BrowserWindow.getAllWindows().find(w => w.getTitle() === 'Afterglow Settings').setSize(...size), [width, height]);
    for (const pane of panes) {
      await settings.locator(`#tab-${pane}`).click(); await settings.evaluate(() => { document.querySelectorAll('.pane:not([hidden]) details').forEach(d => { d.open = true; }); }); await settings.waitForTimeout(60);
      const problems = await settings.evaluate(() => { const scroll = document.querySelector('.scroll'), box = scroll.getBoundingClientRect(); return { sideways: scroll.scrollWidth - scroll.clientWidth, page: document.documentElement.scrollWidth - innerWidth, outside: [...scroll.querySelectorAll('button,input,select,strong')].filter(el => { const r = el.getBoundingClientRect(); return r.width && !el.closest('.song-list,.waveform-wrap,.section-strip,.style-card') && (r.right > box.right + 1 || r.left < box.left - 1); }).map(el => el.id || el.textContent.slice(0, 30)) }; });
      assert.deepEqual(problems, { sideways: 0, page: 0, outside: [] }, `${pane} at ${width}`);
    }
    await settings.locator('#tab-dance').click(); await settings.screenshot({ path: `artifacts/settings/dance-${width}.png` });
  }
  checks.push('Every page fits from the smallest window to a wide one, with everything unfolded');

  // A reload of the dancer's window starts settings afresh and keeps what was chosen.
  await page.reload(); await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  settings = await openSettings(app, page, 'dancer'); await settings.locator('#shelf-installed').click();
  assert.equal(await settings.locator('[data-favorite="debbie"]').getAttribute('aria-pressed'), 'true'); assert.equal(app.windows().filter(w => !w.isClosed()).length, 3);
  checks.push('Favorites and choices survive a reload, with a single settings window');
  await findWindow(app, 'controls'); assert.deepEqual(errors, []);
  await writeFile('artifacts/settings/verification.json', JSON.stringify({ checks, errors }, null, 2)); console.log(JSON.stringify({ checks, errors }, null, 2));
} finally { await app.close(); }
