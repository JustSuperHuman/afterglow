import { _electron as electron } from 'playwright';
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';

await mkdir('artifacts', { recursive: true });
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env, timeout: 60000 });
const errors = [], checks = [];
try {
  const page = await app.firstWindow();
  page.on('pageerror', error => errors.push(error.message));
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  await page.evaluate(() => window.__afterglow.stage.ready);
  await page.evaluate(() => localStorage.removeItem('afterglow.cast.favorites'));
  await page.screenshot({ path: 'artifacts/studio-redesign.png', fullPage: true });
  assert.equal(await page.locator('.control-section:visible').count(), 1);
  await page.getByRole('tab', { name: 'Motion', exact: true }).click();
  assert.ok(await page.locator('#dance-style').isVisible());
  await page.getByRole('tab', { name: 'Motion', exact: true }).press('ArrowRight');
  assert.ok(await page.locator('[data-layer="dancer"]').isVisible());
  await page.getByRole('tab', { name: 'Layers', exact: true }).press('End');
  assert.ok(await page.locator('#quality').isVisible());
  await page.getByRole('tab', { name: 'Output', exact: true }).press('Home');
  checks.push('Inspector tabs work by mouse and keyboard; only the active controls are exposed');

  await page.locator('#cast-open').click();
  await page.getByRole('tab', { name: /Ready to dance/ }).click();
  assert.equal(await page.locator('[data-character]').count(), 20);
  await page.screenshot({ path: 'artifacts/library-installed.png' });
  await page.locator('#cast-search').fill('Resident Evil');
  assert.equal(await page.locator('[data-character]').count(), 2);
  await page.locator('#cast-search').fill('not-a-character-729');
  assert.ok(await page.getByText('No characters found', { exact: true }).isVisible());
  await page.locator('#cast-reset').click();
  assert.equal(await page.locator('[data-character]').count(), 20);
  await page.locator('[data-favorite="debbie"]').click();
  assert.equal(await page.locator('[data-favorite="debbie"]').getAttribute('aria-pressed'), 'true');
  await page.locator('#cast-favorites').click();
  assert.equal(await page.locator('[data-character]').count(), 1);
  await page.locator('#cast-favorites').click();
  await page.locator('#cast-sort').selectOption('name');
  assert.equal(await page.locator('[data-character]').first().getAttribute('data-character'), 'aj');
  checks.push('Search covers franchises, empty state clears filters, favorites filter and alphabetical sort work');

  // Load an actual local audio fixture so selection can be checked against a live clock.
  await page.locator('#dialog-close').click();
  await page.locator('#audio-file').setInputFiles('artifacts/import-test.mp3');
  await page.waitForFunction(() => !!window.__afterglow.getAnalysis(), null, { timeout: 30000 });
  await page.evaluate(() => window.__afterglow.audio.seek(3));
  await page.locator('#stage-cast').click();
  await page.locator('[data-character="aj"]').click();
  await page.waitForFunction(() => window.__afterglow.stage.characterId === 'aj', null, { timeout: 60000 });
  assert.equal(await page.evaluate(() => window.__afterglow.audio.time), 3);
  await page.waitForFunction(() => !document.querySelector('[data-character="aj"]').disabled);
  assert.match(await page.locator('#character-feedback').textContent(), /AJ is on stage/);
  assert.equal(await page.locator('#performer-name').textContent(), 'AJ');
  checks.push('Switching the installed performer loads its real rig and preserves the track position');

  // A failed load must give useful feedback and preserve the working performer.
  await page.evaluate(() => { const stage = window.__afterglow.stage; window.originalLoadCharacter = stage.loadCharacter; stage.loadCharacter = async () => { throw new Error('Test model unavailable. Please retry.'); }; });
  await page.locator('[data-character="amy"]').click();
  await page.waitForFunction(() => document.querySelector('#character-feedback').textContent.includes('Test model unavailable'));
  assert.equal(await page.evaluate(() => window.__afterglow.stage.characterId), 'aj');
  await page.evaluate(() => { window.__afterglow.stage.loadCharacter = window.originalLoadCharacter; delete window.originalLoadCharacter; });
  checks.push('Model-load failure is visible and keeps the existing performer');

  await page.evaluate(() => { const stage = window.__afterglow.stage; window.originalLoadCharacter = stage.loadCharacter; stage.loadCharacter = () => new Promise(resolve => { window.finishLibraryLoad = () => resolve(false); }); });
  await page.locator('[data-character="amy"]').click();
  await page.locator('#dialog-close').click();
  await page.locator('#cast-open').click();
  await page.getByRole('tab', { name: /Franchise finds/ }).click();
  await page.evaluate(async () => { window.finishLibraryLoad(); await new Promise(resolve => setTimeout(resolve, 0)); window.__afterglow.stage.loadCharacter = window.originalLoadCharacter; delete window.originalLoadCharacter; delete window.finishLibraryLoad; });
  assert.equal(await page.getByRole('tab', { name: /Franchise finds/ }).getAttribute('aria-selected'), 'true');
  assert.equal(await page.locator('[data-inspect]').count(), 1);
  checks.push('A late character response cannot overwrite a reopened library');

  await page.getByRole('tab', { name: /Franchise finds/ }).click();
  assert.equal(await page.locator('[data-inspect]').count(), 1);
  assert.equal(await page.locator('[data-character]').count(), 0);
  await page.locator('[data-inspect="discover-spider-man"]').click();
  assert.match(await page.locator('#cast-detail').textContent(), /Creator rig · not installed/);
  assert.equal(await page.locator('[data-use]').count(), 0);
  await page.screenshot({ path: 'artifacts/library-franchises.png' });
  const missingImages = await page.locator('#dialog img').evaluateAll(images => images.filter(img => img.complete && !img.naturalWidth).map(img => img.src));
  assert.deepEqual(missingImages, []);
  // Exercise the desktop handler while replacing only external browser launch.
  await app.evaluate(({ shell }) => { globalThis.libraryOpened = []; shell.openExternal = async url => { globalThis.libraryOpened.push(url); }; });
  await page.locator('#cast-detail [data-source]').click();
  assert.deepEqual(await app.evaluate(() => globalThis.libraryOpened), ['https://lowresjpg.gumroad.com/l/sm2004']);
  const blocked = await page.evaluate(async () => { try { await window.desktop.openSource('https://lowresjpg.gumroad.com.evil.invalid/l/sm2004'); return false; } catch { return true; } });
  assert.ok(blocked);
  assert.equal(await page.evaluate(() => window.__afterglow.stage.characterId), 'aj');
  checks.push('The remaining paid source renders, cannot be played prematurely, and creator links pass the desktop allowlist');
  await page.getByRole('tab', { name: /Franchise finds/ }).press('ArrowRight');
  assert.equal(await page.locator('[data-inspect]').count(), 3);
  checks.push('Existing unfinished selections remain available on their own shelf');

  await page.locator('#dialog-close').click();
  await page.reload();
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  await page.locator('#cast-open').click();
  await page.getByRole('tab', { name: /Ready to dance/ }).click();
  assert.equal(await page.locator('#cast-sort').inputValue(), 'name');
  assert.equal(await page.locator('[data-favorite="debbie"]').getAttribute('aria-pressed'), 'true');
  checks.push('Library sort and favorites persist across page reload');
  await page.locator('#dialog-close').click();

  for (const [width, height] of [[1280, 800], [900, 900], [390, 844]]) {
    await page.setViewportSize({ width, height });
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), `${width}px studio overflow`);
    await page.screenshot({ path: `artifacts/studio-${width}.png`, fullPage: true });
    await page.locator('#cast-open').click();
    await page.getByRole('tab', { name: /Franchise finds/ }).click();
    await page.locator('[data-inspect="discover-spider-man"]').click();
    assert.ok(await page.locator('#dialog').evaluate(dialog => dialog.scrollWidth <= dialog.clientWidth + 1), `${width}px dialog overflow`);
    await page.screenshot({ path: `artifacts/library-${width}.png` });
    await page.locator('#dialog-close').click();
  }
  checks.push('Studio and library fit 1280px, 900px and 390px viewports without horizontal overflow');
  assert.deepEqual(errors, []);
  await writeFile('artifacts/library-verification.json', JSON.stringify({ checks, errors }, null, 2));
  console.log(JSON.stringify({ checks, errors }, null, 2));
} finally { await app.close(); }
