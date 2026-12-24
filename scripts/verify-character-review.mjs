import { chromium } from 'playwright';
import { promises as fs } from 'node:fs';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import assert from 'node:assert/strict';
import { listDeleted } from './character-cleanup.mjs';

const root = process.cwd();
const origin = 'http://127.0.0.1:4318';
const fixtureId = 'review-proof-' + randomUUID().slice(0, 8);
const model = `assets/public/models/${fixtureId}.glb`;
const thumbnail = `assets/public/models/thumbs/${fixtureId}.png`;
const baseline = await fetch(origin + '/api/library').then(r => r.json());
const bytes = await fs.readFile(path.join(root, 'assets/public/models/chibi-dance.glb'));
await fs.writeFile(path.join(root, model), bytes, { flag: 'wx' });
await fs.copyFile(path.join(root, 'assets/public/models/thumbs/aj.png'), path.join(root, thumbnail));
await fs.mkdir(path.join(root, 'assets/reference', fixtureId), { recursive: true });
await fs.writeFile(path.join(root, 'assets/reference', fixtureId, 'skin.png'), 'fixture-texture');
const browser = await chromium.launch({ channel: 'chrome', headless: true });
const page = await browser.newPage({ viewport: { width: 1480, height: 1000 } });
const errors = [];
page.on('pageerror', error => errors.push(error.message));
page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
const fixtureCard = page.locator(`.card[data-id="${fixtureId}"]`);
const report = { baseline: baseline.characters.length, checks: [], errors };
try {
  await page.goto(origin);
  await page.waitForSelector('.card');
  await page.getByLabel('Find a character').fill(fixtureId.slice(-8));
  await fixtureCard.locator('[data-keep]').click();
  await page.waitForFunction(id => document.querySelector(`.card[data-id="${id}"]`)?.classList.contains('kept'), fixtureId);
  await page.reload();
  await page.waitForSelector('.card');
  assert(await fixtureCard.locator('[data-keep]').getAttribute('aria-pressed') === 'true');
  report.checks.push('Keeper decisions persist after reload');
  await page.getByLabel('Find a character').fill(fixtureId.slice(-8));
  await fixtureCard.locator('input').check();
  await page.getByRole('button', { name: 'Delete selected', exact: true }).click();
  assert((await page.locator('#confirmation-list').textContent()).toLowerCase().includes(fixtureId.slice(-8)));
  await page.getByRole('button', { name: 'Cancel', exact: true }).click();
  await fs.access(path.join(root, model));
  report.checks.push('Permanent deletion dialog names the selection and Cancel preserves its files');
  await page.getByRole('button', { name: 'Delete selected', exact: true }).click();
  await page.getByRole('button', { name: 'Delete 1 character permanently', exact: true }).click();
  await page.waitForFunction(() => !document.querySelector('#confirmation').open);
  await assert.rejects(fs.access(path.join(root, model)));
  await assert.rejects(fs.access(path.join(root, 'assets/reference', fixtureId, 'skin.png')));
  await page.locator('[data-view="deleted"]').click();
  const batchCard = page.locator('.removed-card').filter({ hasText: fixtureId.slice(-8) });
  assert(await batchCard.isVisible());
  assert.equal(await page.locator('[data-restore]').count(), 0);
  report.checks.push('Permanent deletion erases the actual model and dedicated texture; history offers no restore');
  await page.locator('[data-view="all"]').click();

  // Remove only the metadata for this unique fixture, leaving user history intact.
  for (const batch of await listDeleted(root)) if (batch.characters.length === 1 && batch.characters[0].id === fixtureId)
    await fs.unlink(path.join(root, 'assets/character-review/deleted', batch.id + '.json'));
  await page.getByLabel('Find a character').fill('');
  await page.getByRole('button', { name: 'Refresh', exact: true }).click();
  await page.waitForFunction(count => document.querySelectorAll('.card').length === count, baseline.characters.length);
  await page.evaluate(() => document.querySelectorAll('.card img').forEach(image => image.loading = 'eager'));
  await page.waitForFunction(() => [...document.querySelectorAll('.card img')].every(image => image.complete && image.naturalWidth > 0));
  assert.equal(await page.locator('.card img').count(), baseline.characters.length);
  await page.locator('#toast').waitFor({ state: 'hidden' });
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: 'artifacts/character-library.png', fullPage: true });
  report.checks.push(`All ${baseline.characters.length} actual character previews load`);

  await page.locator('[data-details="ms-color"]').click();
  for (const label of ['Back', 'Face', 'Front']) {
    await page.getByRole('button', { name: label, exact: true }).click();
    await page.waitForFunction(() => { const image = document.querySelector('#detail-image'); return image.complete && image.naturalWidth > 0; });
  }
  await page.screenshot({ path: 'artifacts/ms-color-details.png' });
  await page.getByRole('button', { name: 'Close character details' }).click();
  report.checks.push('Ms. Color front, back and face inspection works');

  await page.locator('[data-details="aj"]').click();
  await page.getByRole('button', { name: 'Explore in 3D' }).click();
  await page.waitForFunction(() => document.querySelector('#model-viewer canvas') && document.querySelector('#viewer-status').hidden, null, { timeout: 45000 });
  const canvas = await page.locator('#model-viewer canvas').boundingBox();
  await page.mouse.move(canvas.x + canvas.width * .5, canvas.y + canvas.height * .5);
  await page.mouse.down(); await page.mouse.move(canvas.x + canvas.width * .7, canvas.y + canvas.height * .5, { steps: 12 }); await page.mouse.up();
  await page.screenshot({ path: 'artifacts/character-3d-preview.png' });
  await page.getByRole('button', { name: 'Close character details' }).click();
  report.checks.push('Real GLB preview loads and rotates');

  await page.setViewportSize({ width: 390, height: 844 });
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: 'artifacts/character-library-mobile.png' });
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await page.locator('.card').first().locator('input').check();
  assert(await page.locator('#selection-bar').isVisible());
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await page.getByRole('button', { name: 'Clear', exact: true }).click();
  report.checks.push('Mobile gallery and selection bar fit a 390px viewport');

  const denial = await fetch(origin + '/api/remove', { method: 'POST', headers: { 'content-type': 'application/json', origin }, body: JSON.stringify({ ids: ['mr-color'] }) });
  assert.equal(denial.status, 403);
  const final = await fetch(origin + '/api/library').then(r => r.json());
  assert.equal(final.characters.length, baseline.characters.length);
  assert.deepEqual(final.characters.filter(c => c.kept).map(c => c.id), baseline.characters.filter(c => c.kept).map(c => c.id));
  assert.deepEqual(errors, []);
  report.checks.push('Requests without the session token are refused; user characters and decisions are unchanged');
  await fs.writeFile('artifacts/character-review-verification.json', JSON.stringify(report, null, 2) + '\n');
  console.log(JSON.stringify(report));
} catch (failure) {
  report.failure = failure.message;
  report.page = await page.locator('body').innerText().catch(() => 'Page unavailable');
  await page.screenshot({ path: 'artifacts/character-review-failure.png' }).catch(() => {});
  await fs.writeFile('artifacts/character-review-failure.json', JSON.stringify(report, null, 2) + '\n');
  throw failure;
} finally {
  await browser.close();
  for (const batch of await listDeleted(root)) if (batch.characters.length === 1 && batch.characters[0].id === fixtureId)
    await fs.unlink(path.join(root, 'assets/character-review/deleted', batch.id + '.json'));
  for (const relative of [model, thumbnail]) await fs.unlink(path.join(root, relative)).catch(error => { if (error.code !== 'ENOENT') throw error; });
  const fixtureDirectory = path.resolve(root, 'assets/reference', fixtureId);
  if (!fixtureDirectory.startsWith(path.resolve(root, 'assets/reference') + path.sep)) throw new Error('Invalid fixture path');
  await fs.rm(fixtureDirectory, { recursive: true, force: true });
}
