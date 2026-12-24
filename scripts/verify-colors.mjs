import { _electron as electron } from 'playwright';
import { control, dancerWindow, loadSong } from './app-windows.mjs';
import { writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [], checks = [];
try {
  const page = await dancerWindow(app);
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  await page.evaluate(() => window.__afterglow.stage.ready);
  assert.equal(await control(page, '[data-palette]').count(), 9);
  await loadSong(page, 'tNHXDNaNqsU');
  await page.waitForFunction(() => window.__afterglow.getAnalysis() && !window.__afterglow.isLive(), null, { timeout: 90000 });
  await page.evaluate(async () => {
    await window.__afterglow.audio.seek(45);
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  });
  const snapshot = () => page.evaluate(() => { const s = window.__afterglow.stage; return [s.colorA, s.colorB, s.colorC].map(c => c.toArray()); });
  const distance = (a, b) => Math.max(...a.flat().map((v, i) => Math.abs(v - b.flat()[i])));
  const waitFade = () => page.waitForFunction(() => !window.__afterglow.stage.colorTransition, null, { timeout: 6000 });
  const before = await snapshot(); await control(page, '[data-palette="sunset"]').click(); const immediate = await snapshot();
  assert.ok(distance(before, immediate) < .006, 'Selecting a palette snapped the current color');
  await waitFade(); const after = await snapshot(); assert.ok(distance(before, after) > .05);
  await page.waitForTimeout(200); assert.deepEqual(await snapshot(), after);
  checks.push('Nine live palette choices', 'Palette changes fade from the rendered color', 'Paused colors hold once a manual fade completes');
  await control(page, '[data-palette="lagoon"]').click(); await page.waitForTimeout(180);
  const interrupted = await snapshot(); await control(page, '[data-palette="candy"]').click();
  assert.ok(distance(interrupted, await snapshot()) < .006, 'Interrupting a palette fade caused a jump'); await waitFade();
  checks.push('Rapid palette changes continue from the current fade');
  await control(page, '#color-mode').selectOption('locked'); await waitFade();
  const fixed = await page.evaluate(() => {
    const { stage, getAnalysis, sampleAt } = window.__afterglow;
    const colors = time => { stage.render(time, sampleAt(getAnalysis(), time)); return [stage.colorA, stage.colorB, stage.colorC].map(c => c.toArray()); };
    return [colors(5), colors(130)];
  });
  assert.deepEqual(fixed[0], fixed[1]); checks.push('Fixed palette remains fixed across the song');
  await control(page, '#color-mode').selectOption('phrase'); await waitFade();
  await control(page, '#color-pace').selectOption('0.4'); await waitFade();
  assert.equal(await page.evaluate(() => window.__afterglow.stage.settings.colorPace), .4);
  checks.push('Glacial color pace control updates and fades smoothly');
  await control(page, '#color-pace').selectOption('0.75'); await waitFade();
  const samples = [];
  for (const time of [16, 54, 95]) {
    await page.evaluate(time => window.__afterglow.audio.seek(time), time); await page.waitForTimeout(100);
    samples.push({ time, colors: await snapshot() });
    await page.locator('#stage-shell').screenshot({ path: `artifacts/smooth-colors-${time}.png` });
  }
  assert.ok(distance(samples[0].colors, samples[1].colors) > .1);
  await page.screenshot({ path: 'artifacts/smooth-colors-studio.png', fullPage: true });
  assert.deepEqual(errors, []);
  const result = { checks, samples, errors };
  await writeFile('artifacts/smooth-colors-verification.json', JSON.stringify(result, null, 2));
  console.log(JSON.stringify(result));
} finally { await app.close(); }
