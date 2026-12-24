import { _electron as electron } from 'playwright';
import { control, dancerWindow, loadSong } from './app-windows.mjs';
import { mkdir, writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
await mkdir('artifacts/worlds', { recursive: true });
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [], screenshots = [], checks = [];
try {
  const page = await dancerWindow(app);
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  await page.evaluate(() => window.__afterglow.stage.ready);
  await loadSong(page);
  await page.waitForFunction(() => window.__afterglow.getAnalysis() && !window.__afterglow.isLive(), null, { timeout: 90000 });
  const score = await page.evaluate(() => {
    const { stage, getAnalysis, sampleAt } = window.__afterglow, data = getAnalysis();
    const plan = stage.spectacle.plan;
    const snapshot = time => {
      stage.render(time, sampleAt(data, time));
      return { state: stage.spectacle.state, comets: Array.from(stage.spectacle.comets.instanceMatrix.array), camera: stage.camera.position.toArray(), gate: stage.scenery.portal.value.toArray(), music: ['uTime', 'uBeat', 'uKick', 'uEnergy', 'uRelease', 'uImpact'].map(name => stage.scenery.music[name].value) };
    };
    const impact = data.cues.find(c => c.type === 'impact').time;
    const initial = snapshot(impact + .6); snapshot(150); snapshot(5); const repeated = snapshot(impact + .6);
    const deterministic = JSON.stringify(initial) === JSON.stringify(repeated);
    stage.settings.camera = 'locked'; snapshot(30); const camera = stage.camera.position.toArray(); snapshot(impact + .6);
    const locked = JSON.stringify(camera) === JSON.stringify(stage.camera.position.toArray()); stage.settings.camera = 'director';
    stage.settings.effects = 0; snapshot(impact + .6);
    const effectsOff = !stage.spectacle.sparks.visible && !stage.scenery.beams.visible && stage.shockwaves.every(s => s.material.opacity === 0);
    stage.settings.effects = .85; snapshot(impact + .6); const power = stage.spectacle.sparks.material.uniforms.uPower.value;
    stage.settings.motion = .12; snapshot(impact + .6); const reduced = stage.spectacle.sparks.material.uniforms.uPower.value < power * .4;
    stage.settings.motion = 1;
    return { deterministic, locked, effectsOff, reduced, impact, worlds: [...new Set(plan.scenes.map(s => s.world))], events: plan.events.length, types: [...new Set(plan.events.map(e => e.type))], motions: new Set(stage.director.sequence.map(s => s.motion)).size, worldCount: window.__afterglow.worldCount };
  });
  assert.ok(score.deterministic); assert.ok(score.locked); assert.ok(score.effectsOff); assert.ok(score.reduced);
  assert.ok(score.worlds.length >= score.worldCount - 2 && score.worlds.filter(w => w >= 6).length >= 2); assert.equal(score.types.length, 5); assert.ok(score.motions >= 20);
  checks.push('Nearly every world scheduled (retro included), five event families, at least twenty different moves', 'Exact effect reconstruction after seeking', 'Locked camera remains stationary', 'Effect intensity zero suppresses timed effects', 'Reduced motion attenuates new effects');
  for (let world = 0; world < score.worldCount; world++) {
    await page.evaluate(async ({ world, time }) => { const { stage, audio } = window.__afterglow; stage.settings.environment = String(world); await audio.seek(time); }, { world, time: score.impact + 9 });
    await page.waitForTimeout(100);
    const file = `artifacts/worlds/world-${world}.png`; await page.screenshot({ path: file }); screenshots.push(file);
  }
  await page.evaluate(async time => { const { stage, audio } = window.__afterglow; stage.settings.environment = 'auto'; await audio.seek(time); }, score.impact + .6);
  await page.waitForTimeout(100); await page.screenshot({ path: 'artifacts/worlds/impact.png' });
  await control(page, '#environment').selectOption('auto');
  await control(page, '#effects').fill('42'); assert.equal(await page.evaluate(() => window.__afterglow.stage.settings.effects), .42);
  await control(page, '#effects').fill('85');
  // A switch takes its effect off the timeline, and a preview plays one with the song paused.
  const marks = () => control(page, '#moment-strip i').count(), all = await marks(); assert.ok(all > 10);
  await control(page, '#moment-ripples').uncheck(); assert.ok(await marks() < all); assert.equal(await page.evaluate(() => window.__afterglow.stage.settings.moments.ripples), false);
  await control(page, '#moment-ripples').check(); assert.equal(await marks(), all); assert.deepEqual(await page.evaluate(() => window.__afterglow.stage.settings.moments), {});
  await control(page, '[data-preview="fireworks"]').click(); await page.waitForFunction(() => window.__afterglow.stage.moments.playing.includes('fireworks'));
  checks.push('Song-part effects switch off and on, and preview on demand');
  await control(page, '#environment').selectOption('1'); assert.equal(await page.evaluate(() => window.__afterglow.stage.settings.environment), '1');
  await control(page, '#environment').selectOption('auto');
  checks.push('World and effect controls update the live renderer');
  await page.screenshot({ path: 'artifacts/show-studio.png', fullPage: true });
  const programs = await page.evaluate(() => window.__afterglow.stage.renderer.info.programs.map(p => ({ name: p.name, runnable: p.diagnostics?.runnable !== false })));
  assert.ok(programs.every(p => p.runnable)); assert.deepEqual(errors, []);
  await writeFile('artifacts/show-verification.json', JSON.stringify({ score, checks, screenshots, programs, errors }, null, 2));
  console.log(JSON.stringify({ score, checks, errors }));
} finally { await app.close(); }
