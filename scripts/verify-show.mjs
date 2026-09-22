import { _electron as electron } from 'playwright';
import { mkdir, writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
await mkdir('artifacts/worlds', { recursive: true });
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [], screenshots = [], checks = [];
try {
  const page = await app.firstWindow();
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  await page.evaluate(() => window.__afterglow.stage.ready);
  await page.locator('#demo').click();
  await page.waitForFunction(() => window.__afterglow.getAnalysis(), null, { timeout: 90000 });
  const score = await page.evaluate(() => {
    const { stage, getAnalysis, sampleAt } = window.__afterglow, data = getAnalysis();
    const plan = stage.spectacle.plan;
    const snapshot = time => {
      stage.render(time, sampleAt(data, time));
      return { state: stage.spectacle.state, comets: Array.from(stage.spectacle.comets.instanceMatrix.array), camera: stage.camera.position.toArray(), gates: stage.spectacle.gates.map(g => [...g.position.toArray(), ...g.scale.toArray(), ...g.quaternion.toArray()]) };
    };
    const impact = data.cues.find(c => c.type === 'impact').time;
    const initial = snapshot(impact + .6); snapshot(150); snapshot(5); const repeated = snapshot(impact + .6);
    const deterministic = JSON.stringify(initial) === JSON.stringify(repeated);
    stage.settings.camera = 'locked'; snapshot(30); const camera = stage.camera.position.toArray(); snapshot(impact + .6);
    const locked = JSON.stringify(camera) === JSON.stringify(stage.camera.position.toArray()); stage.settings.camera = 'director';
    stage.settings.effects = 0; snapshot(impact + .6);
    const effectsOff = !stage.spectacle.sparks.visible && stage.spectacle.beams.every(b => !b.visible) && stage.shockwaves.every(s => s.material.opacity === 0);
    stage.settings.effects = .85; snapshot(impact + .6); const power = stage.spectacle.sparks.material.uniforms.uPower.value;
    stage.settings.motion = .12; snapshot(impact + .6); const reduced = stage.spectacle.sparks.material.uniforms.uPower.value < power * .4;
    stage.settings.motion = 1;
    return { deterministic, locked, effectsOff, reduced, impact, worlds: [...new Set(plan.scenes.map(s => s.world))], events: plan.events.length, types: [...new Set(plan.events.map(e => e.type))], motions: new Set(stage.director.sequence.map(s => s.motion)).size };
  });
  assert.ok(score.deterministic); assert.ok(score.locked); assert.ok(score.effectsOff); assert.ok(score.reduced);
  assert.equal(score.worlds.length, 6); assert.equal(score.types.length, 5); assert.ok(score.motions >= 20);
  checks.push('Six scheduled worlds, five event families, at least twenty different moves', 'Exact effect reconstruction after seeking', 'Locked camera remains stationary', 'Effect intensity zero suppresses timed effects', 'Reduced motion attenuates new effects');
  await page.locator('#fullscreen').click();
  for (let world = 0; world < 6; world++) {
    await page.evaluate(async ({ world, time }) => { const { stage, audio } = window.__afterglow; stage.settings.environment = String(world); await audio.seek(time); }, { world, time: score.impact + 9 });
    await page.waitForTimeout(100);
    const file = `artifacts/worlds/world-${world}.png`; await page.screenshot({ path: file }); screenshots.push(file);
  }
  await page.evaluate(async time => { const { stage, audio } = window.__afterglow; stage.settings.environment = 'auto'; await audio.seek(time); }, score.impact + .6);
  await page.waitForTimeout(100); await page.screenshot({ path: 'artifacts/worlds/impact.png' });
  await page.locator('#exit-immersive').click();
  await page.locator('#environment').selectOption('auto');
  await page.locator('#effects').fill('42'); assert.equal(await page.evaluate(() => window.__afterglow.stage.settings.effects), .42);
  await page.locator('#effects').fill('85');
  await page.locator('#environment').selectOption('1'); assert.equal(await page.evaluate(() => window.__afterglow.stage.settings.environment), '1');
  await page.locator('#environment').selectOption('auto');
  checks.push('World and effect controls update the live renderer');
  await page.screenshot({ path: 'artifacts/show-studio.png', fullPage: true });
  const programs = await page.evaluate(() => window.__afterglow.stage.renderer.info.programs.map(p => ({ name: p.name, runnable: p.diagnostics?.runnable !== false })));
  assert.ok(programs.every(p => p.runnable)); assert.deepEqual(errors, []);
  await writeFile('artifacts/show-verification.json', JSON.stringify({ score, checks, screenshots, programs, errors }, null, 2));
  console.log(JSON.stringify({ score, checks, errors }));
} finally { await app.close(); }
