import { _electron as electron } from 'playwright';
import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [];
try {
  const first = await app.firstWindow(); first.on('pageerror', e => errors.push(e.message));
  await first.waitForFunction(() => window.__afterglow?.stage?.model); await first.evaluate(() => window.__afterglow.stage.ready);
  await first.locator('#demo').click(); await first.waitForFunction(() => window.__afterglow.getAnalysis());
  await first.evaluate(() => window.__afterglow.stage.loadCharacter('grace'));
  await first.locator('#overlay-open').click();
  const opened = app.waitForEvent('window'); await first.locator('#overlay-add-dancer').click(); const second = await opened;
  second.on('pageerror', e => errors.push(e.message));
  await second.waitForFunction(() => window.__afterglow?.stage?.characterId === 'arissa' && window.__afterglow.getAnalysis());
  await second.locator('#overlay-character').selectOption('leon'); await second.waitForFunction(() => window.__afterglow.stage.characterId === 'leon');
  for (const page of [first, second]) {
    await page.locator('#overlay-content').selectOption('soft');
    await page.locator('#overlay-hand-trails').uncheck();
  }
  await first.locator('#overlay-stagger').check(); await second.waitForFunction(() => document.querySelector('#overlay-stagger').checked);
  const timing = await first.evaluate(() => { const { stage, getAnalysis } = window.__afterglow; return { start: stage.spectacle.plan.events.find(e => e.type === 'burst').time, delay: 120 / getAnalysis().bpm }; });
  const inspect = async (page, time) => page.evaluate(time => {
    const { stage, getAnalysis, sampleAt } = window.__afterglow;
    stage.render(time, sampleAt(getAnalysis(), time));
    const pose = [...stage.rig.values()].flatMap(b => b.node.quaternion.toArray());
    const state = stage.spectacle.state.active.filter(e => e.type === 'burst').map(e => ({ time: e.time, progress: e.progress }));
    const strength = stage.spectacle.sparks.material.uniforms.uPower.value;
    return { pose, state, strength, bloom: stage.bloom.strength, clutter: stage.portal.visible || stage.geometryLayer.visible || stage.atmosphere.visible || stage.particles.visible || stage.spectacle.comets.visible || stage.shockwaves.some(r => r.visible) || (stage.handTrailLayer.visible && stage.handTrails.some(t => t.line.visible)) };
  }, time);
  const time = timing.start + .3;
  const a = await inspect(first, time), b = await inspect(second, time), delayed = await inspect(second, time + timing.delay);
  assert.equal(a.clutter, false); assert.equal(b.clutter, false); assert.ok(a.strength > 0 && a.strength < .3); assert.ok(a.bloom < .6);
  assert.ok(a.state.length > 0); assert.equal(b.state.length, 0); assert.deepEqual(delayed.state, a.state);
  await second.locator('#overlay-stagger').uncheck(); await first.waitForFunction(() => !document.querySelector('#overlay-stagger').checked);
  const together = await inspect(second, time); assert.deepEqual(together.state, a.state); assert.deepEqual(together.pose, b.pose);
  await second.locator('#overlay-stagger').check();
  const repeated = await inspect(second, time + timing.delay); assert.deepEqual(repeated.state, delayed.state);
  await first.evaluate(time => window.__afterglow.audio.seek(time), time);
  await second.waitForFunction(time => window.__afterglow.getTime() === time, time);
  for (const [page, name] of [[first, 'grace'], [second, 'leon']]) {
    await page.evaluate(() => document.documentElement.classList.add('overlay-clean'));
    await page.screenshot({ path: `artifacts/duet/${name}-soft-explosions.png`, omitBackground: true });
    await page.evaluate(() => document.documentElement.classList.remove('overlay-clean'));
  }
  await second.locator('#overlay-content').selectOption('scene');
  await second.waitForFunction(() => window.__afterglow.stage.portal.visible && window.__afterglow.stage.particles.visible);
  assert.deepEqual(errors, []);
  const report = { characters: ['grace', 'leon'], delay: timing.delay, softOnly: !a.clutter, firstBurst: a.state, secondAtSameTime: b.state, secondDelayedBurst: delayed.state, dancerPoseUnchangedByStagger: true, errors };
  await writeFile('artifacts/duet/effects-verification.json', JSON.stringify(report, null, 2)); console.log(JSON.stringify(report));
} finally { await app.close(); }
