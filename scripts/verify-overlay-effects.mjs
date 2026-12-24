import { _electron as electron } from 'playwright';
import { addDancer, control, dancerWindow, loadSong, setView } from './app-windows.mjs';
import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [];
try {
  const first = await dancerWindow(app); first.on('pageerror', e => errors.push(e.message));
  await first.waitForFunction(() => window.__afterglow?.stage?.model); await first.evaluate(() => window.__afterglow.stage.ready);
  await loadSong(first); await first.waitForFunction(() => window.__afterglow.getAnalysis() && !window.__afterglow.isLive());
  await first.evaluate(() => window.__afterglow.stage.loadCharacter('grace'));
  await setView(first, 'desktop');
  const second = await addDancer(app, first, 'leon');
  second.on('pageerror', e => errors.push(e.message));
  await second.waitForFunction(() => window.__afterglow?.stage?.model && window.__afterglow.getAnalysis());
  // One choice for both dancers.
  await control(first, '#overlay-content').selectOption('soft'); await control(first, '#overlay-hand-trails').uncheck();
  for (const page of [first, second]) await page.waitForFunction(() => window.__afterglow.stage.overlaySoftExplosions && !window.__afterglow.stage.overlayHandTrails);
  await control(first, '#second-stagger').check(); await second.waitForFunction(() => window.__afterglow.stage.overlayEffectDelayBeats === 2);
  const timing = await first.evaluate(() => { const { stage, getAnalysis } = window.__afterglow; return { start: stage.spectacle.plan.events.find(e => e.type === 'burst').time, delay: 120 / getAnalysis().bpm }; });
  const inspect = async (page, time) => page.evaluate(time => {
    const { stage, getAnalysis, sampleAt } = window.__afterglow;
    stage.render(time, sampleAt(getAnalysis(), time));
    const pose = [...stage.rig.values()].flatMap(b => b.node.quaternion.toArray());
    const state = stage.spectacle.state.active.filter(e => e.type === 'burst').map(e => ({ time: e.time, progress: e.progress }));
    const strength = stage.spectacle.sparks.material.uniforms.uPower.value;
    return { pose, state, strength, bloom: stage.bloom.strength, clutter: stage.portal.visible || stage.geometryLayer.visible || stage.atmosphere.visible || stage.scenery.dust.visible || stage.spectacle.comets.visible || stage.shockwaves.some(r => r.visible) || (stage.handTrailLayer.visible && stage.handTrails.some(t => t.line.visible)) };
  }, time);
  const time = timing.start + .3;
  const a = await inspect(first, time), b = await inspect(second, time), delayed = await inspect(second, time + timing.delay);
  assert.equal(a.clutter, false); assert.equal(b.clutter, false); assert.ok(a.strength > 0 && a.strength < .3); assert.ok(a.bloom < .6);
  assert.ok(a.state.length > 0); assert.equal(b.state.length, 0); assert.deepEqual(delayed.state, a.state);
  await control(first, '#second-stagger').uncheck(); await second.waitForFunction(() => window.__afterglow.stage.overlayEffectDelayBeats === 0);
  const together = await inspect(second, time); assert.deepEqual(together.state, a.state); assert.deepEqual(together.pose, b.pose);
  await control(first, '#second-stagger').check(); await second.waitForFunction(() => window.__afterglow.stage.overlayEffectDelayBeats === 2);
  const repeated = await inspect(second, time + timing.delay); assert.deepEqual(repeated.state, delayed.state);
  await first.evaluate(time => window.__afterglow.audio.seek(time), time);
  await second.waitForFunction(time => window.__afterglow.getTime() === time, time);
  for (const [page, name] of [[first, 'grace'], [second, 'leon']]) {
    await page.evaluate(() => document.documentElement.classList.add('dancer-locked'));
    await page.screenshot({ path: `artifacts/duet/${name}-soft-explosions.png`, omitBackground: true });
    await page.evaluate(() => document.documentElement.classList.remove('dancer-locked'));
  }
  // By default nothing stands behind the dancer on the desktop; the portal is a choice of its own.
  await control(first, '#overlay-content').selectOption('scene');
  await second.waitForFunction(() => { const { stage } = window.__afterglow; return !stage.overlaySoftExplosions && !stage.portal.visible && !stage.atmosphere.visible && !stage.orbitLayer.visible && !stage.scenery.dust.visible && stage.foreground.visible; });
  await control(first, '#overlay-content').selectOption('portal');
  await second.waitForFunction(() => window.__afterglow.stage.portal.visible && window.__afterglow.stage.scenery.dust.visible);
  assert.deepEqual(errors, []);
  const report = { characters: ['grace', 'leon'], delay: timing.delay, softOnly: !a.clutter, firstBurst: a.state, secondAtSameTime: b.state, secondDelayedBurst: delayed.state, dancerPoseUnchangedByStagger: true, errors };
  await writeFile('artifacts/duet/effects-verification.json', JSON.stringify(report, null, 2)); console.log(JSON.stringify(report));
} finally { await app.close(); }
