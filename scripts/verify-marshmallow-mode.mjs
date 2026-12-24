import { _electron as electron } from 'playwright';
import { dancerWindow, demoTracks, loadSong } from './app-windows.mjs';
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
await mkdir('artifacts/marshmallow-mode', { recursive: true });
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [], shots = [];
try {
  const page = await dancerWindow(app); page.on('pageerror', e => errors.push(e.message));
  await page.waitForFunction(() => window.__afterglow?.stage?.model);
  await page.evaluate(() => window.__afterglow.stage.ready);
  // Backups join at the third drop, so use a demo song that has one.
  const options = demoTracks;
  let track;
  for (const value of options) {
    await page.evaluate(value => { window.__previous = window.__afterglow.getAnalysis(); }, value);
    await loadSong(page, value);
    await page.waitForFunction(() => !window.__afterglow.isLive() && window.__afterglow.getAnalysis() && window.__afterglow.getAnalysis() !== window.__previous && window.__afterglow.getAnalysis().choreography?.length, null, { timeout: 120000 });
    const drops = await page.evaluate(() => window.__afterglow.getAnalysis().cues.filter(c => c.type === 'impact').length);
    if (drops >= 3) { track = { value, drops }; break; }
  }
  assert.ok(track, 'a demo song with three drops is needed');
  console.log('track', JSON.stringify(track));
  const choose = value => page.evaluate(value => { const box = window.__afterglow.control('#backup-dancers'); box.value = value; box.dispatchEvent(new Event('change')); }, value);
  const toggle = on => page.evaluate(on => { const box = window.__afterglow.control('#marshmallow-mode'); box.checked = on; box.dispatchEvent(new Event('change')); }, on);
  await toggle(true);
  await page.waitForFunction(() => window.__afterglow.stage.crewStatus.state === 'ready', null, { timeout: 60000 });
  const plan = await page.evaluate(() => { const s = window.__afterglow.stage; s.render(0); return { count: s.crewStatus.count, entrance: s.crewStatus.entrance }; });
  assert.ok(plan.count >= 6, 'crew loaded');
  const look = async (label, time) => {
    await page.evaluate(time => window.__afterglow.audio.seek(time), time);
    await page.waitForTimeout(250);
    await page.waitForFunction(() => window.__afterglow.getAnalysis());
    const state = await page.evaluate(time => {
      const { stage, getAnalysis, sampleAt } = window.__afterglow;
      stage.render(time, sampleAt(getAnalysis(), time));
      let finite = true;
      for (const actor of stage.crewActors) for (const b of actor.rig.values()) if (!b.node.matrixWorld.elements.every(Number.isFinite)) finite = false;
      const routines = stage.crewActors.filter(a => a.stand.visible && a.director.routine?.weight > .5).map(a => a.director.routine.sampler.clip.name);
      return { visible: stage.crewStatus.visible, gag: stage.crewStatus.gag, label: stage.crewStatus.label, finite, lead: +(stage.director.routine?.weight ?? 0).toFixed(2), routines: routines.length, distinct: new Set(routines).size, status: window.__afterglow.control('#marshmallow-status')?.textContent };
    }, time);
    await page.locator('#stage-shell').screenshot({ path: `artifacts/marshmallow-mode/${label}.png` });
    shots.push({ label, time, ...state }); console.log(label, time.toFixed(2), JSON.stringify(state));
    assert.ok(state.finite, `${label}: finite skeletons`);
    return state;
  };
  const entrance = plan.entrance;
  assert.ok(Number.isFinite(entrance), 'the demo has a drop to enter on');
  assert.equal((await look('before', Math.max(0, entrance - 1))).visible, 0);
  await look('entrance', entrance + 1.2);
  const opening = (await look('settled', entrance + 6)).visible;
  assert.ok(opening >= 2 && opening < plan.count, `a few open the drop, not everyone (${opening})`);
  // Visit every gag window at a third and two thirds of the way through.
  const windows = await page.evaluate(() => { const s = window.__afterglow.stage; s.render(0); return s['crewPlan'].schedule.windows.map(w => ({ kind: w.kind, start: w.start, end: w.end })); });
  const seen = new Set();
  for (const w of windows) {
    if (seen.has(w.kind)) continue; seen.add(w.kind);
    for (const f of [.35, .7]) {
      const s = await look(`${w.kind}-${Math.round(f * 100)}`, w.start + (w.end - w.start) * f); assert.equal(s.gag, w.kind);
      // Team routines and workouts: the lead and the whole crew do one move together.
      if (w.kind === 'team' || w.kind === 'workout') { assert.ok(s.lead > .9, `${w.kind}: the lead joins`); assert.equal(s.routines, s.visible); assert.equal(s.distinct, 1); }
      // Partner routines: every couple dances the two halves of one capture.
      if (w.kind === 'partners') { assert.ok(s.routines >= 2 && s.routines % 2 === 0, 'couples'); assert.equal(s.distinct, 2); assert.equal(s.lead, 0); }
    }
  }
  console.log('gags visited:', [...seen].join(', '));
  // With backups on stage, no marshmallow standing on the floor may be inside a backup or the lead.
  await choose('grace');
  await page.waitForFunction(() => window.__afterglow.stage.backupStatus.state === 'ready', null, { timeout: 60000 });
  const clash = await page.evaluate(() => {
    const { stage, getAnalysis, sampleAt } = window.__afterglow, a = getAnalysis();
    const floor = o => { const e = o.matrixWorld.elements; return [e[12], e[14]]; };
    let worst = Infinity, backupsSeen = 0, samples = 0;
    for (let t = 20; t < a.duration - 1; t += .25) {
      stage.render(t, sampleAt(a, t));
      const others = [{ o: stage.performer, r: .6 }, ...stage.backups.filter(b => b.stand.visible).map(b => ({ o: b.performer, r: .55 }))];
      backupsSeen = Math.max(backupsSeen, others.length - 1);
      for (const c of stage.crewActors) {
        // Only marshmallows standing on the floor (not mid-jump, stacked, or underground).
        if (!c.stand.visible || Math.abs(c.stand.position.y) > .02) continue;
        const [x, z] = floor(c.stand); samples++;
        // The smallest marshmallow (Bitty) keeps .24 of personal space; bigger ones more.
        for (const { o, r } of others) { const [ox, oz] = floor(o); worst = Math.min(worst, Math.hypot(x - ox, z - oz) - r - .24); }
      }
    }
    return { worst, backupsSeen, samples };
  });
  console.log('backup clearance', JSON.stringify(clash));
  assert.ok(clash.backupsSeen === 2 && clash.samples > 100, 'backups and crew shared the stage');
  assert.ok(clash.worst > -.05, `marshmallows stay clear of the other dancers (${clash.worst.toFixed(2)})`);
  const joined = await page.evaluate(() => window.__afterglow.stage.backupStatus.entrance);
  for (const [k, beats] of [[1, 12], [2, 40], [3, 72]]) await look(`with-backups-${k}`, joined + beats * 60 / (await page.evaluate(() => window.__afterglow.getAnalysis().bpm)));
  await choose('off');
  await toggle(false);
  await page.waitForFunction(() => window.__afterglow.stage.crewStatus.state === 'off');
  assert.equal(await page.evaluate(() => window.__afterglow.stage.crewActors.length), 0);
  assert.deepEqual(errors, []);
  await writeFile('artifacts/marshmallow-mode/verification.json', JSON.stringify({ plan, windows, shots, errors }, null, 2));
} finally { await app.close(); }
