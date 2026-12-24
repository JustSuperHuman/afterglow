import { _electron as electron } from 'playwright';
import { control, dancerWindow, demoTracks, loadSong } from './app-windows.mjs';
import { mkdir, writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [], checks = [], out = 'artifacts/backups';
await mkdir(out, { recursive: true });
try {
  const page = await dancerWindow(app);
  page.on('pageerror', e => errors.push(e.message)); page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  await page.evaluate(() => window.__afterglow.stage.ready);
  // Find a demo song with at least three drops.
  const options = demoTracks;
  let track;
  for (const value of options) {
    await page.evaluate(() => { window.__backupPrevious = window.__afterglow.getAnalysis(); });
    await loadSong(page, value);
    await page.waitForFunction(() => !window.__afterglow.isLive() && window.__afterglow.getAnalysis() && window.__afterglow.getAnalysis() !== window.__backupPrevious && window.__afterglow.getAnalysis().choreography?.length, null, { timeout: 120000 });
    const drops = await page.evaluate(() => window.__afterglow.getAnalysis().cues.filter(c => c.type === 'impact').length);
    if (drops >= 3) { track = { value, drops }; break; }
  }
  assert.ok(track, 'a demo song with three drops is needed');
  checks.push(`Track ${track.value} has ${track.drops} drops`);

  // Every drop opens with a move no earlier drop opened with.
  const plan = await page.evaluate(() => window.__afterglow.getAnalysis().choreography.map(s => ({ act: s.act, role: s.role, label: s.label, combo: s.combo, id: window.__afterglow.stage.director.profiles[s.motion].id, upper: window.__afterglow.stage.director.profiles[s.upper].id })));
  const openers = plan.filter((s, i) => s.role === 'impact' && plan[i - 1]?.role !== 'impact').map(s => s.id.replace(':mirror', ''));
  assert.ok(openers.length >= 3 && new Set(openers).size === openers.length, `drops open with ${openers.join(', ')}`);
  checks.push(`Plan of ${plan.length} moves opens its drops with ${openers.join(', ')}`);

  await control(page, '#backup-stagger').check();
  await control(page, '#backup-dancers').selectOption('lead');
  await page.waitForFunction(() => window.__afterglow.stage.backupStatus.state === 'ready', null, { timeout: 120000 });
  checks.push('Same-as-lead backups preload before the drop');

  const probe = (time) => page.evaluate(async time => {
    const { stage, audio } = window.__afterglow;
    audio.pause(); await audio.seek(time);
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(r))));
    const pose = (rig) => ['hips', 'spine2', 'leftarm', 'rightforearm', 'leftupleg', 'rightleg'].map(k => rig.get(k)?.node.quaternion.toArray() ?? []);
    const feet = root => { const box = { min: Infinity }; root.updateMatrixWorld(true); root.traverse(o => { if (/foot|toe/i.test(o.name) && o.isBone) box.min = Math.min(box.min, o.getWorldPosition(new o.position.constructor()).y); }); return box.min; };
    return {
      status: { ...stage.backupStatus }, lead: pose(stage.rig),
      backups: stage.backups.map(b => ({ visible: b.stand.visible, x: b.stand.position.x, z: b.stand.position.z, pose: pose([...b.director['rig'].entries()].reduce((m, [k, v]) => m.set(k, v), new Map())), foot: feet(b.stand) })),
    };
  }, time);
  const leadPoseAt = (time) => page.evaluate(async time => {
    const { stage, getAnalysis, sampleAt } = window.__afterglow;
    const data = getAnalysis(), o = { style: stage.settings.danceStyle, complexity: stage.settings.complexity, fluidity: stage.settings.fluidity, pace: stage.settings.dancePace, jointSync: stage.settings.jointSync };
    stage.director.update(time, sampleAt(data, time, stage.settings.lookahead), o);
    return ['hips', 'spine2', 'leftarm', 'rightforearm', 'leftupleg', 'rightleg'].map(k => stage.rig.get(k)?.node.quaternion.toArray() ?? []);
  }, time);
  const angle = (a, b) => Math.max(...a.map((q, i) => q.length ? 2 * Math.acos(Math.min(1, Math.abs(q.reduce((s, v, j) => s + v * b[i][j], 0)))) : 0));

  const { drop, beat } = await page.evaluate(() => { const a = window.__afterglow.getAnalysis(); return { drop: a.cues.filter(c => c.type === 'impact')[2].time, beat: 60 / a.bpm }; });
  let state = await probe(drop - beat * 4);
  assert.ok(state.backups.every(b => !b.visible), 'nobody enters before the third drop');
  state = await probe(drop + beat * 3);
  assert.ok(state.backups[0].visible && !state.backups[1].visible, `staggered: the first backup enters two beats after the drop, the second after four ${JSON.stringify(state)}`);
  state = await probe(drop + beat * 6); // From here on they close up for the first group phrase.
  assert.ok(state.backups.every(b => b.visible), 'both backups are on stage');
  assert.ok(Math.abs(state.backups[0].x + 1.75) < 1e-6 && Math.abs(state.backups[1].x - 1.75) < 1e-6, 'backups hold their marks');
  for (const b of state.backups) { assert.ok(b.pose.flat().every(Number.isFinite)); assert.ok(b.foot > -.08 && b.foot < .35, `grounded foot ${b.foot}`); }
  await page.screenshot({ path: `${out}/staggered.png` });
  // Canon: each backup performs the lead's plan delayed by its stagger.
  for (const [slot, delay] of [[0, 2], [1, 4]]) {
    const expected = await leadPoseAt(drop + beat * (6 - delay));
    const difference = angle(state.backups[slot].pose.slice(2, 4), expected.slice(2, 4));
    assert.ok(difference < .2, `backup ${slot} arms follow the lead ${delay} beats later (${difference.toFixed(3)} rad)`);
  }
  checks.push('Staggered entrances at +2 and +4 beats; backups dance the lead\'s plan in canon, grounded on their marks');

  const duration = await page.evaluate(() => window.__afterglow.getAnalysis().duration);
  assert.ok(drop + beat * 16 < duration - 6, 'track has room for a group phrase');
  state = await probe(drop + beat * 16);
  assert.equal(state.status.together, 1);
  for (const b of state.backups) assert.ok(angle(b.pose.slice(2, 4), state.lead.slice(2, 4)) < .2, 'all three synchronize during the group phrase');
  await page.screenshot({ path: `${out}/together.png` });
  const repeated = await probe(drop + beat * 16);
  assert.deepEqual(repeated.backups, state.backups, 'paused poses do not accumulate drift');
  await probe(drop + beat * 45);
  assert.deepEqual((await probe(drop + beat * 16)).backups, state.backups, 'seeking reconstructs the group phrase');
  checks.push('Occasional group phrase joins both delayed dancers to the lead; pause and seek reconstruct identical poses');

  const finaleProbe = async (label) => {
    await probe(duration);
    const result = await page.evaluate(() => {
      const s = window.__afterglow.stage;
      const palm = (rig, side) => {
        const hand = rig.get(`${side}hand`).node, middle = rig.get(`${side}handmiddle1`).node;
        return hand.getWorldPosition(hand.position.clone()).lerp(middle.getWorldPosition(middle.position.clone()), .55);
      };
      return { status: { ...s.backupStatus }, gaps: s.backups.map((b, i) => { let side = i ? 'right' : 'left'; if (!b.rig.has(`${side}handmiddle1`)) side = side === 'left' ? 'right' : 'left'; return palm(s.rig, i ? 'left' : 'right').distanceTo(palm(b.rig, side)); }) };
    });
    assert.ok(result.status.finale > .96);
    for (const gap of result.gaps) assert.ok(gap < .055, `${label}: palms meet at the finale (${gap.toFixed(4)}m)`);
    await page.screenshot({ path: `${out}/finale-${label}.png` });
    checks.push(`${label} high-five: palm gaps ${result.gaps.map(g => `${(g * 100).toFixed(1)}cm`).join(', ')}`);
  };
  await probe(duration - 3);
  await page.screenshot({ path: `${out}/finale-approach.png` });
  await finaleProbe('spider-man');
  const transitions = await page.evaluate(({ drop, beat, duration }) => {
    const { stage, getAnalysis, sampleAt } = window.__afterglow, data = getAnalysis();
    const roots = () => [stage.performer, ...stage.backups.map(b => b.performer)];
    const hands = () => [stage.rig, ...stage.backups.map(b => b.rig)].flatMap(rig => ['left', 'right'].map(side => { const n = rig.get(`${side}hand`).node; return n.getWorldPosition(n.position.clone()).toArray(); }));
    let maxStep = 0, leadStep = 0, minFoot = Infinity, at;
    for (const [start, end] of [[drop + beat * 7, drop + beat * 25], [duration - 6, duration]]) {
      let previous;
      for (let t = start; t <= end; t += 1 / 60) {
        stage.updateHair(t, sampleAt(data, t, stage.settings.lookahead)); stage.updateBackups(t);
        const current = hands();
        if (previous) current.forEach((p, i) => { const step = Math.hypot(...p.map((v, j) => v - previous[i][j])); if (i < 2) leadStep = Math.max(leadStep, step); else if (step > maxStep) { maxStep = step; at = { time: t, hand: i, finale: stage.backupStatus.finale, together: stage.backupStatus.together }; } });
        previous = current;
        for (const root of roots()) root.traverse(n => { if (/toebase$/i.test(n.name)) minFoot = Math.min(minFoot, n.getWorldPosition(n.position.clone()).y); });
      }
    }
    return { leadStep, maxStep, minFoot, at };
  }, { drop, beat, duration });
  // The lead stays within the speed of a punch. A backup closing up dances the same moves at up to 1.6 times the speed, and no faster.
  assert.ok(transitions.leadStep < .33, `the lead's hands never teleport: ${JSON.stringify(transitions)}`);
  assert.ok(transitions.maxStep < transitions.leadStep * 1.6 + .02, `no hand teleport at transitions: ${JSON.stringify(transitions)}`);
  assert.ok(transitions.minFoot > -.1, `feet stay above floor: ${JSON.stringify(transitions)}`);
  checks.push(`Transition sweep at 60 fps: largest hand step ${(transitions.maxStep * 100).toFixed(1)}cm; lowest toe ${transitions.minFoot.toFixed(3)}m`);
  // Finale must be an overlay, not a mutation left behind after seeking.
  assert.deepEqual((await probe(drop + beat * 16)).backups, state.backups, 'seeking out of finale restores dance');

  await control(page, '#backup-stagger').uncheck();
  state = await probe(drop + beat * 1.6);
  assert.ok(state.backups.every(b => b.visible), 'unstaggered backups enter together on the drop');
  const unison = await leadPoseAt(drop + beat * 1.6);
  for (const b of state.backups) assert.ok(angle(b.pose.slice(2, 4), unison.slice(2, 4)) < .2, 'unison arms');
  checks.push('Without stagger both backups enter on the drop in unison');

  await control(page, '#backup-dancers').selectOption('grace');
  await page.waitForFunction(() => window.__afterglow.stage.backupStatus.state === 'ready' && window.__afterglow.stage.backupStatus.name === 'Grace', null, { timeout: 120000 });
  state = await probe(drop + beat * 16);
  assert.ok(state.backups.every(b => b.visible && b.pose.flat().every(Number.isFinite)));
  await page.screenshot({ path: `${out}/grace.png` });
  const status = await control(page, '#backup-status').textContent();
  checks.push(`Chosen backups (Grace) load and dance · "${status}"`);
  await finaleProbe('grace');
  for (const id of ['mario', 'robin-teen-titans', 'samus']) {
    await control(page, '#backup-dancers').selectOption(id);
    await page.waitForFunction(id => window.__afterglow.stage.backupStatus.state === 'ready' && window.__afterglow.stage.backupKey.startsWith(`${id}/`), id, { timeout: 120000 });
    await finaleProbe(id);
  }

  await control(page, '#backup-dancers').selectOption('off');
  await page.waitForFunction(() => window.__afterglow.stage.backups.length === 0);
  checks.push('Turning backups off removes them');
  assert.deepEqual(errors, []);
  await writeFile(`${out}/verification.json`, JSON.stringify({ track, checks, errors }, null, 2));
  console.log(checks.join('\n'));
} finally { await app.close(); }
