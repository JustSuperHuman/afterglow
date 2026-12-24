// Drop detection, measured builds, beat accents and the timeline drop editor
// on a real song in the production Electron app.
import { _electron as electron } from 'playwright';
import { dancerWindow, openSettings } from './app-windows.mjs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const song = process.env.AFTERGLOW_BUILDUP_SONG ?? 'assets/MP3s/Kesha - Blow (Cirkut Remix).mp3';
const out = 'artifacts/buildups', checks = [], errors = [];
await mkdir(out, { recursive: true });
const app = await electron.launch({ args: ['.', '--verify'], env });
try {
  const page = await dancerWindow(app);
  page.on('pageerror', e => errors.push(e.message)); page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  await page.evaluate(() => window.__afterglow.stage.ready);
  // Start from detection: clear any saved drop edits for this song.
  await page.evaluate(() => { for (const key of Object.keys(localStorage)) if (key.includes('.drops.')) localStorage.removeItem(key); });
  const bytes = [...await readFile(song)];
  await page.evaluate(async bytes => { await window.__afterglow.loadTrack(new Uint8Array(bytes).buffer, 'Verification song'); }, bytes);
  await page.waitForFunction(() => !window.__afterglow.isLive() && window.__afterglow.getAnalysis()?.choreography?.length);
  const plan = await page.evaluate(() => {
    const a = window.__afterglow.getAnalysis();
    return { drops: a.cues.filter(c => c.type === 'impact').map(c => c.time), builds: a.builds.map(b => ({ start: b.start, end: b.end, gap: b.gap, rolls: b.rolls })), beat: 60 / a.bpm,
      roles: a.choreography.map(s => ({ role: s.role, start: s.start, end: s.end, rate: s.rate, combo: s.combo })), hits: [a.hits.kick.times.length, a.hits.snare.times.length, a.hits.vocal.times.length], vocals: a.vocals.length };
  });
  assert.ok(plan.drops.length >= 2, 'drops detected');
  for (const drop of plan.drops) {
    // Moves change on the beat grid; a drop's own time follows its transient, up to 30 ms away.
    const before = plan.roles.filter(s => s.end <= drop + .05 && s.end > drop - plan.beat * 6);
    assert.ok(before.some(s => s.role === 'surge' && s.rate >= 2), `double-time surge before ${drop.toFixed(1)}`);
    assert.equal(before.at(-1).role, 'suspense', `freeze before ${drop.toFixed(1)}`);
    assert.ok(plan.roles.some(s => Math.abs(s.start - drop) < .05 && s.role === 'impact' && s.combo.startsWith('Drop ')));
  }
  checks.push(`Drops at ${plan.drops.map(t => t.toFixed(1)).join(', ')} s; ${plan.builds.length} measured builds, each ending in a double-time surge and a freeze`);
  checks.push(`${plan.hits[0]} kick, ${plan.hits[1]} snare and ${plan.hits[2]} lead-line onsets; ${plan.vocals} lead-line passages`);

  const pose = time => page.evaluate(async time => {
    const { stage, audio } = window.__afterglow; audio.pause(); await audio.seek(time);
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(r)))); await new Promise(r => setTimeout(r, 130)); // labels update ten times a second
    return { state: { ...stage.danceState }, joints: ['hips', 'spine2', 'head', 'leftarm', 'rightarm'].map(k => stage.rig.get(k).node.quaternion.toArray()), phase: window.__afterglow.control('#combo-phase').textContent };
  }, time);
  const [firstDrop] = plan.drops, beat = plan.beat;
  const surgeTime = plan.roles.find(s => s.role === 'surge' && s.end <= firstDrop + .05 && s.end > firstDrop - beat * 6).start + beat * .3;
  const surge = await pose(surgeTime);
  assert.ok(surge.state.build > .5 && surge.phase === 'Surge', `surge state ${surge.state.build} ${surge.phase}`);
  await page.screenshot({ path: `${out}/surge.png` });
  const burst = await pose(firstDrop + beat * .3);
  assert.ok(burst.state.release > .5 && burst.phase === 'Release');
  await page.screenshot({ path: `${out}/drop.png` });
  const again = await pose(surgeTime);
  assert.deepEqual(again.joints, surge.joints, 'seeking reconstructs the same build pose');
  checks.push('Build shows SURGE with tension ' + surge.state.build.toFixed(2) + ', drop shows RELEASE; seeking back reproduces the exact pose');

  // Timeline editing: Shift+click adds a drop, Shift+click on it removes it.
  const settings = await openSettings(app, page, 'music'), box = await settings.locator('#seek').boundingBox();
  const duration = await page.evaluate(() => window.__afterglow.getAnalysis().duration);
  const addAt = plan.drops[0] + (plan.drops[1] - plan.drops[0]) / 2;
  await settings.keyboard.down('Shift');
  await settings.mouse.click(box.x + box.width * addAt / duration, box.y + box.height / 2);
  await settings.keyboard.up('Shift');
  let edited = await page.evaluate(() => ({ drops: window.__afterglow.getAnalysis().cues.filter(c => c.type === 'impact').map(c => c.time), markers: window.__afterglow.settings.root.querySelectorAll('#drop-markers i').length, manual: window.__afterglow.settings.root.querySelectorAll('#drop-markers i.manual').length, time: window.__afterglow.audio.time, saved: Object.keys(localStorage).some(k => k.includes('.drops.')) }));
  assert.equal(edited.drops.length, plan.drops.length + 1); assert.equal(edited.markers, edited.drops.length); assert.equal(edited.manual, 1); assert.ok(edited.saved);
  const added = edited.drops.find(t => !plan.drops.some(d => Math.abs(d - t) < .01));
  assert.ok(Math.abs(added - addAt) < beat, 'added on the nearest beat');
  await settings.keyboard.down('Shift');
  await settings.mouse.click(box.x + box.width * added / duration, box.y + box.height / 2);
  await settings.keyboard.up('Shift');
  edited = await page.evaluate(() => window.__afterglow.getAnalysis().cues.filter(c => c.type === 'impact').map(c => c.time));
  assert.deepEqual(edited.map(t => t.toFixed(3)), plan.drops.map(t => t.toFixed(3)));
  checks.push('Shift+click adds a manual drop marker (saved per track) and Shift+click removes it again');

  const fps = await page.evaluate(async start => {
    const { stage, audio } = window.__afterglow; await audio.seek(start); await audio.play();
    await new Promise(r => setTimeout(r, 4000)); const value = stage.fps; audio.pause(); return value;
  }, firstDrop - beat * 10);
  assert.ok(fps >= 55, `fps ${fps}`);
  checks.push(`${fps} FPS through the build and drop`);
  assert.deepEqual(errors, []);
  await writeFile(`${out}/verification.json`, JSON.stringify({ song, drops: plan.drops, builds: plan.builds, checks, errors }, null, 2));
  console.log(checks.join('\n'));
} finally { await app.close(); }
