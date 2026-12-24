// Live input in the production Electron app: system audio capture through the
// real button, then a synthetic set streamed through the capture worklet in
// real time (about 45 s). Checks tempo lock, the build prediction, the drop
// firing on time and being counted once, live replanning, manual drop
// correction, and the return to file playback. Results: artifacts/live/.
import { _electron as electron } from 'playwright';
import { addDancer, control, dancerWindow, loadSong, setView } from './app-windows.mjs';
import { mkdir, writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
import { synthTrack } from '../tests/synth.mjs';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
await mkdir('artifacts/live', { recursive: true });
const sections = [{ kind: 'intro', beats: 16 }, { kind: 'groove', beats: 32 }, { kind: 'gap-build', beats: 16 }, { kind: 'drop', beats: 32 }];
const bpm = 128, { samples, period } = synthTrack(sections, { bpm }), dropAt = 64 * period;
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [], checks = [];
try {
  const page = await dancerWindow(app);
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  await page.evaluate(() => window.__afterglow.stage.ready);

  // 1. System audio starts automatically, then can be stopped/restarted.
  await page.waitForFunction(() => window.__afterglow.isLive(), null, { timeout: 15000 });
  assert.equal(await control(page, '#live-source').inputValue(), 'system');
  await control(page, '#live-toggle').click();
  await page.waitForFunction(() => [...window.__afterglow.control('#live-source').options].some(o => o.value === 'system'));
  await control(page, '#live-source').selectOption('system');
  await control(page, '#live-toggle').click();
  await page.waitForFunction(() => window.__afterglow.isLive(), null, { timeout: 15000 });
  const system = await page.evaluate(() => ({ live: window.__afterglow.isLive(), running: window.__afterglow.live.running, toast: document.querySelector('#toast').textContent, tools: !window.__afterglow.control('#live-tools').hidden, play: window.__afterglow.control('#play').disabled }));
  assert.ok(system.live && system.running, `system audio did not start: ${system.toast}`);
  assert.ok(system.tools && system.play);
  await control(page, '#live-toggle').click();
  assert.equal(await page.evaluate(() => window.__afterglow.isLive()), false);
  checks.push('System audio starts automatically; Go live can stop and restart loopback capture');

  // 2. A synthetic set, streamed live in real time.
  const encoded = Buffer.from(samples.buffer).toString('base64');
  await page.evaluate(async encoded => {
    const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0)), samples = new Float32Array(bytes.buffer);
    const context = new AudioContext(), buffer = context.createBuffer(1, samples.length, 11025);
    buffer.copyToChannel(samples, 0);
    const source = context.createBufferSource(), destination = context.createMediaStreamDestination();
    source.buffer = buffer; source.connect(destination);
    await context.resume();
    await window.__afterglow.goLive(destination.stream);
    source.start();
    const trace = window.__liveTrace = [];
    const started = performance.now();
    window.__liveTimer = setInterval(() => {
      const { live, stage, getAnalysis } = window.__afterglow, a = live.analyzer, data = getAnalysis();
      trace.push({ wall: (performance.now() - started) / 1000, time: live.time(), bpm: a.clock ? 60 / a.clock.period : 0, drops: a.drops.map(d => ({ time: d.time, confirmed: d.confirmed })), expected: data.expected?.[0]?.time ?? null, segments: stage.director?.sequence.length ?? 0, role: stage.danceState.role, move: stage.danceState.move, release: stage.danceState.release, fps: stage.fps, subtitle: window.__afterglow.control('#track-subtitle').textContent });
    }, 250);
  }, encoded);
  await page.waitForTimeout(samples.length / 11025 * 1000 + 1500);
  const result = await page.evaluate(() => { clearInterval(window.__liveTimer); return { trace: window.__liveTrace, markers: window.__afterglow.settings.root.querySelectorAll('#drop-markers i').length, subtitle: window.__afterglow.control('#track-subtitle').textContent, strip: window.__afterglow.settings.root.querySelectorAll('#routine-strip [data-time]').length }; });
  await page.screenshot({ path: 'artifacts/live/live-drop.png' });
  const last = result.trace.at(-1), locked = result.trace.find(t => t.bpm);
  assert.ok(locked && locked.time < 12, `tempo locked at ${locked?.time}`);
  assert.ok(Math.abs(last.bpm - bpm) < 1.5, `tempo ${last.bpm}`);
  checks.push(`Tempo locked ${locked.time.toFixed(1)} s in, ${last.bpm.toFixed(1)} BPM`);
  // The prediction heard just before the drop (song time starts at the first sound, a fraction early).
  const predicted = result.trace.findLast(t => t.expected !== null && t.time < dropAt - .3);
  // Before the gap the phrase line is an estimate (within two counts); the gap itself pins it.
  assert.ok(predicted && Math.abs(predicted.expected - dropAt) < period * 2.1, `build predicted ${predicted?.expected} for ${dropAt}`);
  const early = result.trace.find(t => t.expected !== null);
  checks.push(`Build recognized ${(dropAt - early.time).toFixed(1)} s before the drop; ${(dropAt - predicted.time).toFixed(1)} s out it expected the drop within ${Math.abs(predicted.expected - dropAt).toFixed(2)} s`);
  const fired = result.trace.find(t => t.drops.length);
  assert.ok(fired && Math.abs(fired.drops[0].time - dropAt) < period * .7, `drop placed at ${fired?.drops[0]?.time} for ${dropAt}`);
  assert.ok(fired.time - dropAt < period * 1.5 + .3, `drop noticed ${fired.time - dropAt} s late`);
  assert.equal(last.drops.length, 1); assert.ok(last.drops[0].confirmed);
  assert.ok(result.trace.some(t => t.time > dropAt && t.time < dropAt + 2 && t.release > .3), 'no release on the drop');
  checks.push(`Drop fired ${(fired.time - dropAt).toFixed(2)} s after it landed (sampled every 0.25 s), counted once and confirmed`);
  assert.ok(result.trace.filter(t => t.time > 10).every(t => t.segments > 0) && new Set(result.trace.map(t => t.move)).size >= 4);
  assert.ok(result.markers === 1 && result.strip > 4 && result.trace.some(t => t.time > dropAt + 1 && /· 1 drop$/.test(t.subtitle)), JSON.stringify({ ...result, trace: undefined }));
  assert.match(result.subtitle, /Waiting for sound/);
  const fps = result.trace.filter(t => t.fps).map(t => t.fps).sort((a, b) => a - b);
  checks.push('The studio shows the live drop count while music plays, and waits calmly when it stops');
  checks.push(`Live replanning kept dancing (${new Set(result.trace.map(t => t.move)).size} moves), timeline shows the drop, median ${fps[fps.length >> 1]} FPS`);

  // The second overlay dancer follows the live score and clock.
  await setView(page, 'desktop');
  const second = await addDancer(app, page, 'leon');
  second.on('pageerror', e => errors.push(`dancer 2: ${e.message}`));
  await second.waitForFunction(() => window.__afterglow?.getAnalysis()?.live && window.__afterglow.stage.director?.sequence.length, null, { timeout: 60000 });
  const duet = await second.evaluate(() => { const a = window.__afterglow.getAnalysis(); return { drops: a.drops.length, clock: !!a.clock, time: window.__afterglow.getTime(), frames: a.energy.length }; });
  const leadTime = await page.evaluate(() => window.__afterglow.live.time());
  assert.ok(duet.drops === 1 && duet.clock && duet.frames > 0 && Math.abs(duet.time - leadTime) < 1, JSON.stringify({ duet, leadTime }));
  checks.push('The second overlay dancer receives the live score (with its drop) and follows the live clock');
  await control(page, '#second-dancer').uncheck();
  await setView(page, 'stage');
  await page.waitForFunction(() => !window.__afterglow.stage.overlayMode);

  // 3. Manual correction and a new song.
  const manual = await page.evaluate(() => {
    const { live } = window.__afterglow, a = live.analyzer;
    document.dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyD', shiftKey: true }));
    const removed = a.dropCount;
    document.dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyD' }));
    const marked = a.dropCount, manual = a.drops.at(-1)?.manual;
    document.dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyN' }));
    return { removed, marked, manual, reset: a.dropCount, session: a.session };
  });
  assert.deepEqual([manual.removed, manual.marked, manual.manual, manual.reset], [0, 1, true, 0]);
  checks.push('D marks a drop, Shift+D removes one, N starts a new song');

  // 4. Back to file playback.
  await control(page, '#live-toggle').click();
  await loadSong(page);
  await page.waitForFunction(() => window.__afterglow.getAnalysis() && !window.__afterglow.getAnalysis().live, null, { timeout: 90000 });
  const file = await page.evaluate(() => ({ live: window.__afterglow.isLive(), play: window.__afterglow.control('#play').disabled, drops: window.__afterglow.getAnalysis().drops.length }));
  assert.ok(!file.live && !file.play && file.drops >= 1);
  checks.push('Loading a track after live mode restores file playback and its full-song plan');
  assert.deepEqual(errors, []);
  await writeFile('artifacts/live/results.json', JSON.stringify({ checks, trace: result.trace.filter((_, i) => i % 4 === 0) }, null, 2));
  console.log(checks.map(c => `✓ ${c}`).join('\n'));
} finally { await app.close(); }
