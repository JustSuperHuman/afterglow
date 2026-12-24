import { moveCatalog } from '../src/moves.mjs';
import { _electron as electron } from 'playwright';
import { control, dancerWindow, loadSong } from './app-windows.mjs';
import { mkdir, writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import path from 'node:path';
await mkdir('artifacts', { recursive: true });
if (!existsSync('artifacts/import-test.mp3')) {
  const fixture = spawnSync('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-y', '-t', '8', '-i', 'assets/public/audio/0ociyIXY5cA.m4a', '-vn', '-c:a', 'libmp3lame', '-b:a', '192k', 'artifacts/import-test.mp3'], { windowsHide: true });
  assert.equal(fixture.status, 0, 'FFmpeg could not create the MP3 fixture from the bundled demo.');
}
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env, timeout: 60000 });
const errors = [], checks = [];
try {
  const page = await dancerWindow(app);
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
  await page.waitForFunction(() => window.__afterglow?.stage?.model || window.__afterglow?.stage?.modelError, null, { timeout: 60000 });
  let state = await page.evaluate(async () => { const { stage } = window.__afterglow; await stage.ready; return { renderer: stage.rendererName, actions: stage.actions.map(a => ({ name: a.getClip().name, duration: a.getClip().duration })), size: [stage.renderer.domElement.width, stage.renderer.domElement.height], fps: stage.fps, modelError: stage.modelError }; });
  console.log('Renderer:', JSON.stringify(state));
  assert.equal(state.modelError, ''); assert.equal(state.actions.length, moveCatalog.length); checks.push('Bundled rigged character and all catalog dance phrases load');
  await page.screenshot({ path: 'artifacts/studio-idle.png', fullPage: true });
  await loadSong(page);
  await page.waitForFunction(() => !!window.__afterglow.getAnalysis() && !window.__afterglow.isLive(), null, { timeout: 120000 });
  const analyzed = await page.evaluate(() => { const a = window.__afterglow.getAnalysis(); return { bpm: a.bpm, duration: a.duration, confidence: a.confidence, phrases: a.phrases.length, cues: a.cues.length, sections: a.sections, impacts: a.cues.filter(c => c.type === 'impact') }; });
  console.log('Analysis:', JSON.stringify(analyzed));
  assert.ok(analyzed.duration > 200); assert.ok(analyzed.cues > 10); checks.push('Downloaded reference decoded and analyzed in worker');
  await control(page, '#play').click();
  await page.waitForFunction(() => window.__afterglow.audio.time > 1, null, { timeout: 10000 });
  await control(page, '#play').click();
  const before = await page.evaluate(() => window.__afterglow.audio.time);
  await page.waitForTimeout(300);
  assert.ok(Math.abs(await page.evaluate(() => window.__afterglow.audio.time) - before) < .01); checks.push('Playback advances and pause holds audio clock');
  const sample = await page.evaluate(async () => { const { audio, stage, getAnalysis, sampleAt } = window.__afterglow; await audio.seek(70); const data = getAnalysis(), frame = sampleAt(data, audio.time); stage.render(audio.time, frame); return { time: audio.time, pose: stage.actions.map(a => a.time), section: frame.section.kind, energy: frame.energy }; });
  assert.equal(sample.time, 70); checks.push('Seek samples choreography directly from audio time');
  const choreography = await page.evaluate(() => {
    const { stage, getAnalysis, sampleAt } = window.__afterglow;
    const data = getAnalysis();
    const snap = time => { stage.render(time, sampleAt(data, time)); return [...stage.rig.entries()].map(([name, bone]) => [name, ...bone.node.quaternion.toArray()]); };
    const pose = snap(70); for (let i = 0; i < 10; i++) snap(70); const repeated = snap(70); snap(14); const revisited = snap(70);
    // How fast the limbs move, over four seconds.
    const limbs = [...stage.rig.entries()].filter(([name]) => /^(left|right)(arm|forearm|upleg|leg)$/.test(name)).map(([, bone]) => bone.node);
    const liveliness = from => { let last, sum = 0; for (let i = 0; i <= 120; i++) { const time = from + i / 30; stage.render(time, sampleAt(data, time)); const pose = limbs.map(node => node.quaternion.clone()); if (last) pose.forEach((q, j) => { sum += q.angleTo(last[j]); }); last = pose; } return sum / limbs.length / 4; };
    const introSpeed = liveliness(3), dropSpeed = liveliness(60);
    const maximumDifference = (a,b) => Math.max(...a.flatMap((row,i) => row.slice(1).map((value,j) => Math.abs(value-b[i][j+1]))));
    return { repeatedError: maximumDifference(pose,repeated), seekError: maximumDifference(pose,revisited), introSpeed, dropSpeed, jointCount: stage.rig.size };
  });
  console.log('Choreography:', choreography);
  assert.ok(choreography.repeatedError < 1e-5); assert.ok(choreography.seekError < 1e-5); assert.ok(choreography.introSpeed < choreography.dropSpeed * .7, 'the intro is danced calmer than the drop');
  checks.push('Joint accents are deterministic and calm music is danced calmer');
  await page.waitForTimeout(400); await page.screenshot({ path: 'artifacts/studio-reference.png', fullPage: true });
  await control(page, '[data-palette="aurora"]').click();
  assert.equal(await page.evaluate(() => window.__afterglow.stage.settings.palette), 'aurora');
  await control(page, '#layer-foreground').uncheck();
  await page.waitForFunction(() => !window.__afterglow.stage.foreground.visible); checks.push('Palette changes and independent layer toggles');
  await control(page, '#layer-foreground').check();
  await control(page, '#bpm').fill('140'); await control(page, '#offset').fill('0.12'); await control(page, '#apply-timing').click();
  assert.equal(await page.evaluate(() => window.__afterglow.getAnalysis().bpm), 140); checks.push('Manual tempo replans the full timeline');
  await control(page, '[data-palette="ultraviolet"]').click();
  // Test the real canvas/audio MediaRecorder and replace only the native save dialog.
  const recordingPath = path.resolve(`artifacts/recording-test-${Date.now()}.webm`);
  await app.evaluate(({ dialog }, recordingPath) => { dialog.showSaveDialog = async () => ({ canceled: false, filePath: recordingPath }); }, recordingPath);
  await control(page, '#record-start').click();
  await page.waitForFunction(() => window.__afterglow.getRecording() === 'recording');
  await page.waitForFunction(() => window.__afterglow.audio.time > 3);
  await control(page, '#record-start').click();
  await page.waitForFunction(() => /saved|could not|stopped/i.test(document.querySelector('#toast').textContent), null, { timeout: 30000 });
  assert.equal(await page.locator('#toast').textContent(), 'Your video is saved.');
  checks.push('Canvas and audio WebM capture saved through desktop bridge');
 await page.waitForTimeout(300); await page.screenshot({ path: 'artifacts/stage.png' });
  const gpu = await app.evaluate(async ({ app }) => ({ features: app.getGPUFeatureStatus(), info: await app.getGPUInfo('complete') }));
  await writeFile('artifacts/gpu.json', JSON.stringify(gpu, null, 2));
  await page.locator('#audio-file').setInputFiles('artifacts/import-test.mp3');
  await page.waitForFunction(() => window.__afterglow.getAnalysis()?.duration < 10, null, { timeout: 30000 });
  assert.ok(await page.evaluate(() => window.__afterglow.audio.buffer.duration > 7)); checks.push('Actual MP3 import decodes, replaces track and replans');
  await page.evaluate(async () => { const { audio } = window.__afterglow; const play = audio.play(); audio.pause(); await play; });
  assert.equal(await page.evaluate(() => window.__afterglow.audio.playing), false); checks.push('Pause cancels a pending audio start');
  if (existsSync('assets/public/models/hiphop.fbx')) {
    await page.locator('#dance-file').setInputFiles('assets/public/models/hiphop.fbx');
    await page.waitForFunction(() => /^1 dance ready/.test(document.querySelector('#toast').textContent), null, { timeout: 15000 });
    checks.push('FBX dance import retargets onto the default character');
  } else console.log('Optional FBX import check skipped: install assets/public/models/hiphop.fbx to exercise it.');
  await writeFile('artifacts/verification.json', JSON.stringify({ state, analyzed, sample, choreography, recordingPath, checks, errors }, null, 2));
  console.log('Checks:', checks); console.log('Errors:', errors);
  assert.deepEqual(errors, []);
} finally { await app.close(); }
