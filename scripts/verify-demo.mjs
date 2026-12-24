import { _electron as electron } from 'playwright';
import { control, dancerWindow, loadSong } from './app-windows.mjs';
import { writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
import path from 'node:path';
const id = process.argv[2];
assert.match(id ?? '', /^[A-Za-z0-9_-]{11}$/, 'Supply the demo video ID');
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const executablePath = process.env.AFTERGLOW_PACKAGE_PATH;
const app = await electron.launch(executablePath ? { executablePath: path.resolve(executablePath), args: ['--verify'], env } : { args: ['.', '--verify'], env });
const errors = [];
try {
  const page = await dancerWindow(app);
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  await page.evaluate(() => window.__afterglow.stage.ready);
  await loadSong(page, id);
  await page.waitForFunction(() => !window.__afterglow.isLive() && window.__afterglow.getAnalysis()?.choreography?.length, null, { timeout: 90000 });
  await control(page, '#play').click();
  await page.waitForFunction(() => window.__afterglow.audio.time > 2);
  await control(page, '#play').click();
  const result = await page.evaluate(async () => {
    const { stage, audio, getAnalysis, getTrackName, sampleAt } = window.__afterglow, data = getAnalysis();
    const time = data.cues.find(c => c.type === 'impact')?.time ?? data.duration / 2;
    await audio.seek(time + .5); stage.render(audio.time, sampleAt(data, audio.time));
    return { name: getTrackName(), duration: data.duration, bpm: data.bpm, silent: data.silent, combinations: data.choreography.length, events: stage.spectacle.plan.events.length, time: audio.time, paused: !audio.playing, finitePose: [...stage.rig.values()].every(b => b.node.quaternion.toArray().every(Number.isFinite)) };
  });
  assert.ok(result.duration > 1); assert.ok(!result.silent); assert.ok(result.combinations > 0); assert.ok(result.finitePose); assert.ok(result.paused); assert.deepEqual(errors, []);
  await page.screenshot({ path: `artifacts/demo-${id}.png`, fullPage: true });
  await writeFile(`artifacts/demo-${id}.json`, JSON.stringify({ ...result, executablePath, errors }, null, 2));
  console.log(JSON.stringify(result));
} finally { await app.close(); }
