import { _electron as electron } from 'playwright';
import { stat, writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
import path from 'node:path';

const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env });
const output = path.resolve(`artifacts/buildup-release-${Date.now()}.webm`), errors = [];
try {
  const page = await app.firstWindow();
  page.on('pageerror', error => errors.push(error.message));
  await page.waitForFunction(() => window.__afterglow?.stage?.model);
  await page.evaluate(() => window.__afterglow.stage.ready);
  await page.locator('#demo').click();
  await page.waitForFunction(() => !!window.__afterglow.getAnalysis(), null, { timeout: 90000 });
  await page.locator('#quality').selectOption('balanced');
  await page.locator('#fullscreen').click();
  await page.waitForTimeout(400);
  await app.evaluate(({ dialog }, output) => { dialog.showSaveDialog = async () => ({ canceled: false, filePath: output }); }, output);
  const result = await page.evaluate(async () => {
    const { stage, audio, getAnalysis } = window.__afterglow;
    const impact = getAnalysis().cues.find(c => c.type === 'impact').time;
    const start = Math.max(0, impact - 12), end = impact + 10;
    await audio.seek(start);
    const stream = stage.renderer.domElement.captureStream(60);
    audio.recording.stream.getAudioTracks().forEach(track => stream.addTrack(track));
    const recorder = new MediaRecorder(stream, { mimeType: 'video/webm;codecs=vp9,opus', videoBitsPerSecond: 16000000, audioBitsPerSecond: 192000 });
    const chunks = [], fps = [], roles = new Set();
    recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
    const done = new Promise((resolve, reject) => {
      recorder.onerror = reject;
      recorder.onstop = async () => {
        stream.getVideoTracks().forEach(track => track.stop());
        try { resolve(await window.desktop.saveVideo(new Uint8Array(await new Blob(chunks).arrayBuffer()))); } catch (error) { reject(error); }
      };
    });
    recorder.start(1000); await audio.play();
    await new Promise(resolve => {
      const poll = () => { fps.push(stage.fps); roles.add(stage.danceState.role); if (audio.time >= end) resolve(); else setTimeout(poll, 200); }; poll();
    });
    audio.pause(); recorder.stop(); const saved = await done;
    return { saved, start, end, impact, renderer: stage.rendererName, meanFps: fps.reduce((a, b) => a + b, 0) / fps.length, minimumFps: Math.min(...fps.filter(n => n > 0)), roles: [...roles] };
  });
  assert.ok(result.saved); assert.ok((await stat(output)).size > 100000);
  assert.ok(result.roles.includes('suspense') && result.roles.includes('impact'));
  await page.locator('#exit-immersive').click();
  await page.screenshot({ path: 'artifacts/choreography-studio.png' });
  await writeFile('artifacts/choreography-preview.json', JSON.stringify({ ...result, output, errors }, null, 2));
  assert.deepEqual(errors, []); console.log(JSON.stringify({ ...result, output }));
} finally { await app.close(); }
