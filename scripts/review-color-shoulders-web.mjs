// Shoulder close-ups of a Color dancer in the Electron/Three.js stage at chosen dance times.
//   node scripts/review-color-shoulders-web.mjs <mr-color|ms-color> [label] [times=3,12,24,38.9,47,60,70,90] [views=front,back,left,right] [--any-model]
//   -> artifacts/color-shoulders/<character>/web/<label>-<time>-<view>.png
// Checks that the dual-quaternion shoulders, the CC4 helper joints and the arms-down corrective are live.
import { _electron as electron } from 'playwright';
import { dancerWindow, loadSong } from './app-windows.mjs';
import { mkdir, writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';

const character = process.argv[2] ?? 'mr-color', label = process.argv[3] ?? 'stage';
const times = (process.argv[4] ?? '3,12,24,38.9,47,60,70,90').split(',').map(Number);
const views = (process.argv[5] ?? 'front,back,left,right').split(',');
const out = `artifacts/color-shoulders/${character}/web`;
await mkdir(out, { recursive: true });
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env, timeout: 60000 });
const errors = [];
try {
  const page = await dancerWindow(app);
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
  await page.waitForFunction(() => window.__afterglow?.stage?.model);
  await page.evaluate(() => window.__afterglow.stage.ready);
  await loadSong(page);
  await page.waitForFunction(() => !window.__afterglow.isLive() && window.__afterglow.audio.duration > 70 && !!window.__afterglow.getAnalysis(), null, { timeout: 120000 });
  assert.ok(await page.evaluate(id => window.__afterglow.stage.loadCharacter(id), character), `${character} did not load`);
  const report = await page.evaluate(times => {
    const { stage, getAnalysis, sampleAt } = window.__afterglow;
    const body = [], frames = [];
    stage.model.traverse(o => { if (o.isSkinnedMesh && o.geometry.getAttribute('_dqs')) body.push(o); });
    const morph = body.find(m => m.morphTargetDictionary && 'ArmPoseLeftDown' in m.morphTargetDictionary);
    for (const time of times) {
      stage.render(time, sampleAt(getAnalysis(), time));
      const d = morph?.morphTargetDictionary, w = morph?.morphTargetInfluences;
      frames.push({ time, left: w?.[d.ArmPoseLeftDown], right: w?.[d.ArmPoseRightDown] });
    }
    const keys = body.flatMap(m => (Array.isArray(m.material) ? m.material : [m.material]).map(x => x.customProgramCacheKey()));
    return { meshes: body.length, dqsMax: body.length ? Math.max(...body[0].geometry.getAttribute('_dqs').array) : 0, keys, frames, morph: !!morph,
      helpers: body[0]?.skeleton.userData?.afterglowCc4Helpers ?? 0 };
  }, times);
  console.log(JSON.stringify({ meshes: report.meshes, dqsMax: report.dqsMax, helpers: report.helpers, frames: report.frames }));
  if (!process.argv.includes('--any-model')) {                              // --any-model: render an older build for comparison
    assert.ok(report.meshes >= 1 && report.morph, 'Body with _dqs and the arms-down corrective is missing');
    assert.ok(report.keys.every(k => /dual-quaternion/.test(k)), 'Dual-quaternion shader patch missing');
    assert.ok(report.helpers >= 12, 'CC4 helper joints are not driven');
  }
  for (const time of times) for (const view of views) {
    const data = await page.evaluate(([time, view]) => {
      const { stage, getAnalysis, sampleAt } = window.__afterglow;
      stage.setRecording(true); stage.render(time, sampleAt(getAnalysis(), time));
      const chest = stage.model.getObjectByName('Spine2'), target = chest.getWorldPosition(chest.position.clone());
      const yaw = { front: 0, back: Math.PI, left: -Math.PI / 2.4, right: Math.PI / 2.4, wide: 0 }[view];
      const facing = stage.performer.getWorldQuaternion(chest.quaternion.clone());
      const offset = target.clone().set(Math.sin(yaw), .12, Math.cos(yaw)).multiplyScalar(view === 'wide' ? 3.6 : 1.9).applyQuaternion(facing);
      const camera = stage.camera.clone(); camera.fov = 30; camera.aspect = stage.renderer.domElement.width / stage.renderer.domElement.height;
      camera.position.copy(target).add(offset); camera.lookAt(target); camera.updateProjectionMatrix(); camera.updateMatrixWorld();
      stage.portrait(camera);
      return stage.renderer.domElement.toDataURL('image/png');            // same task: before the stage repaints
    }, [time, view]);
    await writeFile(`${out}/${label}-${String(time).replace('.', '_')}-${view}.png`, Buffer.from(data.split(',')[1], 'base64'));
  }
  assert.deepEqual(errors.filter(e => !/favicon/i.test(e)), [], 'Console errors: ' + errors.join('\n'));
  console.log('REVIEW DONE', out);
} finally { await app.close(); }
