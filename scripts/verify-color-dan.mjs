// Mr. Color v3 in the Electron/Three.js stage: dual-quaternion shoulders, CC4 helper joints and the keyed
// lowered-arm correctives are live, and dance frames render. Screenshots: artifacts/mr-color-dan-rebuild/web/.
import { _electron as electron } from 'playwright';
import { dancerWindow, loadSong } from './app-windows.mjs';
import { mkdir, writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';

const out = 'artifacts/mr-color-dan-rebuild/web';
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
  assert.ok(await page.evaluate(() => window.__afterglow.stage.loadCharacter('mr-color')), 'Mr. Color did not load');
  const report = await page.evaluate(() => {
    const { stage, getAnalysis, sampleAt } = window.__afterglow;
    const a = getAnalysis(), body = [], frames = [];
    stage.model.traverse(o => { if (o.isSkinnedMesh && o.geometry.getAttribute('_dqs')) body.push(o); });
    const morph = body.find(m => m.morphTargetDictionary && 'ArmPoseLeftDown' in m.morphTargetDictionary);
    for (const time of [3, 12, 24, 38.9, 47, 60, 70, 90]) {
      stage.render(time, sampleAt(a, time));
      const d = morph.morphTargetDictionary, w = morph.morphTargetInfluences;
      frames.push({ time, leftA: w[d.ArmPoseLeftA], leftDown: w[d.ArmPoseLeftDown], rightA: w[d.ArmPoseRightA], rightDown: w[d.ArmPoseRightDown] });
    }
    const keys = body.flatMap(m => (Array.isArray(m.material) ? m.material : [m.material]).map(x => x.customProgramCacheKey()));
    const twist = stage.model.getObjectByName('CC_Base_L_UpperarmTwist01');
    return { meshes: body.length, dqsMax: Math.max(...body[0].geometry.getAttribute('_dqs').array), keys, frames,
      wrapped: body[0].skeleton.userData?.afterglowCc4Helpers ?? 0, twist: !!twist };
  });
  console.log(JSON.stringify({ meshes: report.meshes, dqsMax: report.dqsMax, wrapped: report.wrapped, twist: report.twist, frames: report.frames }, null, 1));
  assert.ok(report.meshes >= 4, 'Body primitives with _dqs are missing');
  assert.ok(report.keys.every(k => /dual-quaternion/.test(k)), 'Dual-quaternion shader patch missing');
  assert.ok(report.wrapped >= 12 && report.twist, 'CC4 helper joints are not driven');
  assert.ok(report.frames.some(f => f.leftDown > .3 || f.rightDown > .3), 'Lowered-arm correctives never engaged');
  for (const time of [3, 24, 47, 70]) {
    await page.evaluate(time => { const { stage, getAnalysis, sampleAt } = window.__afterglow; stage.render(time, sampleAt(getAnalysis(), time)); }, time);
    await page.waitForTimeout(150);
    await page.screenshot({ path: `${out}/mr-color-${time}.png` });
  }
  await writeFile(`${out}/report.json`, JSON.stringify({ ...report, errors }, null, 1));
  assert.deepEqual(errors.filter(e => !/favicon/i.test(e)), [], 'Console errors: ' + errors.join('\n'));
  console.log('PASS Mr. Color v3 web stage');
} finally { await app.close(); }
