// Close-up shoulder review of Mr. Color in the Electron/Three.js stage at chosen dance times.
//   node scripts/review-color-dan-web.mjs [label] -> artifacts/mr-color-dan-rebuild/web-review/<label>-<time>-<view>.png
import { _electron as electron } from 'playwright';
import { dancerWindow, loadSong } from './app-windows.mjs';
import { mkdir, writeFile } from 'node:fs/promises';

const label = process.argv[2] ?? 'v3';
const out = 'artifacts/mr-color-dan-rebuild/web-review';
await mkdir(out, { recursive: true });
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env, timeout: 60000 });
try {
  const page = await dancerWindow(app);
  await page.waitForFunction(() => window.__afterglow?.stage?.model);
  await page.evaluate(() => window.__afterglow.stage.ready);
  await loadSong(page);
  await page.waitForFunction(() => !window.__afterglow.isLive() && window.__afterglow.audio.duration > 70 && !!window.__afterglow.getAnalysis(), null, { timeout: 120000 });
  await page.evaluate(() => window.__afterglow.stage.loadCharacter('mr-color'));
  for (const time of [3, 12, 24, 38.9, 47, 60, 70, 90]) {
    for (const view of ['front', 'back', 'left', 'right']) {
      const data = await page.evaluate(([time, view]) => {
        const { stage, getAnalysis, sampleAt } = window.__afterglow;
        stage.setRecording(true); stage.render(time, sampleAt(getAnalysis(), time));
        const chest = stage.model.getObjectByName('Spine2'), target = chest.getWorldPosition(chest.position.clone());
        const yaw = { front: 0, back: Math.PI, left: -Math.PI / 2.4, right: Math.PI / 2.4 }[view];
        const facing = stage.performer.getWorldQuaternion(chest.quaternion.clone());
        const offset = target.clone().set(Math.sin(yaw), .12, Math.cos(yaw)).multiplyScalar(1.9).applyQuaternion(facing);
        const camera = stage.camera.clone(); camera.fov = 30; camera.aspect = stage.renderer.domElement.width / stage.renderer.domElement.height;
        camera.position.copy(target).add(offset); camera.lookAt(target); camera.updateProjectionMatrix(); camera.updateMatrixWorld();
        stage.portrait(camera);
        return stage.renderer.domElement.toDataURL('image/png');          // same task: before the stage repaints
      }, [time, view]);
      await writeFile(`${out}/${label}-${String(time).replace('.', '_')}-${view}.png`, Buffer.from(data.split(',')[1], 'base64'));
    }
  }
  console.log('REVIEW DONE', out);
} finally { await app.close(); }
