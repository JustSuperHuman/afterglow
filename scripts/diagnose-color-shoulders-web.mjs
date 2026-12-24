// Isolate a shoulder artefact in the Three.js stage: the same frame with the dual-quaternion share and the
// arms-down corrective switched off in turn.
//   node scripts/diagnose-color-shoulders-web.mjs <character> <time> <view> -> artifacts/color-shoulders/<character>/web/diag-*.png
import { _electron as electron } from 'playwright';
import { dancerWindow, loadSong } from './app-windows.mjs';
import { mkdir, writeFile } from 'node:fs/promises';

const character = process.argv[2] ?? 'mr-color', time = Number(process.argv[3] ?? 24), view = process.argv[4] ?? 'back';
const out = `artifacts/color-shoulders/${character}/web`;
await mkdir(out, { recursive: true });
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env, timeout: 60000 });
try {
  const page = await dancerWindow(app);
  await page.waitForFunction(() => window.__afterglow?.stage?.model);
  await page.evaluate(() => window.__afterglow.stage.ready);
  await loadSong(page);
  await page.waitForFunction(() => !window.__afterglow.isLive() && window.__afterglow.audio.duration > 70 && !!window.__afterglow.getAnalysis(), null, { timeout: 120000 });
  await page.evaluate(id => window.__afterglow.stage.loadCharacter(id), character);
  for (const variant of ['normal', 'linear', 'no-corrective', 'no-normal-map', 'no-shadow']) {
    const data = await page.evaluate(([time, view, variant]) => {
      const { stage, getAnalysis, sampleAt } = window.__afterglow;
      const body = []; stage.model.traverse(o => { if (o.isSkinnedMesh && o.geometry.getAttribute('_dqs')) body.push(o); });
      for (const m of body) {
        const a = m.geometry.getAttribute('_dqs'); m.userData.dqs ??= a.array.slice();
        a.array.set(variant === 'linear' ? new Float32Array(a.array.length) : m.userData.dqs); a.needsUpdate = true;
      }
      stage.render(time, sampleAt(getAnalysis(), time));
      const chest = stage.model.getObjectByName('Spine2'), target = chest.getWorldPosition(chest.position.clone());
      const yaw = { front: 0, back: Math.PI, left: -Math.PI / 2.4, right: Math.PI / 2.4 }[view];
      const facing = stage.performer.getWorldQuaternion(chest.quaternion.clone());
      const offset = target.clone().set(Math.sin(yaw), .12, Math.cos(yaw)).multiplyScalar(1.9).applyQuaternion(facing);
      const camera = stage.camera.clone(); camera.fov = 30; camera.aspect = stage.renderer.domElement.width / stage.renderer.domElement.height;
      camera.position.copy(target).add(offset); camera.lookAt(target); camera.updateProjectionMatrix(); camera.updateMatrixWorld();
      const restore = [];
      if (variant === 'no-corrective') for (const m of body) {
        const before = m.onBeforeRender; restore.push([m, before]);
        m.onBeforeRender = (...args) => { before.apply(m, args); if (m.morphTargetDictionary) for (const k of Object.keys(m.morphTargetDictionary)) if (k.startsWith('ArmPose')) m.morphTargetInfluences[m.morphTargetDictionary[k]] = 0; };
      }
      const maps = [];
      if (variant === 'no-normal-map') for (const m of body) for (const material of Array.isArray(m.material) ? m.material : [m.material]) {
        if (material.normalMap) { maps.push([material, material.normalMap]); material.normalMap = null; material.needsUpdate = true; }
      }
      const casters = [];
      if (variant === 'no-shadow') stage.model.traverse(o => { if (o.isMesh && (o.castShadow || o.receiveShadow)) { casters.push([o, o.castShadow, o.receiveShadow]); o.castShadow = false; o.receiveShadow = false; } });
      stage.portrait(camera);
      const url = stage.renderer.domElement.toDataURL('image/png');
      for (const [o, cast, receive] of casters) { o.castShadow = cast; o.receiveShadow = receive; }
      for (const [m, before] of restore) m.onBeforeRender = before;
      for (const [material, map] of maps) { material.normalMap = map; material.needsUpdate = true; }
      return url;
    }, [time, view, variant]);
    await writeFile(`${out}/diag-${time}-${view}-${variant}.png`, Buffer.from(data.split(',')[1], 'base64'));
  }
  console.log('DIAG DONE');
} finally { await app.close(); }
