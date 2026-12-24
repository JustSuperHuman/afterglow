// Skin matrices of every joint of a Color dancer's Body at one dance time, as the Three.js stage poses them.
//   node scripts/dump-color-pose-web.mjs <character> <time> -> artifacts/color-shoulders/<character>/web/pose-<time>.json
// Each matrix is bone.matrixWorld * boneInverse (column-major, as three stores it), plus the morph influences.
import { _electron as electron } from 'playwright';
import { dancerWindow, loadSong } from './app-windows.mjs';
import { mkdir, writeFile } from 'node:fs/promises';

const character = process.argv[2] ?? 'mr-color', time = Number(process.argv[3] ?? 24);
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
  const pose = await page.evaluate(time => {
    const { stage, getAnalysis, sampleAt } = window.__afterglow;
    let mesh; stage.model.traverse(o => { if (o.isSkinnedMesh && o.geometry.getAttribute('_dqs') && o.morphTargetDictionary && !mesh) mesh = o; });
    stage.render(time, sampleAt(getAnalysis(), time));
    stage.renderer.render(stage.scene, stage.camera);                     // run the per-frame hooks (helper joints, correctives)
    const sk = mesh.skeleton, M = mesh.matrixWorld.constructor;
    const joints = Object.fromEntries(sk.bones.map((b, i) => [b.name, new M().multiplyMatrices(b.matrixWorld, sk.boneInverses[i]).elements.slice()]));
    const morphs = Object.fromEntries(Object.entries(mesh.morphTargetDictionary).map(([k, i]) => [k, mesh.morphTargetInfluences[i]]));
    return { time, joints, morphs, bindMatrix: mesh.bindMatrix.elements.slice(), meshWorld: mesh.matrixWorld.elements.slice() };
  }, time);
  await writeFile(`${out}/pose-${time}.json`, JSON.stringify(pose));
  console.log('POSE', Object.keys(pose.joints).length, 'joints', JSON.stringify(pose.morphs));
} finally { await app.close(); }
