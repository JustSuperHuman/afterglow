// How far the stage turns the shoulder joints of a Color dancer away from the bind pose, relative to the chest.
//   node scripts/measure-color-joints-web.mjs <character> [times]
import { _electron as electron } from 'playwright';
import { dancerWindow, loadSong } from './app-windows.mjs';

const character = process.argv[2] ?? 'mr-color', times = (process.argv[3] ?? '3,12,24,38.9,47,60,70,90').split(',').map(Number);
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env, timeout: 60000 });
try {
  const page = await dancerWindow(app);
  await page.waitForFunction(() => window.__afterglow?.stage?.model);
  await page.evaluate(() => window.__afterglow.stage.ready);
  await loadSong(page);
  await page.waitForFunction(() => !window.__afterglow.isLive() && window.__afterglow.audio.duration > 70 && !!window.__afterglow.getAnalysis(), null, { timeout: 120000 });
  await page.evaluate(id => window.__afterglow.stage.loadCharacter(id), character);
  const rows = await page.evaluate(([times, process_matrices]) => {
    const { stage, getAnalysis, sampleAt } = window.__afterglow;
    let mesh; stage.model.traverse(o => { if (o.isSkinnedMesh && o.geometry.getAttribute('_dqs') && !mesh) mesh = o; });
    const sk = mesh.skeleton, M = stage.model.matrixWorld.constructor, out = [];
    const names = ['Spine2', 'LeftShoulder', 'RightShoulder', 'LeftArm', 'RightArm', 'CC_Base_L_UpperarmTwist01', 'CC_Base_L_UpperarmTwist02', 'CC_Base_L_RibsTwist', 'CC_Base_L_Breast', 'CC_Base_R_UpperarmTwist01', 'CC_Base_R_RibsTwist', 'Neck', 'Spine1'];
    const index = Object.fromEntries(sk.bones.map((b, i) => [b.name, i]));
    for (const time of times) {
      stage.render(time, sampleAt(getAnalysis(), time)); sk.update?.();
      const delta = n => new M().multiplyMatrices(sk.bones[index[n]].matrixWorld, sk.boneInverses[index[n]]);
      const chest = delta('Spine2'), inv = chest.clone().invert(), row = { time };
      for (const n of names) {
        if (!(n in index)) continue;
        const rel = inv.clone().multiply(delta(n)), e = rel.elements;
        const tr = (e[0] + e[5] + e[10]) / Math.cbrt(Math.abs(rel.determinant()) || 1);
        row[n] = Math.round(Math.acos(Math.max(-1, Math.min(1, (tr - 1) / 2))) * 1800 / Math.PI) / 10;
        if (process_matrices) row[n + '_m'] = [e[0], e[4], e[8], e[1], e[5], e[9], e[2], e[6], e[10]].map(v => Math.round(v * 1e5) / 1e5);
      }
      out.push(row);
    }
    return out;
  }, [times, process.argv.includes('--matrices')]);
  for (const r of rows) console.log(JSON.stringify(r));
} finally { await app.close(); }
