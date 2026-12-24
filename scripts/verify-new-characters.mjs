import { moveCatalog } from '../src/moves.mjs';
import { _electron as electron } from 'playwright';
import { dancerWindow, loadSong } from './app-windows.mjs';
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
await mkdir('artifacts/new-characters', { recursive: true });
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [], results = [];
try {
  const page = await dancerWindow(app); page.on('pageerror', e => errors.push(e.message));
  await page.waitForFunction(() => window.__afterglow?.stage?.model);
  await page.evaluate(() => window.__afterglow.stage.ready);
  await loadSong(page); await page.waitForFunction(() => !window.__afterglow.isLive() && window.__afterglow.getAnalysis());
  await page.setViewportSize({ width: 500, height: 700 });
  await page.evaluate(() => {
    const style=document.createElement('style');
    style.textContent='body *{visibility:hidden!important}#stage-shell,#stage-shell canvas{visibility:visible!important}html,body{overflow:hidden!important;background:transparent!important}#stage-shell{position:fixed!important;inset:0!important;width:500px!important;height:700px!important;max-height:none!important;z-index:9999;border:0;border-radius:0;background:transparent!important}#stage-shell>:not(#stage),#stage-shell:after{display:none!important}';
    document.head.append(style);
    const s=window.__afterglow.stage;s.setOverlay(true);s.overlayPerformerOnly=true;s.settings.camera='locked';s.resize();
  });
  for (const id of (process.env.AFTERGLOW_NEW_CHARACTERS?.split(',') ?? ['grace', 'leon'])) {
    await page.evaluate(id => window.__afterglow.stage.loadCharacter(id), id);
    await page.waitForFunction(() => !window.__afterglow.isLive() && window.__afterglow.getAnalysis());
    const stats = await page.evaluate(() => {
      const { stage, getAnalysis, sampleAt } = window.__afterglow;
      let skinned = 0, textured = 0, vertices = 0;
      stage.model.traverse(o => { if (o.isSkinnedMesh) { skinned++; vertices += o.geometry.attributes.position.count; } for (const m of (Array.isArray(o.material) ? o.material : [o.material])) if (m?.map) textured++; });
      const poses = []; let minimumFoot = Infinity;
      for (const time of [3, 20, 40, 70, 110]) {
        stage.render(time, sampleAt(getAnalysis(), time));
        poses.push([...stage.rig.values()].flatMap(b => b.node.quaternion.toArray()));
        for (const key of ['leftfoot', 'rightfoot']) minimumFoot = Math.min(minimumFoot, stage.rig.get(key).node.matrixWorld.elements[13]);
      }
      return { id: stage.characterId, bones: stage.rig.size, clips: stage.actions.length, skinned, textured, vertices, minimumFoot, finite: poses.every(p => p.every(Number.isFinite)), movement: Math.max(...poses[0].map((v, i) => Math.abs(v - poses[3][i]))) };
    });
    assert.equal(stats.clips, moveCatalog.length); assert.ok(stats.skinned > 0); if(id !== 'hornet') assert.ok(stats.textured > 0); assert.ok(stats.finite); assert.ok(stats.movement > .05); assert.ok(stats.minimumFoot > -.08);
    for (const time of [3, 40, 70]) {
      await page.evaluate(time => window.__afterglow.audio.seek(time), time);
      await page.waitForTimeout(120);
      await page.screenshot({ path: `artifacts/new-characters/${id}-${time}.png`, omitBackground: true });
      // Gallery pictures are only redrawn on request: `--thumbs`.
      if (time === 3 && process.argv.includes('--thumbs')) await page.screenshot({ path: `assets/public/models/thumbs/${id}.png`, omitBackground: true });
    }
    results.push(stats); console.log(JSON.stringify(stats));
  }
  assert.deepEqual(errors, []);
  await writeFile('artifacts/new-characters/verification.json', JSON.stringify({ results, errors }, null, 2));
} finally { await app.close(); }
