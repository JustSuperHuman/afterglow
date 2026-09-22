import { motionCatalog } from '../src/motions.mjs';
import { _electron as electron } from 'playwright';
import { writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env, timeout: 60000 });
const errors = [], results = [];
try {
  const page = await app.firstWindow();
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
  await page.waitForFunction(() => window.__afterglow?.stage?.model);
  await page.evaluate(() => window.__afterglow.stage.ready);
  await page.locator('#demo').click();
  await page.waitForFunction(() => !!window.__afterglow.getAnalysis(), null, { timeout: 120000 });
  await page.evaluate(() => window.__afterglow.audio.seek(70));
  await page.locator('#cast-open').click();
  const ids = await page.locator('[data-character]').evaluateAll(nodes => nodes.map(n => n.dataset.character));
  assert.equal(ids.length, 20);
  await page.screenshot({ path: 'artifacts/character-gallery.png' });
  for (const id of ids) {
    await page.locator(`[data-character="${id}"]`).click();
    await page.waitForFunction(id => window.__afterglow.stage.characterId === id || /incompatible|could not|failed/i.test(document.querySelector('#character-feedback').textContent), id, { timeout: 45000 });
    assert.equal(await page.evaluate(() => window.__afterglow.stage.characterId), id, await page.locator('#character-feedback').textContent());
    const result = await page.evaluate(id => {
      const { stage, audio, getAnalysis, sampleAt } = window.__afterglow;
      const a = getAnalysis(), positions = [], snapshots = [];
      for (const time of [3, 38.9, 60, 70, 90]) {
        stage.render(time, sampleAt(a, time));
        const quaternions = [...stage.rig.values()].flatMap(b => b.node.quaternion.toArray());
        if (quaternions.some(v => !Number.isFinite(v))) throw Error(`${id}: nonfinite pose`);
        positions.push(stage.performer.position.y); snapshots.push(quaternions);
      }
      let skinned = 0, textured = 0;
      stage.model.traverse(o => { if (o.isSkinnedMesh) skinned++; if (o.material?.map?.image) textured++; });
      const movement = Math.max(...snapshots[0].map((v, i) => Math.abs(v - snapshots[3][i])));
      return { id, bones: stage.rig.size, clips: stage.actions.length, skinned, textured, movement, groundedPositions: positions, time: audio.time, motionSource: stage.motionSource };
    }, id);
    assert.equal(result.clips, motionCatalog.length); assert.ok(result.bones >= 20); assert.ok(result.skinned > 0); assert.ok(result.movement > .05); assert.equal(result.time, 70); assert.equal(result.motionSource, 'Shared mocap');
    assert.ok(result.groundedPositions.every(y => Math.abs(y) < .8), `${id}: implausible ground displacement`);
    await page.locator('#dialog-close').click();
    await page.waitForTimeout(150);
    await page.locator('#stage-shell').screenshot({ path: `artifacts/character-${id}.png` });
    await page.locator('#cast-open').click();
    results.push(result); console.log(JSON.stringify(result));
  }
  await page.locator('#dialog-close').click();
  const race = await page.evaluate(async () => { const s = window.__afterglow.stage; const result = await Promise.all([s.loadCharacter('amy'), s.loadCharacter('chibi-idle')]); return { result, id: s.characterId }; });
  assert.deepEqual(race, { result: [false, true], id: 'chibi-idle' });
  // Invalid unrigged import must keep the previous live character and clips.
  const failure = await page.evaluate(async expectedMotionCount => {
    const s = window.__afterglow.stage, before = s.model;
    const json = JSON.stringify({ asset: { version: '2.0' }, scenes: [{ nodes: [0] }], nodes: [{ name: 'Static mesh' }], scene: 0 });
    try { await s.importModel(new File([json], 'static.glb')); return false; }
    catch { return s.model === before && s.actions.length === expectedMotionCount; }
  }, motionCatalog.length);
  assert.equal(failure, true);
  await page.evaluate(() => window.__afterglow.audio.seek(3));
  await page.waitForTimeout(100); await page.locator('#stage-shell').screenshot({ path: 'artifacts/chibi-quiet.png' });
  await page.evaluate(() => window.__afterglow.audio.seek(39));
  await page.waitForTimeout(100); await page.locator('#stage-shell').screenshot({ path: 'artifacts/chibi-dance.png' });
  await writeFile('artifacts/character-verification.json', JSON.stringify({ results, race, failedImportPreservedCharacter: failure, errors }, null, 2));
  assert.deepEqual(errors, []);
} finally { await app.close(); }
