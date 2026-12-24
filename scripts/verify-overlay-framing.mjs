import { _electron as electron } from 'playwright';
import { dancerWindow, loadSong, setView } from './app-windows.mjs';
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
await mkdir('artifacts/overlay-framing', { recursive: true });
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [], reports = [];
try {
  const page = await dancerWindow(app);
  page.on('pageerror', e => errors.push(e.message));
  await page.waitForFunction(() => window.__afterglow?.stage?.model);
  await page.evaluate(() => window.__afterglow.stage.ready);
  await loadSong(page);
  await page.waitForFunction(() => !window.__afterglow.isLive() && window.__afterglow.getAnalysis());
  await setView(page, 'desktop');
  for (const [width, height] of [[500, 600], [1000, 600], [300, 900], [900, 300], [220, 220], [1000, 1200]]) {
    await page.evaluate(async ({ width, height }) => {
      const f = (await window.desktop.windowMode()).frame;
      window.desktop.resizeStart('se', { x: 0, y: 0 });
      window.desktop.resizeMove({ x: width - f.width, y: height - f.height }); window.desktop.resizeEnd();
    }, { width, height });
    await page.waitForFunction(({ width, height }) => window.__afterglow.stage.overlayFrame?.width === width && window.__afterglow.stage.overlayFrame?.height === height, { width, height });
    const report = await page.evaluate(() => {
      const { stage, getAnalysis, sampleAt } = window.__afterglow, data = getAnalysis();
      stage.resize();
      const events = [...new Map(stage.spectacle.plan.events.map(e => [e.type, e])).values()];
      const times = [0, ...events.map(e => e.time + e.duration * .55)];
      const types = new Set(); let samples = 0, minimumBodyHeight = Infinity, maximumBodyHeight = 0;
      const Vector = stage.camera.position.constructor;
      for (const camera of ['director', 'orbit', 'locked']) {
        stage.settings.camera = camera;
        for (const time of times) {
          let reference;
          for (const mode of ['performer', 'soft', 'scene']) {
            stage.overlayPerformerOnly = mode === 'performer'; stage.overlaySoftExplosions = mode === 'soft';
            stage.render(time, sampleAt(data, time)); stage.scene.updateMatrixWorld(true);
            const projectedRig = [...stage.rig.values()].flatMap(b => b.node.getWorldPosition(new Vector()).project(stage.camera).toArray());
            const state = JSON.stringify([stage.camera.matrixWorld.elements, stage.camera.projectionMatrix.elements, projectedRig]);
            if (reference && state !== reference) throw new Error(`Dancer framing changed in ${mode} at ${time} with ${camera}`);
            reference = state; samples++;
            stage.spectacle.state.active.forEach(e => types.add(e.type));
            if (mode === 'scene' && camera === 'locked') {
              const bottom = new Vector(0, 0, 0).project(stage.camera), top = new Vector(0, 2.5, 0).project(stage.camera);
              const bodyHeight = Math.abs(top.y - bottom.y) * innerHeight / 2;
              minimumBodyHeight = Math.min(minimumBodyHeight, bodyHeight); maximumBodyHeight = Math.max(maximumBodyHeight, bodyHeight);
            }
          }
        }
      }
      stage.settings.camera = 'director';
      stage.render(36, sampleAt(data, 36)); const original = stage.camera.matrixWorld.elements.slice();
      stage.render(0, sampleAt(data, 0)); stage.render(36, sampleAt(data, 36));
      return { ...stage.overlayFrame, samples, types: [...types], minimumBodyHeight, maximumBodyHeight, deterministic: JSON.stringify(original) === JSON.stringify(stage.camera.matrixWorld.elements), glError: stage.renderer.getContext().getError() };
    });
    assert.equal(report.types.length, 5); assert.ok(report.deterministic); assert.equal(report.glError, 0);
    assert.ok(report.minimumBodyHeight > report.height * .4, 'Effects must not shrink the dancer');
    assert.ok(Math.abs(report.maximumBodyHeight - report.minimumBodyHeight) < .001, 'Locked camera must remain steady across cues');
    reports.push(report);
  }
  assert.ok(Math.abs(reports[5].minimumBodyHeight / reports[0].minimumBodyHeight - 2) < .001, 'Doubling container size must double dancer pixel size');
  await setView(page, 'stage');
  assert.equal(await page.evaluate(() => window.__afterglow.stage.camera.far), 150);
  assert.deepEqual(errors, []);
  await writeFile('artifacts/overlay-framing/results.json', JSON.stringify({ reports, errors }, null, 2));
  console.log(JSON.stringify({ reports, errors }));
} finally { await app.close(); }
