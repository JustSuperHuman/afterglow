import { moveCatalog } from '../src/moves.mjs';
import { _electron as electron } from 'playwright';
import { control, dancerWindow, loadSong } from './app-windows.mjs';
import { writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [];
try {
  const page = await dancerWindow(app);
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  await page.evaluate(() => window.__afterglow.stage.ready);
  await loadSong(page, 'tNHXDNaNqsU');
  await page.waitForFunction(() => window.__afterglow.getAnalysis()?.choreography?.length && !window.__afterglow.isLive(), null, { timeout: 90000 });
  const automatic = await page.evaluate(() => window.__afterglow.stage.director.sequence.map(s => s.label));
 await control(page, '[data-style="jumpstyle"]').click();
  const result = await page.evaluate(() => {
    const { stage, getAnalysis, sampleAt } = window.__afterglow, data = getAnalysis();
    const color = time => { stage.render(time, sampleAt(data, time)); return stage.colorA.toArray(); };
    const first = color(10), later = color(50); color(100); const repeated = color(10);
    stage.settings.colorMode = 'locked'; const fixed = color(10), fixedLater = color(50); stage.settings.colorMode = 'phrase';
    const motions = [...new Set(stage.director.sequence.filter(s => s.end - s.start > 1.5).map(s => s.motion))].slice(0, 3);
    const moves = motions.map(motion => {
      const segment = stage.director.sequence.find(s => s.motion === motion && s.end - s.start > 1.5);
      if (!segment) return { motion, missing: true };
      const poses = [], times = [], feet = [];
      for (let i = 0; i < 9; i++) {
        const time = segment.start + .6 + i * Math.min(.125, (segment.end - segment.start - 1.2) / 8);
        stage.render(time, sampleAt(data, time));
        times.push(time); poses.push(stage.rig.get('hips').node.quaternion.toArray());
        feet.push(...['leftfoot', 'rightfoot', 'lefttoebase', 'righttoebase'].map(key => stage.rig.get(key).node.matrixWorld.elements[13]));
      }
      return { motion, name: segment.label, start: segment.start, end: segment.end, times, poses, minimumFoot: Math.min(...feet) };
    });
    return { first, later, repeated, fixed, fixedLater, moves, clips: stage.actions.length, names: stage.actions.map(a => a.getClip().name), routine: stage.director.sequence.map(s => s.label) };
  });
  assert.equal(result.clips, moveCatalog.length);
  assert.notDeepEqual(result.first, result.later); assert.deepEqual(result.first, result.repeated); assert.deepEqual(result.fixed, result.fixedLater);
  for (const move of result.moves) { assert.ok(!move.missing, JSON.stringify(move)); assert.ok(move.minimumFoot > -.08); assert.notDeepEqual(move.poses[0], move.poses[3]); }
  assert.ok(result.moves.length > 0);
  assert.ok([...automatic, ...result.names, ...result.routine].every(name => !/booty shake|twerk/i.test(name)));
  for (const move of result.moves) for (const [index, time] of move.times.filter((_, i) => i % 4 === 0).entries()) {
    await page.evaluate(time => window.__afterglow.audio.seek(time), time); await page.waitForTimeout(100);
    await page.locator('#stage-shell').screenshot({ path: `artifacts/dance-${move.motion}-${index}.png` });
  }
 await control(page, '#color-mode').selectOption('spectrum');
  assert.equal(await page.evaluate(() => window.__afterglow.stage.settings.colorMode), 'spectrum');
  assert.deepEqual(errors, []);
  await writeFile('artifacts/dance-colors-verification.json', JSON.stringify({ automatic, ...result, errors }, null, 2));
  console.log(JSON.stringify({ automatic, ...result, moves: result.moves.map(({ poses, ...rest }) => rest), errors }));
} finally { await app.close(); }
