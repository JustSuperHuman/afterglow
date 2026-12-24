import { danceStyles } from '../src/styles.mjs';
import { moveCatalog } from '../src/moves.mjs';
import { _electron as electron } from 'playwright';
import { dancerWindow, loadSong } from './app-windows.mjs';
import { writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [], results = [];
try {
  const page = await dancerWindow(app);
  page.on('pageerror', e => errors.push(e.message)); page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  await page.evaluate(() => window.__afterglow.stage.ready);
  await loadSong(page); await page.waitForFunction(() => !window.__afterglow.isLive() && window.__afterglow.getAnalysis()?.choreography?.length > 0, null, { timeout: 90000 });
  for (const character of (process.env.AFTERGLOW_VERIFY_CHARACTERS?.split(',') ?? ['debbie', 'mr-color', 'chibi-idle', 'hugh-g-mass', 'grace', 'leon'])) {
    const report = await page.evaluate(async character => {
      const { stage, getAnalysis, sampleAt } = window.__afterglow;
      await stage.loadCharacter(character);
      const data = getAnalysis(), director = stage.director;
      const options = { style: stage.settings.danceStyle, complexity: stage.settings.complexity, fluidity: stage.settings.fluidity, pace: stage.settings.dancePace, jointSync: stage.settings.jointSync };
      const joints = [...stage.rig.entries()].filter(([key]) => /^(hips|spine[12]?|head|neck|left(arm|forearm|upleg|leg|foot)|right(arm|forearm|upleg|leg|foot))$/.test(key));
      const snapshot = time => { director.update(time, sampleAt(data, time), options); return joints.map(([name, bone]) => [name, ...bone.node.quaternion.toArray()]); };
      let previous, maximum = { angle: 0, time: 0, joint: '' }, minimumFoot = Infinity, highestHead = 0;
      const perFrame = [], spikes = [];
      for (let frame = 0; frame <= Math.floor(data.duration * 120); frame++) {
        const time = frame / 120, pose = snapshot(time);
        let peak = 0;
        if (previous) pose.forEach((row, j) => {
          const dot = Math.abs(row.slice(1).reduce((sum, value, k) => sum + value * previous[j][k + 1], 0));
          const angle = 2 * Math.acos(Math.min(1, dot)); peak = Math.max(peak, angle);
          if (angle > maximum.angle) maximum = { angle, time, joint: row[0] };
          if (angle > .45) spikes.push({ time, joint: row[0], angle });
        });
        perFrame.push(peak); previous = pose;
        highestHead = Math.max(highestHead, stage.rig.get('head').node.matrixWorld.elements[13]);
        for (const key of ['leftfoot', 'rightfoot', 'lefttoebase', 'righttoebase']) { const foot = stage.rig.get(key)?.node; if (foot) minimumFoot = Math.min(minimumFoot, foot.matrixWorld.elements[13]); }
      }
      const first = snapshot(70); snapshot(3); snapshot(156); const revisited = snapshot(70);
      const error = Math.max(...first.flatMap((row, i) => row.slice(1).map((q, k) => Math.abs(q - revisited[i][k + 1]))));
      const turnTransitions = [];
      if (character === 'leon') for (const fluidity of [0, .5, 1]) {
        options.fluidity = fluidity; let previous, peak = 0;
        for (let tick = 157 * 120; tick <= 167 * 120; tick++) {
          const pose = snapshot(tick / 120);
          if (previous) for (let j = 0; j < pose.length; j++) {
            const dot = Math.abs(pose[j].slice(1).reduce((sum, value, k) => sum + value * previous[j][k + 1], 0));
            peak = Math.max(peak, 2 * Math.acos(Math.min(1, dot)));
          }
          previous = pose;
        }
        turnTransitions.push({ fluidity, maximumAngularStep: peak });
      }
      perFrame.sort((a, b) => a - b);
      const routine = director.sequence;
      return { character, clips: director.profiles.length, combinations: routine.length, distinctMotions: new Set(routine.map(s => s.motion)).size, layeredCombinations: routine.filter(s => s.upperWeight > 0 && director.profiles[s.motion].authored).length, styles: [...new Set(routine.map(s => s.flavor))], moves: routine.map(s => ({ id: director.profiles[s.motion].id.replace(':mirror', ''), flavor: s.flavor, label: s.label })), maximum, p95AngularStep: perFrame[Math.floor(perFrame.length * .95)], minimumFoot, highestHead, seekError: error, turnTransitions, spikes: spikes.slice(0, 25), spikeCount: spikes.length, roles: [...new Set(routine.map(s => s.role))] };
    }, character);
    report.strayMoves = report.moves.filter(s => !danceStyles[s.flavor]?.moves?.has(s.id)).map(s => `${s.label} in ${s.flavor}`); delete report.moves;
    results.push(report); console.log(JSON.stringify(report));
    assert.equal(report.clips, moveCatalog.length); assert.ok(report.distinctMotions >= 10);
    assert.equal(report.layeredCombinations, 0, 'Keyed moves keep their own upper body');
    assert.ok(report.styles.length >= 4, 'Showcase changes style with the song'); assert.deepEqual(report.strayMoves, [], 'Every move belongs to the style of its section');
    assert.ok(report.seekError < 1e-6); assert.ok(report.minimumFoot > -.08);
    assert.ok(report.highestHead > 1.2 && report.highestHead < 3.6, `${character} does not stand at the scale of the stage: head at ${report.highestHead}`);
  }
  await writeFile('artifacts/choreography-verification.json', JSON.stringify({ results, errors }, null, 2));
  assert.deepEqual(errors, []);
  assert.ok(results.every(r => r.maximum.angle < .45), 'A body joint snaps more than 26 degrees in one 120 Hz step');
  assert.ok(results.every(r => r.turnTransitions.every(t => t.maximumAngularStep < .45)), 'Turning transitions snap at an alternate fluidity setting');
} finally { await app.close(); }
