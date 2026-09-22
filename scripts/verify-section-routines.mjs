import { _electron as electron } from 'playwright';
import { writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
import { motionCatalog } from '../src/motions.mjs';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [], results = [], songs = [];
try {
  const page = await app.firstWindow();
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  await page.evaluate(() => window.__afterglow.stage.ready);
  for (const character of (process.env.AFTERGLOW_VERIFY_CHARACTERS?.split(',').filter(Boolean) ?? ['debbie', 'chibi-idle', 'leon'])) {
    const report = await page.evaluate(async character => {
      const { stage } = window.__afterglow;
      await stage.loadCharacter(character);
      const director = stage.director;
      const options = { style: stage.settings.danceStyle, complexity: stage.settings.complexity, fluidity: stage.settings.fluidity, pace: stage.settings.dancePace, jointSync: 0 };
      const data = { bpm: 120, offset: 0, duration: 80, cues: [], phrases: [{ start: 0, end: 80, kind: 'drop', energy: .8, pace: 1 }] };
      director.plan(data, options);
      const joints = [...stage.rig.entries()].filter(([key]) => /^(hips|spine[12]?|head|neck|left(arm|forearm|upleg|leg|foot)|right(arm|forearm|upleg|leg|foot))$/.test(key));
      const reports = [];
      for (const [motion, profile] of director.profiles.entries()) {
        if (!profile.routine && profile.collection !== 'playful-martial') continue;
        director.sequence = [{ index: 0, motion, upper: motion, upperPhase: 0, upperWeight: 0, phase: 0, startBeat: 0, endBeat: profile.beats, nativeBeats: profile.beats, upperBeats: profile.beats, rate: 1, groove: 0, hold: 0, facing: 0, role: 'drive', pace: 1, label: profile.label, combo: 'Full take', routine: true }];
        const snapshot = time => {
          director.update(time, { beatPosition: time * 2, motionEnergy: 1, bass: 0, treble: 0 }, options);
          return joints.map(([, b]) => b.node.quaternion.toArray());
        };
        let previous, minimumFoot = Infinity, maximum = { angle: 0, time: 0, joint: '' };
        for (let tick = 0; tick <= profile.beats * 60; tick++) {
          const pose = snapshot(tick / 120);
          if (!pose.flat().every(Number.isFinite)) throw new Error(`${profile.id}: invalid pose`);
          if (previous) for (let i = 0; i < pose.length; i++) {
            const dot = Math.abs(pose[i].reduce((sum, value, k) => sum + value * previous[i][k], 0));
            const angle = 2 * Math.acos(Math.min(1, dot));
            if (angle > maximum.angle) maximum = { angle, time: tick / 120, joint: joints[i][0] };
          }
          previous = pose;
          for (const key of ['leftfoot', 'rightfoot', 'lefttoebase', 'righttoebase']) {
            const foot = stage.rig.get(key)?.node;
            if (foot) minimumFoot = Math.min(minimumFoot, foot.matrixWorld.elements[13]);
          }
        }
        const first = snapshot(profile.beats * .17); snapshot(profile.beats * .4); snapshot(.1);
        const repeated = snapshot(profile.beats * .17);
        const seekError = Math.max(...first.flatMap((row, i) => row.map((v, j) => Math.abs(v - repeated[i][j]))));
        reports.push({ id: profile.id, seconds: profile.sampler.duration, minimumFoot, maximum, seekError });
      }
      stage.planChoreography(stage.analysis);
      return { character, clips: director.profiles.length, routines: reports };
    }, character);
    results.push(report); console.log(JSON.stringify({ character, clips: report.clips, routines: report.routines.length, maximumAngularStep: Math.max(...report.routines.map(r => r.maximum.angle)), seekError: Math.max(...report.routines.map(r => r.seekError)) }));
  }
  await page.evaluate(() => window.__afterglow.stage.loadCharacter('debbie'));
  for (const track of (process.env.AFTERGLOW_VERIFY_TRACKS?.split(',') ?? ['0ociyIXY5cA', 'FNbh2mRdyUs', 'tNHXDNaNqsU'])) {
    await page.evaluate(() => { window.__sectionPreviousAnalysis = window.__afterglow.getAnalysis(); });
    await page.locator('#demo-track').selectOption(track); await page.locator('#demo').click();
    await page.waitForFunction(() => window.__afterglow.getAnalysis() !== window.__sectionPreviousAnalysis && window.__afterglow.getAnalysis()?.choreography?.length, null, { timeout: 90000 });
    const song = await page.evaluate(() => {
      const { stage, getAnalysis, sampleAt } = window.__afterglow, data = getAnalysis();
      const options = { style: stage.settings.danceStyle, complexity: stage.settings.complexity, fluidity: stage.settings.fluidity, pace: stage.settings.dancePace, jointSync: stage.settings.jointSync };
      const joints = [...stage.rig.entries()].filter(([key]) => /^(hips|spine[12]?|head|neck|left(arm|forearm|upleg|leg|foot)|right(arm|forearm|upleg|leg|foot))$/.test(key));
      let previous, maximumAngularStep = 0, maximum;
      for (let tick = 0; tick < data.duration * 120; tick++) {
        stage.director.update(tick / 120, sampleAt(data, tick / 120), options);
        const pose = joints.map(([, b]) => b.node.quaternion.toArray());
        if (previous) pose.forEach((q, j) => {
          const angle = 2 * Math.acos(Math.min(1, Math.abs(q.reduce((sum, value, k) => sum + value * previous[j][k], 0))));
          if (angle > maximumAngularStep) { maximumAngularStep = angle; maximum = { time: tick / 120, joint: joints[j][0], beat: sampleAt(data, tick / 120).beatPosition }; }
        });
        previous = pose;
      }
      return { bpm: data.bpm, duration: data.duration, maximumAngularStep, maximum, nearby: stage.director.sequence.filter(s => maximum && s.start < maximum.time + 3 && s.end > maximum.time - 3), martial: stage.director.sequence.filter(s => stage.director.profiles[s.motion].family === 'martial').map(s => ({ label: s.label, start: s.start, end: s.end })), playful: [...new Set(stage.director.sequence.filter(s => stage.director.profiles[s.motion].collection === 'playful-martial').map(s => s.label))], routines: stage.director.sequence.filter(s => s.routine).map(s => ({ label: s.label, start: s.start, end: s.end, counts: s.endBeat - s.startBeat })) };
    });
    songs.push({ track, ...song }); console.log(JSON.stringify({ track, bpm: song.bpm, duration: song.duration, maximumAngularStep: song.maximumAngularStep, martial: song.martial, playful: song.playful, routines: song.routines }));
    assert.ok(song.routines.length > 0, `${track}: no section routines`);
    for (const [i, routine] of song.routines.slice(0, 3).entries()) {
      await page.evaluate(time => window.__afterglow.audio.seek(time), routine.start + (routine.end - routine.start) * .35);
      await page.waitForTimeout(100);
      await page.locator('#stage-shell').screenshot({ path: `artifacts/section-${track}-${i}.png` });
    }
  }
  await writeFile('artifacts/section-routines-verification.json', JSON.stringify({ results, songs, errors }, null, 2));
  assert.deepEqual(errors, []);
  for (const song of songs) assert.ok(song.maximumAngularStep < .45, `${song.track}: transition snap ${song.maximumAngularStep}`);
  for (const result of results) {
    assert.equal(result.clips, motionCatalog.length);
    assert.equal(result.routines.length, motionCatalog.filter(m => m.routine || m.collection === 'playful-martial').length);
    for (const r of result.routines) {
      assert.ok(r.minimumFoot > -.08, `${result.character}/${r.id}: grounding`);
      assert.ok(r.seekError < 1e-6, `${result.character}/${r.id}: seeking`);
      assert.ok(r.maximum.angle < .45, `${result.character}/${r.id}: joint snap ${r.maximum.angle}`);
    }
  }
} finally { await app.close(); }
