import test from 'node:test';
import assert from 'node:assert/strict';
import { arrange, activeSegments, countedRate, phaseAt, travel } from '../src/choreography.mjs';
import { motionCatalog } from '../src/motions.mjs';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
const profiles = motionCatalog.map((motion, i) => ({ ...motion, beats: 8, signature: phase => ({ rotations: Array.from({ length: 13 }, () => [Math.sin(phase * Math.PI) * .2, 0, 0, Math.sqrt(1 - Math.sin(phase * Math.PI) ** 2 * .04)]).flat(), velocities: Array(13).fill(i / 20), contacts: [1, 1] }) }));
const track = () => ({ bpm: 120, offset: .12, duration: 64, cues: [{ type: 'impact', time: 16.12 }], phrases: [{ start: 0, end: 16.12, kind: 'build', energy: .35, pace: .5 }, { start: 16.12, end: 48.12, kind: 'drop', energy: .8, pace: 1 }, { start: 48.12, end: 64, kind: 'break', energy: .15, pace: .5 }] });

test('whole-song choreography covers the track and arranges an anticipation/release arc', () => {
  const data = track(), routine = arrange(data, profiles);
  assert.equal(routine[0].start, 0); assert.equal(routine.at(-1).end, data.duration);
  routine.forEach((segment, i) => { assert.ok(segment.end > segment.start); if (i) assert.ok(Math.abs(routine[i - 1].end - segment.start) < 1e-8); });
  for (const role of ['rise', 'lift', 'suspense', 'impact', 'drive', 'answer', 'release']) assert.ok(routine.some(s => s.role === role), role);
  assert.equal(routine.find(s => s.role === 'impact').start, 16.12);
  assert.ok(new Set(routine.map(s => s.motion)).size >= 8);
  assert.ok(routine.some(s => s.upperWeight > 0 && s.upper !== s.motion));
});

test('the director is deterministic and low variation disables combined layers', () => {
  const data = track(); assert.deepEqual(arrange(data, profiles), arrange(data, profiles));
  assert.ok(arrange(data, profiles, { complexity: 0 }).every(s => s.upperWeight === 0));
  assert.ok(arrange(data, profiles, { pace: 'half' }).every(s => s.rate === .5));
});

test('crossfade weights form a partition of unity on both sides of every transition', () => {
  const data = track(), routine = arrange(data, profiles);
  for (const segment of routine.slice(1)) for (let delta = -.6; delta <= .6; delta += .02) {
    const active = activeSegments(routine, segment.startBeat + delta, data.bpm);
    assert.ok(active.every(a => a.weight >= 0 && a.weight <= 1));
    assert.ok(Math.abs(active.reduce((sum, a) => sum + a.weight, 0) - 1) < 1e-9);
  }
});

test('suspension slows continuously to a held pose without rewinding the clip', () => {
  const segment = arrange(track(), profiles).find(s => s.role === 'suspense');
  let previous = -Infinity;
  for (let b = segment.startBeat; b <= segment.endBeat; b += .002) { const p = phaseAt(segment, b); assert.ok(p >= previous - 1e-9); previous = p; }
  const h = .0001, end = segment.endBeat;
  assert.ok(Math.abs(travel(segment, end) - travel(segment, end - h)) / h < 1e-5);
});

test('slow bass music gets quicker subdivisions only for energetic combinations', () => {
  const data = track(); data.bpm = 75;
  const routine = arrange(data, profiles);
  assert.ok(routine.some(s => s.role === 'impact' && s.rate === 2));
  assert.ok(routine.filter(s => ['calm', 'release'].includes(s.role)).every(s => s.rate === .5));
});

test('long-form choreography varies count lengths and phrase motifs without rewinding', () => {
  const data = track(); data.duration = 160; data.cues = []; data.phrases = [{ start: 0, end: 160, kind: 'drop', pace: 1, energy: .8 }];
  const routine = arrange(data, profiles);
  // Each style brings its own phrase shapes, and the section routines sit between them.
  assert.ok(new Set(routine.map(s => s.motif)).size >= 4);
  for (const length of [2, 4, 8]) assert.ok(routine.some(s => Math.abs(s.endBeat - s.startBeat - length) < 1e-8));
  assert.ok(routine.every((s, i) => !i || s.motion !== routine[i - 1].motion));
  for (const segment of routine) {
    let previous = -Infinity;
    for (let beat = segment.startBeat; beat <= segment.endBeat; beat += .01) { const value = travel(segment, beat); assert.ok(value > previous); previous = value; }
  }
});

test('all styles exclude hip shake and twerking; club retains moving footwork', () => {
  const data = track(), club = arrange(data, profiles, { style: 'club' });
  assert.ok(profiles.every(p => !['hip-shake', 'twerk'].includes(p.id)));
  assert.ok(club.some(s => profiles[s.motion].family === 'footwork'));
  for (const style of ['cinematic', 'street', 'flow', 'club']) {
    const sequence = arrange(data, profiles, { style });
    assert.ok(sequence.length > 0);
    assert.ok(sequence.every(s => [s.motion, s.upper].every(i => profiles[i] && !['hip-shake', 'twerk'].includes(profiles[i].id))));
  }
});

const sources = JSON.parse(readFileSync(new URL('../assets/public/motions/sources.json', import.meta.url)));
const { gunzipSync } = await import('node:zlib');
const bundledMotions = JSON.parse(gunzipSync(readFileSync(new URL('../assets/public/motions/library.json.gz', import.meta.url))));
const longProfiles = profiles.map(p => ({ ...p, beats: p.routine ? Math.max(4, Math.round((sources.find(s => s.id === p.id).duration - .32) * 2 / 4) * 4) : p.beats }));

test('new routines retain distinct, complete source takes with verified provenance', () => {
  const hashes = new Set();
  for (const profile of longProfiles.filter(p => p.routine || p.collection === 'playful-martial')) {
    const source = sources.find(s => s.id === profile.id);
    const clip = bundledMotions[profiles.findIndex(p => p.id === profile.id)].clip;
    assert.equal(createHash('sha256').update(JSON.stringify(clip)).digest('hex'), source.bundledSha256);
    assert.equal(clip.duration, source.duration); assert.ok(clip.duration >= (profile.routine ? 6 : 1));
    assert.ok(clip.tracks.filter(t => t.name.endsWith('.quaternion')).length >= 20);
    assert.ok(!hashes.has(source.sha256)); hashes.add(source.sha256);
  }
});

test('section routines play sustained full-body takes and leave anticipation/impact intact', () => {
  const data = track(); data.duration = 240;
  data.phrases = [{ start: 0, end: 16.12, kind: 'build', energy: .4, pace: .5 }, { start: 16.12, end: 208.12, kind: 'drop', energy: .8, pace: 1 }, { start: 208.12, end: 240, kind: 'break', energy: .2, pace: .5 }];
  const sequence = arrange(data, longProfiles);
  assert.deepEqual(sequence, arrange(data, longProfiles));
  assert.equal(sequence[0].start, 0); assert.equal(sequence.at(-1).end, data.duration);
  sequence.forEach((s, i) => { assert.ok(s.end > s.start); if (i) assert.ok(Math.abs(s.start - sequence[i - 1].end) < 1e-8); });
  const routines = sequence.filter(s => s.routine);
  assert.ok(routines.length >= 6);
  assert.ok(new Set(routines.map(s => s.motion)).size >= 6);
  assert.ok(routines.some(s => s.endBeat - s.startBeat >= 48));
  for (const s of routines) {
    const take = longProfiles[s.motion];
    assert.ok(s.endBeat - s.startBeat >= 16 && s.endBeat - s.startBeat <= (take.counted ? 128 : 64));
    // A counted take may carry on from an eight-count phrase; every other routine starts at its beginning.
    if (take.counted) assert.ok(Math.abs(s.phase * take.beats / 8 - Math.round(s.phase * take.beats / 8)) < 1e-9); else assert.equal(s.phase, 0);
    assert.equal(s.upperWeight, 0); assert.equal(s.groove, 0);
    assert.ok(s.start >= 18.12 && s.end <= 208.12);
    assert.ok(phaseAt(s, s.endBeat) <= 1 + 1e-8);
  }
  assert.ok(routines.some(s => Math.abs(phaseAt(s, s.endBeat) - 1) < 1e-8));
  for (const role of ['rise', 'lift', 'suspense', 'impact', 'release']) assert.ok(sequence.some(s => s.role === role));
  assert.equal(sequence.find(s => s.role === 'impact').start, 16.12);
});

test('counted takes stay on an exact half, single or double rate and resume by phrase', () => {
  assert.equal(countedRate(128, 125, 1), 1); assert.equal(countedRate(150, 125, 1), 1);
  assert.equal(countedRate(174, 125, 1), .5); assert.equal(countedRate(128, 125, .5), .5);
  assert.equal(countedRate(75, 125, 2), 2); assert.equal(countedRate(90, 125, 2), 1);
  const counted = longProfiles.filter(p => p.counted);
  assert.ok(counted.length >= 5);
  for (const p of counted) { assert.ok(p.routine && p.beats >= 64 && p.beats % 8 === 0, p.id); assert.ok(p.tempo >= 100 && p.tempo <= 140, p.id); }
  // Only the counted takes, so every routine window exercises them.
  const only = longProfiles.map(p => p.routine && !p.counted ? { ...p, routine: false } : p);
  for (const bpm of [100, 122, 128, 140, 150, 174]) {
    // Forty-count sections: shorter than any counted take, so each use is an excerpt.
    const section = 40 * 60 / bpm;
    const data = { bpm, offset: 0, duration: section * 24, cues: [], phrases: Array.from({ length: 24 }, (_, i) => ({ start: i * section, end: (i + 1) * section, kind: i % 2 ? 'groove' : 'drop', energy: .8, pace: 1 })) };
    const routines = arrange(data, only).filter(s => s.routine);
    assert.ok(routines.length >= 12, `${bpm} BPM`);
    const last = new Map();
    for (const s of routines) {
      const p = only[s.motion];
      assert.ok(p.counted); assert.equal(s.rate, bpm > p.tempo * 1.3 ? .5 : 1, `${p.id} at ${bpm} BPM`);
      // The clip's counts sit on the song's beats: whole counts at the start and at every beat after it.
      for (const beat of [s.startBeat, s.startBeat + 1, s.startBeat + 7, s.endBeat]) { const count = phaseAt(s, beat) * p.beats / s.rate; assert.ok(Math.abs(count - Math.round(count)) < 1e-6, `${p.id} drifts at ${bpm} BPM`); }
      assert.ok(phaseAt(s, s.endBeat) <= 1 + 1e-9);
      const from = s.phase * p.beats;
      if (last.has(s.motion) && from > 0) assert.ok(from >= last.get(s.motion) - 1e-9, `${p.id} repeats a phrase before finishing`);
      last.set(s.motion, phaseAt(s, s.endBeat) * p.beats);
    }
    assert.ok(routines.some(s => s.phase > 0), `${bpm} BPM: a later use resumes`);
  }
});

test('long routines honor styles, slow pace, silence, short sections, and fractional cues', () => {
  const data = { bpm: 75, offset: .17, duration: 180, cues: [{ type: 'impact', time: 70.43 }], phrases: [{ start: 0, end: 180, kind: 'drop', energy: .8, pace: 1 }] };
  for (const style of ['cinematic', 'street', 'flow', 'club']) {
    const sequence = arrange(data, longProfiles, { style, pace: 'half' });
    const routines = sequence.filter(s => s.routine); assert.ok(routines.length);
    for (const s of routines) {
      const p = longProfiles[s.motion];
      assert.ok(s.rate <= .5);
      assert.ok(!p.styles || p.styles.includes(style));
      assert.ok(s.endBeat <= (70.43 - .17) * 75 / 60 - 16 || s.startBeat >= (70.43 - .17) * 75 / 60 + 4);
      if (style === 'flow') assert.ok(['flow', 'latin'].includes(p.family));
    }
    for (const s of sequence) for (const delta of [-.2, 0, .2]) assert.ok(Math.abs(activeSegments(sequence, s.startBeat + delta, 75).reduce((sum, e) => sum + e.weight, 0) - 1) < 1e-9);
  }
  assert.ok(arrange({ ...data, silent: true }, longProfiles).every(s => !s.routine));
  assert.ok(arrange({ ...data, duration: 3, phrases: [{ start: 0, end: 3, kind: 'groove', energy: .8, pace: 1 }] }, longProfiles).every(s => !s.routine));
});

test('round-tripped phrase times cannot create zero-length transitions at routine edges', () => {
  const offset = .441179138322, bpm = 75;
  const data = { bpm, offset, duration: 180, cues: [], phrases: [
    { start: 0, end: 90.041179138322, kind: 'break', pace: .5, energy: .2 },
    { start: 90.041179138322, end: 180, kind: 'groove', pace: 1, energy: .6 },
  ] };
  const sequence = arrange(data, longProfiles);
  assert.ok(sequence.some(s => s.routine));
  assert.ok(sequence.every(s => s.endBeat - s.startBeat > .001));
  const first = sequence.find(s => s.routine);
  assert.equal(activeSegments(sequence, first.startBeat, bpm).length, 2);
});

test('a transient just before a reserved routine does not leave a millisecond accent', () => {
  const data = { bpm: 87.5, offset: .5340589569160998, duration: 160, cues: [{ type: 'impact', time: 134.9318863945578 }], phrases: [{ start: 0, end: 160, kind: 'drop', pace: 1, energy: .7 }] };
  const sequence = arrange(data, longProfiles);
  assert.ok(sequence.some(s => s.routine));
  assert.ok(sequence.every(s => s.endBeat - s.startBeat >= .3));
});

const musicProfiles = profiles.map(p => {
  const duration = sources.find(s => s.id === p.id)?.duration ?? 4;
  return { ...p, beats: Math.max(4, Math.round((duration - Math.min(.32, duration * .12)) * 2 / 4) * 4) };
});

test('Breaking lands its kicks on musical counts, back in stance, as full-body takes', () => {
  const data = track(); data.duration = 240;
  data.phrases = [{ start: 0, end: 16.12, kind: 'build', energy: .5, pace: 1 }, { start: 16.12, end: 208.12, kind: 'drop', energy: .85, pace: 1 }, { start: 208.12, end: 240, kind: 'break', energy: .2, pace: .5 }];
  for (const style of ['battle']) for (const bpm of [75, 120, 160]) {
    const sequence = arrange({ ...data, bpm }, musicProfiles, { style });
    const martial = sequence.filter(s => musicProfiles[s.motion].family === 'martial');
    assert.ok(martial.length >= 2, `${style}/${bpm}: martial clips must actually enter the score`);
    assert.deepEqual(sequence, arrange({ ...data, bpm }, musicProfiles, { style }));
    for (const s of martial) {
      assert.equal(s.phase, 0); assert.equal(s.upperWeight, 0); assert.equal(s.groove, 0);
      assert.ok(!['calm', 'release', 'rise', 'suspense'].includes(s.role));
      if (!s.routine) assert.ok(Math.abs(phaseAt(s, s.endBeat) - Math.round(phaseAt(s, s.endBeat))) < 1e-8);
    }
    for (const s of sequence.filter(s => s.fullBody)) assert.equal(s.upperWeight, 0);
  }
  for (const style of ['flow', 'club', 'street', 'popstar']) assert.ok(arrange(data, musicProfiles, { style }).every(s => musicProfiles[s.motion].family !== 'martial'));
  assert.ok(arrange({ ...data, silent: true }, musicProfiles).every(s => musicProfiles[s.motion].family !== 'martial'));
});

test('Party brings out its playful gestures and long dances in an extended score', () => {
  // Long enough for the twelve 96-count captured dances and the older section takes to all have a turn.
  const data = { bpm: 120, offset: 0, duration: 1200, cues: [], phrases: [{ start: 0, end: 1200, kind: 'groove', energy: .75, pace: 1 }] };
  const sequence = arrange(data, musicProfiles, { style: 'club' });
  const ids = new Set(sequence.map(s => musicProfiles[s.motion].id));
  for (const id of ['ymca', 'chicken-dance', 'twist', 'shopping-cart', 'raise-roof', 'house-party']) assert.ok(ids.has(id), id);
  assert.ok(sequence.some(s => !s.routine && musicProfiles[s.motion].collection === 'playful-martial'));
});

test('signature moves are saved for the drop that debuts them and featured there', async () => {
  const { debutAct, actAt } = await import('../src/choreography.mjs');
  const drops = [64, 192, 320].map(t => t + .12);
  const data = { bpm: 120, offset: .12, duration: 448, cues: drops.map(time => ({ type: 'impact', time })), phrases: [
    { start: 0, end: drops[0], kind: 'groove', energy: .6, pace: 1 }, { start: drops[0], end: 448, kind: 'drop', energy: .85, pace: 1 }] };
  for (const style of ['cinematic', 'street', 'club']) {
    const sequence = arrange(data, musicProfiles, { style });
    assert.deepEqual(sequence, arrange(data, musicProfiles, { style }));
    for (const s of sequence) {
      for (const motion of [s.motion, s.upper]) assert.ok((debutAct[musicProfiles[motion].id] ?? 1) <= Math.max(1, s.act), `${style}: ${musicProfiles[motion].id} before act ${debutAct[musicProfiles[motion].id]}`);
    }
    assert.deepEqual([...new Set(sequence.map(s => s.act))], [0, 1, 2, 3]);
    const finale = sequence.filter(s => s.act === 3).map(s => musicProfiles[s.motion].id);
    assert.ok(finale.some(id => debutAct[id] === 3), `${style}: the finale debuts a saved move`);
    assert.ok(sequence.some(s => s.role === 'impact' && s.combo.startsWith('Drop 3 · ')));
  }
  // Fewer drops spread the tiers; no drops use the song's thirds.
  const beat = t => (t - .12) * 2;
  assert.equal(actAt([{ beat: beat(64) }], beat(100)), 3);
  assert.deepEqual([10, 60, 80].map(t => actAt([{ beat: beat(40) }, { beat: beat(70) }], beat(t))), [0, 2, 3]);
  assert.deepEqual([0, 50, 100].map(b => actAt([], b, { startBeat: 0, endBeat: 120 })), [1, 2, 3]);
});

test('whole-song freshness keeps any single short move from dominating', () => {
  const data = { bpm: 120, offset: 0, duration: 480, cues: [], phrases: [{ start: 0, end: 480, kind: 'drop', energy: .8, pace: 1 }] };
  const sequence = arrange(data, profiles).filter(s => !s.routine);
  const counts = new Map(); for (const s of sequence) counts.set(s.motion, (counts.get(s.motion) ?? 0) + 1);
  assert.ok(Math.max(...counts.values()) / sequence.length < .2, JSON.stringify([...counts]));
});

test('a measured build gathers, surges at double time and freezes on its gap', () => {
  const data = track(); data.duration = 80;
  const period = .5, dropBeat = (16.12 - .12) / period;
  data.builds = [{ start: 16.12 - 16 * period, end: 16.12, startBeat: dropBeat - 16, endBeat: dropBeat, rolls: Array(16).fill(1), gap: 16.12 - 1.5 * period }];
  const sequence = arrange(data, profiles), inBuild = sequence.filter(s => s.startBeat >= dropBeat - 16 && s.endBeat <= dropBeat);
  const order = [...new Set(inBuild.map(s => s.role))];
  assert.deepEqual(order, ['rise', 'lift', 'surge', 'suspense']);
  const surge = inBuild.filter(s => s.role === 'surge'), freeze = inBuild.find(s => s.role === 'suspense');
  assert.ok(surge.every(s => s.rate === 2), 'surge doubles the count');
  assert.ok(Math.abs(freeze.startBeat - (dropBeat - 1.5)) < 1e-6 && freeze.endBeat === dropBeat, 'freeze spans exactly the gap');
  assert.ok(freeze.hold > 1);
  assert.equal(sequence.find(s => s.startBeat === dropBeat).role, 'impact');
});
