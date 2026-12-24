import test from 'node:test';
import assert from 'node:assert/strict';
import { arrange, phaseAt, stepRate } from '../src/choreography.mjs';
import { danceStyles, castStyles, castable, styleOf, styleShelves, touchFor } from '../src/styles.mjs';
import { motionCatalog } from '../src/motions.mjs';
import { keyedMoves, moveCatalog } from '../src/moves.mjs';
import { motionRhythm } from '../src/motion-rhythm.mjs';

const still = () => ({ rotations: Array.from({ length: 13 }, () => [0, 0, 0, 1]).flat(), velocities: Array(39).fill(0), hip: [0, 1, 0], hipVelocity: [0, 0, 0] });
const library = motionCatalog.map(motion => { const rhythm = motionRhythm[motion.id]; return { ...motion, beats: rhythm?.beats ?? (motion.counted ? 96 : 8), tempo: rhythm?.tempo ?? motion.tempo, loop: rhythm?.loop ?? motion.loop, by: rhythm?.by, signature: still }; });
const profiles = [...moveCatalog.filter(move => move.authored).map(move => ({ ...move, signature: still })), ...library];
const move = segment => profiles[segment.motion], original = segment => move(segment).mirrorOf ?? segment.motion;
const song = (bpm = 120) => {
  const kinds = ['intro', 'groove', 'build', 'drop', 'break', 'groove', 'build', 'drop', 'outro'], beat = 60 / bpm;
  const energy = { intro: .3, groove: .6, build: .55, drop: .95, break: .25, outro: .3 }, phrases = [];
  for (const kind of kinds) for (let i = 0; i < 2; i++) { const start = phrases.at(-1)?.end ?? 0; phrases.push({ start, end: start + 16 * beat, kind, energy: energy[kind], pace: energy[kind] < .35 ? .5 : 1, vocal: 0 }); }
  const cues = phrases.filter((p, i) => p.kind === 'drop' && phrases[i - 1].kind !== 'drop').map(p => ({ type: 'impact', time: p.start, strength: .9 }));
  return { bpm, offset: 0, duration: phrases.at(-1).end, cues, phrases };
};
const toBeat = data => time => (time - data.offset) * data.bpm / 60;
const single = castable, keyed = single.filter(id => danceStyles[id].keyed), captured = single.filter(id => !danceStyles[id].keyed);

const roles = ['groove', 'drive', 'answer', 'impact', 'surge', 'lift', 'rise', 'calm', 'release'];

test('every keyed style has a move of its own for every part of a song', () => {
  assert.equal(keyed.length, 10); assert.equal(keyedMoves.length, 91); assert.equal(new Set(moveCatalog.map(m => m.id)).size, moveCatalog.length);
  for (const id of keyed) {
    const style = danceStyles[id], own = keyedMoves.filter(m => m.style === id);
    assert.ok(style.label && style.note, id); assert.ok(own.length >= 8, id); assert.equal(own.filter(m => m.routine).length, 1, id);
    for (const m of moveCatalog) assert.equal(style.moves.has(m.id), m.style === id, `${id}: ${m.id}`);
    for (const role of roles) assert.ok(own.some(m => m.roles.includes(role)), `${id} has nothing for ${role}`);
  }
  assert.equal(new Set(Object.values(danceStyles).map(s => s.label)).size, Object.keys(danceStyles).length);
  assert.equal(styleOf('nothing'), danceStyles.cinematic);
});

test('a move that starts on one side can be danced on the other', () => {
  for (const [i, m] of moveCatalog.entries()) {
    if (!m.authored) { assert.equal(m, motionCatalog[i - moveCatalog.length + motionCatalog.length]); continue; }
    if (m.mirrorOf === undefined) { assert.ok(i < keyedMoves.length); continue; }
    const of = moveCatalog[m.mirrorOf]; assert.ok(!of.mirrored && of.mirrorOf === undefined, m.id); assert.equal(m.id, `${of.id}:mirror`); assert.equal(m.style, of.style);
  }
  assert.equal(moveCatalog.length, keyedMoves.length + keyedMoves.filter(m => !m.mirrored).length + motionCatalog.length);
});

test('every move lives in one style, and every style has a place on one shelf', () => {
  const homes = single.flatMap(id => danceStyles[id].own), all = moveCatalog.filter(m => m.mirrorOf === undefined).map(m => m.id);
  assert.equal(all.length, 153); assert.deepEqual([...homes].sort(), [...all].sort());
  assert.deepEqual(styleShelves.flatMap(shelf => shelf.styles).sort(), [...single].sort());
  for (const id of single) for (const move of danceStyles[id].moves) assert.ok(moveCatalog.some(m => m.id === move), `${id}: ${move}`);
});

test('a choice saved under any earlier style still opens that style', () => {
  for (const id of ['popping', 'house', 'battle', 'popstar', 'afro', 'disco', 'street', 'club', 'flow']) assert.ok(danceStyles[id].moves, id);
});

test('every captured dance is danced in the style it lives in', () => {
  const long = bpm => { const one = song(bpm), end = one.duration, laps = [0, 1, 2].map(n => n * end); return { ...one, duration: end * 3, phrases: laps.flatMap(at => one.phrases.map(p => ({ ...p, start: p.start + at, end: p.end + at }))), cues: laps.flatMap(at => one.cues.map(c => ({ ...c, time: c.time + at }))) }; };
  for (const id of captured) {
    const seen = new Set([90, 104, 112, 120, 128, 140].flatMap(bpm => [0, 1].flatMap(seed => arrange(long(bpm), profiles, { style: id, seed }).map(s => move(s).id))));
    for (const own of danceStyles[id].own) assert.ok(seen.has(own), `${id} never dances ${own}`);
  }
});

test('a chosen style keeps to its own moves from the first beat to the last', () => {
  for (const bpm of [84, 120, 150]) for (const id of single) {
    const data = song(bpm), routine = arrange(data, profiles, { style: id });
    assert.equal(routine[0].start, 0); assert.ok(Math.abs(routine.at(-1).end - data.duration) < 1e-8, id);
    for (const segment of routine) { for (const m of [segment.motion, segment.upper]) assert.ok(danceStyles[id].moves.has(profiles[m].id), `${id}: ${segment.label}`); if (danceStyles[id].keyed) assert.equal(segment.upperWeight, 0); }
    assert.ok(new Set(routine.map(original)).size >= 7, `${id} at ${bpm}: ${new Set(routine.map(original)).size}`);
  }
});

test('Showcase dances every section in the style cast for it, old and new side by side', () => {
  const kinds = new Set();
  for (const seed of [0, 1, 2, 3]) for (const segment of arrange(song(), profiles, { seed })) { assert.ok(danceStyles[segment.flavor].moves.has(move(segment).id), segment.label); kinds.add(!!danceStyles[segment.flavor].keyed); }
  assert.equal(kinds.size, 2);
});

test('captured moves wait for the beat when they share a dance with keyed ones', () => {
  for (const segment of arrange(song(), profiles)) { assert.equal(segment.led, true); assert.equal(segment.lag > 0, !segment.authored, segment.label); }
  for (const segment of arrange(song(), profiles, { style: 'house' })) { assert.equal(segment.led, false); assert.equal(segment.lag, 0); }
  // The hit falls on the beat either way: the whole plan runs `lag` ahead, and the captured move that much behind it.
  const captured = arrange(song(), profiles).find(s => !s.authored), lag = captured.lag;
  assert.ok(Math.abs(phaseAt(captured, captured.startBeat + lag) - phaseAt({ ...captured, lag: 0 }, captured.startBeat)) < 1e-12);
});

test('each part of the song gets a move made for it', () => {
  for (const id of keyed) for (const bpm of [90, 120]) {
    const routine = arrange(song(bpm), profiles, { style: id }).filter(s => !s.routine), meant = routine.filter(s => move(s).roles.includes(s.role));
    assert.ok(meant.length / routine.length > .6, `${id}: ${meant.length} of ${routine.length}`);
    for (const s of routine) if (s.role === 'impact') assert.ok(move(s).roles.some(r => ['impact', 'drive', 'surge'].includes(r)), `${id} drops into ${s.label}`);
  }
});

test('a move is never danced three times running, on either side', () => {
  for (const id of ['cinematic', ...single]) for (const seed of [0, 1]) {
    const routine = arrange(song(), profiles, { style: id, seed }).filter(s => !s.routine);
    for (let i = 2; i < routine.length; i++) assert.ok(!(original(routine[i]) === original(routine[i - 1]) && original(routine[i]) === original(routine[i - 2])), `${id}: ${routine[i].label}`);
    for (let i = 1; i < routine.length; i++) if (routine[i].start === routine[i - 1].end) assert.notEqual(routine[i].motion, routine[i - 1].motion, `${id}: ${routine[i].label}`);
  }
});

test('Variety decides how often the moves change', () => {
  for (const id of ['cinematic', 'vogue', 'liquid']) {
    const count = complexity => arrange(song(), profiles, { style: id, complexity }).length, [held, eights, usual, busy] = [.1, .5, .8, 1].map(count);
    assert.ok(held < eights && eights <= usual && usual < busy, `${id}: ${[held, eights, usual, busy].join(' ')}`);
  }
});

test('an imported library is danced as it comes, whatever style is chosen', () => {
  const imported = library.map((p, i) => ({ ...p, id: `imported-${i}`, styles: undefined })), routine = arrange(song(), imported, { style: 'krump' });
  assert.ok(new Set(routine.map(s => s.motion)).size >= 4); assert.ok(routine.every(s => !s.flavorLabel)); assert.deepEqual(routine, arrange(song(), imported, { style: 'house' }));
});

test('Showcase changes style with the song and gives each drop its own', () => {
  for (const seed of [0, 1, 2]) {
    const data = song(), at = castStyles(data, toBeat(data), seed), drops = data.cues.map(c => at(toBeat(data)(c.time) + 1));
    const parts = data.phrases.filter((_, i) => i % 2 === 0).map(p => at(toBeat(data)(p.start) + 1));
    assert.ok(new Set(parts).size >= 4, parts.join()); assert.notEqual(drops[0], drops[1]);
    parts.forEach((style, i) => { if (i) assert.notEqual(style, parts[i - 1], parts.join()); });
  }
  const labels = new Set(arrange(song(), profiles).map(s => s.flavorLabel));
  assert.ok(labels.size >= 4); for (const label of labels) assert.ok(Object.values(danceStyles).some(s => s.label === label), label);
});

test('another take is a different routine, and the same take is always the same', () => {
  const data = song(), take = seed => arrange(data, profiles, { seed });
  assert.deepEqual(take(0), arrange(data, profiles)); assert.deepEqual(take(3), take(3));
  const moves = seed => take(seed).map(s => s.motion).join();
  assert.equal(new Set([0, 1, 2, 3].map(moves)).size, 4);
  // The song's structure is not up for debate: the drops still land on the drops.
  for (const seed of [0, 1, 2, 3]) for (const cue of data.cues) assert.ok(take(seed).some(s => s.role === 'impact' && Math.abs(s.start - cue.time) < 1e-6));
});

test('steps keep close to the speed they were danced at', () => {
  assert.equal(stepRate(120, 120), 1); assert.equal(stepRate(75, 150, 1), 2); assert.equal(stepRate(170, 100), .5);
  assert.equal(stepRate(128, undefined, .5), .5);
  for (let bpm = 60; bpm <= 200; bpm += 5) for (const { tempo } of Object.values(motionRhythm)) {
    const rate = stepRate(bpm, tempo); assert.ok([.5, 1, 2].includes(rate)); assert.ok(rate === .5 || bpm * rate <= tempo * 1.36 + 1e-9);
  }
});

test('a style reshapes time between counts and never moves the counts', () => {
  const base = { startBeat: 0, endBeat: 8, rate: 1, phase: 0, nativeBeats: 8 };
  for (const id of Object.keys(danceStyles)) for (const role of ['drive', 'groove', 'calm']) {
    const touch = touchFor(id, role, .9), segment = { ...base, snap: touch.snap, swing: touch.swing };
    for (let beat = 0; beat <= 8; beat++) assert.ok(Math.abs(phaseAt(segment, beat) - beat / 8) < 1e-9, `${id} beat ${beat}`);
    let previous = -1; for (let beat = 0; beat <= 8; beat += .01) { const phase = phaseAt(segment, beat); assert.ok(phase >= previous - 1e-9, `${id} runs backwards`); previous = phase; }
  }
});

test('the measured rhythm covers the library and starts within one loop', () => {
  const known = new Set(motionCatalog.map(m => m.id));
  for (const [id, r] of Object.entries(motionRhythm)) {
    assert.ok(known.has(id), id); assert.ok(r.beats >= 1 && r.cycle > 0 && Math.abs(r.start) < r.cycle, id);
    assert.ok(Math.abs(r.tempo - r.beats * 60 / r.cycle) < .2, id);
  }
});

test('the last push before a drop is only called double-time when it is', () => {
  for (const bpm of [90, 120, 160]) for (const segment of arrange(song(bpm), profiles)) if (segment.role === 'surge') assert.equal(segment.combo === 'Double-time surge', segment.rate >= 2);
});
