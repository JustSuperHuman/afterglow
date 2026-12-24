import test from 'node:test';
import assert from 'node:assert/strict';
import { momentCatalog, momentParts, planMoments, sampleMoments, sampleScenery, scenery } from '../src/moments.mjs';
import { planShow } from '../src/show.mjs';

const beat = .5;
const song = () => {
  const phrases = [], add = (kind, count, energy) => { for (let i = 0; i < count; i++) { const start = phrases.at(-1)?.end ?? 0; phrases.push({ start, end: start + 16 * beat, kind, energy, pace: 1 }); } };
  add('intro', 1, .3); add('groove', 2, .6); add('build', 1, .6); add('drop', 2, .95); add('break', 1, .25); add('break', 1, .45); add('build', 1, .6); add('drop', 3, 1); add('outro', 2, .3);
  const drops = phrases.filter((p, i) => p.kind === 'drop' && phrases[i - 1].kind !== 'drop').map(p => p.start);
  return { bpm: 120, offset: 0, duration: phrases.at(-1).end, phrases, cues: drops.map(time => ({ type: 'impact', time, strength: .9 })),
    builds: drops.map((end, i) => ({ start: end - 16 * beat, end, gap: i ? end - 2 * beat : null })), vocals: [{ start: 10, end: 16, strength: .8 }, { start: 20, end: 21, strength: .8 }] };
};
const ends = m => m.time + m.duration, of = (moments, type) => moments.filter(m => m.type === type);

test('a full song uses every effect, each in its own part', () => {
  const data = song(), moments = planMoments(data);
  assert.deepEqual([...new Set(moments.map(m => m.type))].sort(), momentCatalog.map(m => m.id).sort());
  const kindAt = time => data.phrases.find(p => time < p.end).kind;
  for (const m of of(moments, 'petals')) assert.equal(kindAt(m.time + .1), 'break');
  for (const type of ['vortex', 'countdown', 'blackout']) for (const m of of(moments, type)) assert.equal(kindAt(m.time + .01), 'build');
  for (const type of ['flames', 'confetti']) for (const m of of(moments, type)) assert.equal(kindAt(m.time + .01), 'drop');
  assert.equal(kindAt(of(moments, 'lanterns')[0].time + 2.1), 'outro');
});

test('effects are ordered, last a sensible time and stay inside the song', () => {
  const data = song(), moments = planMoments(data);
  moments.forEach((m, i) => { assert.ok(m.time >= 0 && m.duration >= .25 && ends(m) <= data.duration + 1e-9, m.type); assert.ok(m.strength > 0 && m.strength <= 1); if (i) assert.ok(m.time >= moments[i - 1].time); });
  assert.deepEqual(moments, planMoments(data));
});

test('a build tightens into its drop and lets go exactly on it', () => {
  const data = song(), moments = planMoments(data);
  data.cues.forEach((cue, i) => {
    const dark = of(moments, 'blackout')[i], rings = of(moments, 'countdown')[i], vortex = of(moments, 'vortex')[i], flames = of(moments, 'flames')[i];
    assert.ok(Math.abs(ends(dark) - cue.time) < 1e-9); assert.equal(flames.time, cue.time);
    for (const before of [rings, vortex]) assert.ok(Math.abs(ends(before) - dark.time) < 1e-9);
    // When the song itself falls silent before the drop, the lights go out with it.
    assert.ok(Math.abs(dark.time - (data.builds[i].gap ?? cue.time - beat)) < 1e-9);
    assert.ok(!sampleMoments(moments, cue.time).some(m => ['blackout', 'countdown', 'vortex'].includes(m.type)));
  });
});

test('confetti is saved for a later drop, and lasers rest under the fireworks', () => {
  const data = song(), moments = planMoments(data), confetti = of(moments, 'confetti'), [show] = of(moments, 'fireworks');
  assert.equal(confetti.length, 1); assert.equal(confetti[0].time, data.cues[1].time);
  for (const laser of of(moments, 'lasers')) assert.ok(ends(laser) <= show.time || laser.time >= ends(show));
  const only = song(); only.cues = only.cues.slice(1); assert.equal(of(planMoments(only), 'confetti').length, 1);
});

test('voice ribbons follow sung lines and skip short ones', () => {
  const [line, ...rest] = of(planMoments(song()), 'ribbons');
  assert.equal(rest.length, 0); assert.equal(line.time, 10); assert.ok(ends(line) >= 16);
});

test('silent and empty input plans nothing', () => {
  for (const data of [undefined, {}, { ...song(), silent: true }, { ...song(), phrases: [] }]) assert.deepEqual(planMoments(data), []);
  assert.deepEqual(planShow({ ...song(), silent: true, cues: [] }).moments, []);
});

test('effects fade in and out, never pop, and any moment in time can be revisited', () => {
  const moments = planMoments(song());
  for (const m of moments) {
    const at = time => sampleMoments([m], time)[0]?.envelope ?? 0;
    assert.equal(at(m.time - .001), 0); assert.ok(at(m.time) < 1e-9); assert.equal(at(ends(m)), 0); assert.ok(at(ends(m) - 1e-4) < .02, m.type);
    assert.ok(at(m.time + m.duration / 2) > .3, m.type);
  }
  const first = sampleMoments(moments, 70); sampleMoments(moments, 5); assert.deepEqual(sampleMoments(moments, 70), first);
});

test('scenery builds with the song and changes smoothly', () => {
  const { scenes } = planShow(song()), total = s => Object.values(s).reduce((a, b) => a + b, 0);
  let previous; for (let time = 0; time < scenes.at(-1).start + 10; time += .02) { const now = total(sampleScenery(scenes, time)); if (previous !== undefined) assert.ok(Math.abs(now - previous) < .15, `jump at ${time.toFixed(2)}`); previous = now; }
  const settled = kind => { const scene = scenes.findLast(s => s.kind === kind); return total(sampleScenery(scenes, scene.start + scene.transition)); };
  assert.ok(settled('drop') > settled('build') && settled('build') > settled('intro')); assert.ok(settled('break') < settled('groove'));
  for (const kind of Object.keys(scenery)) assert.deepEqual(Object.keys(scenery[kind]).sort(), Object.keys(scenery.drop).sort());
});

test('the effects list the studio shows is complete', () => {
  assert.equal(new Set(momentCatalog.map(m => m.id)).size, momentCatalog.length);
  for (const m of momentCatalog) assert.ok(m.label && m.note && momentParts.some(p => p.id === m.part), m.id);
  for (const part of momentParts) assert.ok(momentCatalog.some(m => m.part === part.id), part.id);
});
