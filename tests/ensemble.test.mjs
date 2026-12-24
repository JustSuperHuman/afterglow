import test from 'node:test';
import assert from 'node:assert/strict';
import { ensembleCue } from '../src/ensemble.ts';

test('group phrases catch up and return to canon without reversing either dancer clock', () => {
  for (const bpm of [40, 72, 120, 174, 240]) {
    const period = 60 / bpm, duration = 240, drop = 30;
    const previous = [-Infinity, -Infinity];
    let unison = 0, canon = 0;
    for (let t = drop; t < duration; t += 1 / 120) {
      const cue = ensembleCue(t, duration, drop, period);
      if (cue.together === 1) unison++;
      if (!cue.together && !cue.finale) canon++;
      for (let i = 0; i < 2; i++) {
        const local = t - (i + 1) * 2 * period * (1 - cue.together);
        assert.ok(local >= previous[i] - 1e-8, `${bpm} BPM dancer ${i} reversed`);
        previous[i] = local;
      }
    }
    assert.ok(unison > 0 && canon > unison, 'group phrases are occasional');
    assert.equal(ensembleCue(duration, duration, drop, period).progress, 1);
    assert.equal(ensembleCue(duration, duration, drop, period).together, 0);
  }
});

test('late entrances do not squeeze in an incomplete group phrase or abrupt finale', () => {
  for (const duration of [31, 32, 34, 36]) {
    const cue = ensembleCue(duration, duration, 30, .5);
    assert.equal(cue.together, 0);
    assert.ok(Number.isFinite(cue.progress));
    if (duration < 36) assert.equal(cue.finale, 0);
  }
});

test('couples dances sit between group phrases, alternate partners and finish before the finale', async () => {
  const { coupleCue } = await import('../src/ensemble.ts');
  const marks = [{ x: -1.75, z: -1.05, turn: .2 }, { x: 1.75, z: -1.05, turn: -.2 }];
  const line = (n, f) => Array.from({ length: n }, (_, i) => f(i / 30)).flat();
  const takes = [
    { pair: 'salsa', label: 'Salsa couple', duration: 9, fps: 30, turn: -1.2, a: { path: line(270, t => [-.5 - .3 * Math.sin(t), 0]) }, b: { path: line(270, t => [.5 + .3 * Math.sin(t), 0]) } },
    { pair: 'chicken', label: 'Chicken dance duet', duration: 6, fps: 30, turn: .3, a: { path: line(180, () => [-.8, 0]) }, b: { path: line(180, () => [.8, 0]) } },
  ];
  for (const bpm of [72, 120, 174]) {
    const period = 60 / bpm, duration = 420, drop = 30, seen = new Map();
    for (let t = drop; t < duration; t += period / 8) {
      const couple = coupleCue(t, duration, drop, period, takes, marks);
      if (!couple) continue;
      assert.equal(ensembleCue(t, duration, drop, period).together, 0, `${bpm} BPM: no overlap with a group phrase`);
      assert.equal(ensembleCue(t, duration, drop, period).finale, 0, `${bpm} BPM: done before the finale`);
      assert.ok(couple.time >= 0 && couple.time <= takes[couple.index % 2].duration);
      // The lead dances the half on the far side from its partner, and both leave their marks only while dancing.
      assert.notEqual(couple.lead.id, couple.partner.id);
      assert.equal(couple.partner.id.endsWith('/a'), couple.slot === 0);
      seen.set(couple.index, couple);
    }
    assert.ok(seen.size >= 2, `${bpm} BPM: several couples dances (${seen.size})`);
    assert.deepEqual([...seen.values()].slice(0, 2).map(c => c.slot), [0, 1], 'the backups take turns');
    assert.deepEqual([...seen.values()].slice(0, 2).map(c => c.label), ['Salsa couple', 'Chicken dance duet'], 'the dances rotate');
  }
  // Walks in from the marks and back to them: continuous at both ends of a window.
  const period = .5, [first] = [...Array(4000).keys()].map(i => 30 + i * period / 8).filter(t => coupleCue(t, 420, 30, period, takes, marks));
  const start = coupleCue(first, 420, 30, period, takes, marks);
  assert.ok(Math.hypot(start.lead.x, start.lead.z) < .02 && Math.abs(start.partner.x - marks[0].x) < .02 && start.weight === 0);
  assert.equal(coupleCue(first, 420, 30, period, takes, marks, () => true), undefined, 'a clashing crew routine wins');
  assert.equal(coupleCue(first, 420, 30, period, [], marks), undefined, 'no library, no couples');
});
