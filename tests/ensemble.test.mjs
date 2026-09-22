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
