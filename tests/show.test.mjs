import test from 'node:test';
import assert from 'node:assert/strict';
import { planShow, sampleShow, worlds, retroWorlds, journeys, colorCycle } from '../src/show.mjs';

const track = () => ({ bpm: 120, offset: .12, duration: 128, cues: [{ type: 'impact', time: 32.12, strength: .9 }, { type: 'impact', time: 80.12, strength: .8 }], phrases: Array.from({ length: 16 }, (_, i) => ({ start: i * 8, end: (i + 1) * 8, kind: ['intro', 'groove', 'build', 'build', 'drop', 'drop', 'groove', 'break', 'groove', 'build', 'drop', 'drop', 'groove', 'break', 'groove', 'outro'][i], energy: i === 15 ? .04 : .7 })) });

test('show covers every world with no neighboring repeats and repeatable seeks', () => {
  const data = track(), plan = planShow(data);
  assert.deepEqual(plan, planShow(data));
  assert.equal(new Set(plan.scenes.map(s => s.world)).size, worlds.length);
  for (let i = 1; i < plan.scenes.length; i++) { assert.notEqual(plan.scenes[i].world, plan.scenes[i - 1].world); assert.ok(plan.scenes[i].start > plan.scenes[i - 1].start); }
  const first = sampleShow(plan, 33); sampleShow(plan, 100); sampleShow(plan, 2);
  assert.deepEqual(sampleShow(plan, 33), first);
  assert.equal(sampleShow(plan, data.duration).active.length, 0);
});

test('drop effects start on the impact and preparation ends exactly there', () => {
  const data = track(), plan = planShow(data);
  for (const cue of data.cues) {
    for (const type of ['burst', 'floor', 'fan']) assert.ok(plan.events.some(e => e.type === type && e.time === cue.time));
    const riser = plan.events.find(e => e.type === 'riser' && Math.abs(e.time + e.duration - cue.time) < 1e-9);
    assert.ok(riser);
    assert.ok(!sampleShow(plan, cue.time).active.some(e => e === riser || e.type === 'riser' && e.time === riser.time));
    assert.ok(sampleShow(plan, cue.time + .2).active.some(e => e.type === 'burst' && e.envelope > 0));
  }
  assert.ok(plan.events.every(e => e.duration > 0 && e.time >= 0 && e.time + e.duration <= data.duration + 1e-8));
});

test('world crossfades are continuous and a pinned world never crossfades away', () => {
  const plan = planShow(track());
  for (const scene of plan.scenes.slice(1)) {
    assert.equal(sampleShow(plan, scene.start).mix, 0);
    assert.ok(sampleShow(plan, scene.start + .00001).mix < 1e-6);
    assert.equal(sampleShow(plan, scene.start + scene.transition).mix, 1);
  }
  for (let t = 0; t < 128; t += .7) { const state = sampleShow(plan, t, '3'); assert.equal(state.world, 3); assert.equal(state.previous, 3); }
});

test('silence suppresses all cue effects and transient anchors win over estimated times', () => {
  const data = track(); data.silent = true; assert.deepEqual(planShow(data).events, []);
  data.silent = false; data.beats = [{ index: 16, time: 8.15 }];
  assert.ok(planShow(data).events.some(e => e.time === 8.15));
});

test('color cycles are continuous at phrase boundaries, reproducible, and optionally fixed', () => {
  for (const mode of ['phrase', 'spectrum']) for (let beat = 16; beat < 256; beat += 16) {
    assert.ok(Math.abs(colorCycle(beat - .00001, mode) - colorCycle(beat + .00001, mode)) < .00001);
    const color = colorCycle(beat, mode); colorCycle(1200, mode); assert.equal(colorCycle(beat, mode), color);
    assert.equal(colorCycle(beat, 'locked'), 0);
    assert.ok(colorCycle(beat, mode, true) < colorCycle(beat, mode));
  }
});

test('retro worlds are accents: drops reach them, most phrases stay classic', () => {
  const plan = planShow(track()), retro = plan.scenes.filter(s => retroWorlds.includes(s.world));
  assert.ok(retro.length >= 2 && retro.length <= plan.scenes.length / 3);
  assert.ok(retro.some(s => s.kind === 'drop'));
});

test('single-family journeys keep scene timing and stay inside their family', () => {
  const plan = planShow(track());
  for (const [name, family] of [['auto-classic', [0, 1, 2, 3, 4, 5]], ['auto-retro', retroWorlds]]) {
    for (let t = 0; t < 128; t += .37) {
      const state = sampleShow(plan, t, name), base = sampleShow(plan, t);
      assert.ok(family.includes(state.world) && family.includes(state.previous));
      assert.equal(state.mix, base.mix);
      assert.deepEqual(state.active, base.active);
    }
  }
  assert.equal(Object.keys(journeys)[0], 'auto');
});
