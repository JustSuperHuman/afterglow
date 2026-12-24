import test from 'node:test';
import assert from 'node:assert/strict';
import { retroClock, barAnchor, finishState, finishLooks, retroTempos } from '../src/retro.mjs';
import { planShow, sampleShow } from '../src/show.mjs';

const settings = (extra = {}) => ({ finish: 'auto', finishStrength: 1, finishScan: true, finishFringe: true, finishTrack: true, finishGrain: true, intensity: .75, effects: .85, ...extra });
const still = (world, previous = world, mix = 1) => ({ world, previous, mix, active: [] });
const input = (extra = {}) => ({ retro: 1, kickHit: 0, impact: 0, clock: 0, reduced: false, overlay: false, ...extra });

test('retro clock counts from the phrase grid, so every cycle restarts on bar one', () => {
  const anchor = barAnchor({ phraseShift: 3, downbeat: 1 });
  assert.equal(anchor, 3);
  assert.equal(barAnchor({ downbeat: 2 }), 2);
  assert.equal(barAnchor(undefined), 0);
  for (const tempo of Object.keys(retroTempos)) for (const reduced of [false, true]) {
    for (let bar = 0; bar < 64; bar++) {
      // Bar starts land on whole cycles of the 8-beat (slowest) pattern at 2 bars.
      const clock = retroClock(anchor + bar * 8, anchor, tempo, reduced);
      assert.ok(Math.abs(clock - Math.round(clock)) < 1e-9, `${tempo}/${reduced} bar ${bar}`);
    }
  }
  assert.equal(retroClock(anchor + 4, anchor, 'half'), 2);
  assert.equal(retroClock(anchor + 4, anchor, 'double'), 8);
  assert.equal(retroClock(anchor + 4, anchor, 'beat', true), 1);
  assert.equal(retroClock(10, 0, 'unknown'), 10);
});

test('auto finish stays clean in classic worlds and scales with retro presence', () => {
  const clean = finishState(settings(), still(0), input({ retro: 0, kickHit: 1, impact: 1 }));
  assert.equal(clean.scan + clean.grain + clean.vignette + clean.track, 0);
  assert.equal(clean.aberration, 0);
  const half = finishState(settings(), still(6), input({ retro: .5 })), full = finishState(settings(), still(6), input({ retro: 1 }));
  assert.ok(Math.abs(half.scan * 2 - full.scan) < 1e-12);
});

test('each finish control is independent, strength scales, overlay and Clean disable all', () => {
  const base = finishState(settings({ finish: 'vhs' }), still(0), input({ kickHit: .8, impact: .5 }));
  for (const [flag, keys] of [['finishScan', ['scan', 'rollStrength']], ['finishFringe', ['aberration']], ['finishGrain', ['grain', 'vignette']]]) {
    const off = finishState(settings({ finish: 'vhs', [flag]: false }), still(0), input({ kickHit: .8, impact: .5 }));
    for (const key of keys) assert.equal(off[key], 0, `${flag} → ${key}`);
    for (const key of ['scan', 'grain', 'aberration']) if (!keys.includes(key)) assert.equal(off[key], base[key], `${flag} leaves ${key}`);
  }
  const strong = finishState(settings({ finish: 'vhs', finishStrength: 1.5 }), still(0), input());
  assert.ok(Math.abs(strong.scan - base.scan * 1.5) < 1e-12);
  const none = finishState(settings({ finish: 'vhs', finishStrength: 0 }), still(0), input({ kickHit: 1, impact: 1 }));
  assert.equal(none.scan + none.grain + none.aberration + none.track, 0);
  for (const state of [finishState(settings({ finish: 'off' }), still(6), input({ kickHit: 1, impact: 1 })), finishState(settings({ finish: 'vhs' }), still(6), input({ overlay: true, impact: 1 }))])
    assert.equal(state.scan + state.grain + state.aberration + state.track + state.vignette, 0);
  assert.deepEqual(Object.keys(finishLooks), ['auto', 'crt', 'vhs', 'off']);
});

test('fringing follows the measured kick and the drop envelope', () => {
  const quiet = finishState(settings({ finish: 'crt' }), still(0), input()).aberration;
  const kick = finishState(settings({ finish: 'crt' }), still(0), input({ kickHit: 1 })).aberration;
  const drop = finishState(settings({ finish: 'crt' }), still(0), input({ impact: 1 })).aberration;
  assert.ok(kick > quiet && drop > kick);
  assert.ok(finishState(settings({ finish: 'crt' }), still(0), input({ impact: 1, reduced: true })).aberration < drop * .4);
});

test('tape tracking sweeps exactly across a retro crossfade, top to bottom', () => {
  const data = { bpm: 120, offset: .12, duration: 128, cues: [{ type: 'impact', time: 32.12, strength: .9 }], phrases: Array.from({ length: 16 }, (_, i) => ({ start: i * 8, end: (i + 1) * 8, kind: ['intro', 'groove', 'build', 'build', 'drop', 'drop', 'groove', 'break', 'groove', 'build', 'drop', 'drop', 'groove', 'break', 'groove', 'outro'][i], energy: .7 })) };
  const plan = planShow(data), retro = new Set([6, 7, 8, 9]);
  const entries = plan.scenes.filter((s, i) => i > 0 && retro.has(s.world) !== retro.has(plan.scenes[i - 1].world));
  assert.ok(entries.length >= 2);
  for (const scene of entries) {
    const at = t => finishState(settings(), sampleShow(plan, t), input({ retro: .5 }));
    assert.equal(at(scene.start).track, 0);
    assert.equal(at(scene.start + scene.transition).track, 0);
    const mid = at(scene.start + scene.transition / 2);
    assert.ok(mid.track > .5 && Math.abs(mid.trackY - .5) < .01);
    let last = 1;
    for (let u = .05; u < 1; u += .1) { const y = at(scene.start + scene.transition * u).trackY; assert.ok(y <= last); last = y; }
  }
  // Pinned worlds never cross, so there is no band.
  assert.equal(finishState(settings(), sampleShow(plan, 40, '6'), input()).track, 0);
});

test('refresh roll completes once per retro bar, from the downbeat', () => {
  const roll = clock => finishState(settings({ finish: 'vhs' }), still(0), input({ clock })).roll;
  assert.equal(roll(0), 0); assert.equal(roll(4), 0); assert.equal(roll(2), .5); assert.equal(roll(-1), .75);
});
