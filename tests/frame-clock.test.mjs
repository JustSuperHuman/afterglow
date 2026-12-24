import { test } from 'node:test';
import assert from 'node:assert/strict';
import { FrameClock, Stillness } from '../src/frame-clock.ts';

test('paces high-refresh displays at 60 fps without accumulating drift', () => {
  for (const hz of [60, 120, 144, 240]) {
    const clock = new FrameClock(); let rendered = 0;
    for (let i = 0; i < hz * 10; i++) if (clock.due(i * 1000 / hz)) rendered++;
    assert.ok(Math.abs(rendered - 600) <= 1, `${hz} Hz: ${rendered} frames`);
  }
});
test('recovers from a stall without a burst, and resumes immediately from hidden pacing', () => {
  const clock = new FrameClock();
  assert.equal(clock.due(0), true);
  assert.equal(clock.due(2000), true);
  assert.equal(clock.due(2001), false);
  assert.equal(clock.due(2002, 4), true);
  assert.equal(clock.due(2010, 4), false);
  assert.equal(clock.due(2011, 60), true);
  assert.equal(clock.due(2012, 60), false);
});

test('a still picture rests, and wakes at once when anything on it changes', () => {
  const still = new Stillness();
  assert.equal(still.rests(0, 'a'), false);
  assert.equal(still.rests(3400, 'a'), false);
  assert.equal(still.rests(3600, 'a'), true);
  assert.equal(still.rests(3700, 'b'), false, 'a change wakes it');
  assert.equal(still.rests(7300, 'b'), true);
  still.wake(7300, 600);
  assert.equal(still.rests(7800, 'b'), false, 'so does being asked to');
  assert.equal(still.rests(7901, 'b'), true);
});
