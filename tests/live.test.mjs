import test from 'node:test';
import assert from 'node:assert/strict';
import { LiveAnalyzer } from '../src/live.mjs';
import { sampleAt } from '../src/analysis.mjs';
import { motionRhythm } from '../src/motion-rhythm.mjs';
import { moveCatalog } from '../src/moves.mjs';
import { danceStyles } from '../src/styles.mjs';
import { arrange, spliceLive } from '../src/choreography.mjs';
import { synthTrack, festival, festivalDrops } from './synth.mjs';

/** Streams a track in 10 ms chunks, noting when each drop was first heard. */
function stream(samples, live = new LiveAnalyzer(), onChunk = () => {}) {
  const heard = [];
  for (let i = 0; i < samples.length; i += 110) {
    const before = live.drops.map(d => d.time);
    live.push(samples.subarray(i, i + 110));
    for (const drop of live.drops) if (!before.includes(drop.time)) heard.push({ time: drop.time, at: live.time });
    onChunk(live);
  }
  return { live, heard };
}

test('counts every drop of a festival-style track, on the beat, a fraction of a beat after it lands', () => {
  for (const bpm of [100, 128, 174]) {
    const { samples, period } = synthTrack(festival, { bpm });
    const { live, heard } = stream(samples);
    const data = live.snapshot();
    assert.ok(Math.abs(data.bpm - bpm) < 1.5, `${bpm} BPM tracked as ${data.bpm}`);
    assert.equal(live.dropCount, 3, `${bpm} BPM: ${live.drops.map(d => d.time / period)}`);
    assert.ok(live.drops.every(d => d.confirmed));
    data.drops.forEach((drop, i) => assert.ok(Math.abs(drop.time / period - festivalDrops[i]) < .7, `${bpm} BPM drop ${i + 1} at beat ${drop.time / period}`));
    for (const truth of festivalDrops) {
      const first = heard.find(h => Math.abs(h.time / period - truth) < .7);
      assert.ok(first && first.at - first.time < period * .9, `${bpm} BPM: the drop at ${truth} fired ${first && (first.at - first.time).toFixed(2)} s late`);
    }
    assert.deepEqual(data.cues.filter(c => c.type === 'impact').map(c => c.time), data.drops.map(d => d.time));
  }
});

test('predicts each build before its drop and shapes the plan around it', () => {
  const { samples, period } = synthTrack(festival);
  const predictions = new Map();
  stream(samples, undefined, live => {
    for (const truth of festivalDrops) {
      const t = live.time / period;
      if (t > truth - 2.2 && t < truth - 1.8 && !predictions.has(truth)) predictions.set(truth, live.snapshot(live.time).expected[0]);
    }
  });
  for (const truth of festivalDrops) {
    const expected = predictions.get(truth);
    assert.ok(expected, `no build predicted before the drop at ${truth}`);
    assert.ok(Math.abs(expected.time / period - truth) < 1.1, `drop at ${truth} expected at ${expected.time / period}`);
  }
});

test('a steady groove, volume changes and silence never count as drops', () => {
  for (const gain of [.1, 1, 4]) {
    const { samples } = synthTrack([{ kind: 'groove', beats: 160 }], { gain });
    assert.equal(stream(samples).live.dropCount, 0, `gain ${gain}`);
  }
  const quiet = new LiveAnalyzer(); quiet.push(new Float32Array(11025 * 20));
  assert.equal(quiet.dropCount, 0); assert.equal(quiet.clock, null);
});

test('silence between songs starts a new song and a new count', () => {
  const song = synthTrack(festival.slice(0, 5)).samples, gap = new Float32Array(11025 * 2);
  const both = new Float32Array(song.length * 2 + gap.length);
  both.set(song); both.set(gap, song.length); both.set(song, song.length + gap.length);
  const { live } = stream(both);
  assert.equal(live.session, 2);
  assert.equal(live.dropCount, 1, 'the second song counts its own first drop');
  assert.ok(live.time < song.length / 11025 + 1);
  const keep = new LiveAnalyzer(); keep.songGap = 0;
  stream(both, keep);
  assert.equal(keep.session, 1); assert.equal(keep.dropCount, 2);
});

test('the renderer view follows the live clock over a bounded window', () => {
  const { samples, period } = synthTrack(festival.slice(0, 8));
  const { live } = stream(samples);
  const data = live.snapshot(live.time - .1);
  assert.ok(data.live && data.clock && data.duration > live.time);
  assert.ok(data.frameStart > 0 && data.energy.length <= Math.round(90 / data.dt) + 1);
  const now = sampleAt(data, live.time - .1), later = sampleAt(data, live.time - .1 + period);
  assert.ok(Math.abs(later.beatPosition - now.beatPosition - 1) < .06);
  assert.ok(Number.isFinite(now.energy) && now.phrase && sampleAt(data, 1).energy === data.energy[0]);
  // The planning window starts 64 counts back and runs 32 ahead.
  assert.ok(data.from > 0 && data.phrases.at(-1).end >= data.duration - 1e-6);
});

test('live replanning keeps the move in progress and counts acts by detected drops only', () => {
  const profiles = Array.from({ length: 8 }, (_, i) => ({ id: `m${i}`, label: `Move ${i}`, family: ['flow', 'hits', 'footwork', 'arms'][i % 4], energy: i / 8, beats: 8, signature: () => ({ rotations: [0, 0, 0, 1], velocities: [0], contacts: [] }) }));
  const period = .5, data = { live: true, bpm: 120, offset: 0, dt: .02, duration: 48, from: 0, silent: false,
    phrases: [0, 8, 16, 24, 32, 40].map((start, index) => ({ start, end: start + 8, kind: index === 2 ? 'build' : 'groove', energy: .6, pace: 1, index })),
    cues: [], builds: [{ start: 16, end: 24, startBeat: 32, endBeat: 48, rolls: [1], gap: null }], expected: [{ time: 24, beat: 48 }], vocal: new Float32Array() };
  const first = arrange(data, profiles);
  assert.ok(first.some(s => s.role === 'surge' && s.endBeat <= 48) && first.every(s => s.act === 0));
  const withDrop = { ...data, expected: [], cues: [{ type: 'impact', time: 24, strength: 1 }] };
  const second = arrange(withDrop, profiles);
  assert.ok(second.some(s => s.role === 'impact') && second.at(-1).act === 1);
  const spliced = spliceLive(first, second, 40, false, { offset: 0, period });
  const kept = first.filter(s => s.startBeat < 40);
  kept.forEach((segment, i) => { assert.equal(spliced[i].motion, segment.motion); assert.equal(spliced[i].startBeat, segment.startBeat); });
  spliced.forEach((s, i) => { assert.equal(s.index, i); if (i) assert.equal(s.startBeat, spliced[i - 1].endBeat); });
  const urgent = spliceLive(first, second, 49, true, { offset: 0, period });
  assert.ok(urgent.some(s => s.startBeat === 49) && urgent.find(s => s.startBeat < 49 && s.endBeat > 48)?.endBeat === 49);
});

test('a live song replanned every second still dances whole moves of the style on stage', () => {
  const still = { rotations: [0, 0, 0, 1], velocities: [0], contacts: [] }, profiles = moveCatalog.map(move => ({ ...move, beats: move.beats ?? motionRhythm[move.id]?.beats ?? 96, signature: () => still })), clock = { offset: 0, period: .5 };
  const kinds = ['intro', 'groove', 'build', 'drop', 'groove', 'break', 'build', 'drop'], energy = { intro: .3, groove: .6, build: .55, drop: .95, break: .25 };
  const song = kinds.flatMap((kind, i) => [0, 1, 2].map(k => ({ start: (i * 3 + k) * 8, end: (i * 3 + k + 1) * 8, kind, energy: energy[kind], pace: 1, index: i * 3 + k }))), drops = song.filter((p, i) => p.kind === 'drop' && song[i - 1].kind !== 'drop').map(p => p.start);
  let sequence; const danced = new Map();
  for (let now = 6; now < 180; now++) {
    const from = Math.max(0, now - 32), phrases = song.filter(p => p.end > from && p.start < now + 1).map(p => ({ ...p })); phrases.at(-1).end = now + 16;
    const next = arrange({ live: true, bpm: 120, offset: 0, dt: .02, duration: now + 16, from, silent: false, phrases, cues: drops.filter(time => time <= now).map(time => ({ type: 'impact', time, strength: 1 })), builds: [], expected: [], vocal: new Float32Array() }, profiles);
    sequence = sequence ? spliceLive(sequence, next, now * 2 + 4, false, clock) : next;
    const segment = sequence.find(s => s.start <= now && s.end > now); assert.ok(segment, `nothing to dance at ${now} s`);
    assert.ok(danceStyles[segment.flavor].moves.has(profiles[segment.motion].id), segment.label); danced.set(segment.startBeat, segment);
  }
  assert.ok(new Set([...danced.values()].map(s => s.flavor)).size >= 4); assert.ok(danced.size > 20);
});
