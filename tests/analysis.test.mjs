import test from 'node:test';
import assert from 'node:assert/strict';
import { analyze, plan, sampleAt } from '../src/analysis.mjs';

const rate = 11025;
function clicks(bpm, duration, offset = .15) {
  const samples = new Float32Array(duration * rate);
  for (let t = offset; t < duration; t += 60 / bpm) {
    for (let i = 0; i < 500 && Math.round(t * rate) + i < samples.length; i++) samples[Math.round(t * rate) + i] = Math.sin(i * .12) * Math.exp(-i / 80) * .8;
  }
  return samples;
}
test('silence is finite, explicitly uncertain, with no impacts', () => {
  const data = analyze(new Float32Array(rate * 20), rate);
  assert.equal(data.silent, true); assert.equal(data.confidence, 0); assert.equal(data.cues.filter(c => c.type === 'impact').length, 0);
  const frame = sampleAt(data, 2); assert.equal(frame.beat, 0); assert.equal(frame.energy, 0);
});
for (const bpm of [90, 120, 140, 174]) test(`regular ${bpm} BPM pulse has a correct tempo grid`, () => {
  const data = analyze(clicks(bpm, 32), rate);
  assert.ok(Math.abs(data.bpm - bpm) < 2, `detected ${data.bpm}`);
  const phaseError = Math.abs(data.offset - .15);
  assert.ok(phaseError < .12 || Math.abs(phaseError - 60 / bpm) < .12, `offset ${data.offset}`);
});
test('phrases cover the entire track without gaps; edits regenerate grid', () => {
  const data = analyze(clicks(120, 33), rate);
  plan(data, 140, .12);
  assert.equal(data.phrases[0].start, 0); assert.equal(data.phrases.at(-1).end, data.duration);
  for (let i = 1; i < data.phrases.length; i++) { assert.equal(data.phrases[i - 1].end, data.phrases[i].start); const count = (data.phrases[i].start - .12) * 140 / 60; assert.ok(Math.abs(count - Math.round(count)) < 1e-8); assert.equal(((Math.round(count) - data.phraseShift) % 16 + 16) % 16, 0); }
});
test('lookahead uses upcoming audio context and deterministic seeking', () => {
  const data = analyze(clicks(120, 40), rate);
  data.cues = [{ time: 20, prepare: 16, type: 'impact', label: 'test', strength: 1 }];
  assert.equal(sampleAt(data, 15, 4).anticipation, 0); assert.ok(sampleAt(data, 19, 4).anticipation > .5);
  assert.ok(sampleAt(data, 15, 8).anticipation > 0); assert.ok(sampleAt(data, 15, 16).anticipation > sampleAt(data, 15, 8).anticipation);
  assert.equal(sampleAt(data, 20).impact, 1); assert.ok(sampleAt(data, 22).impact < .01);
  const first = sampleAt(data, 19); sampleAt(data, 30); assert.deepEqual(sampleAt(data, 19), first);
  assert.equal(sampleAt(data, -1).time, 0); assert.equal(sampleAt(data, 1000).time, data.duration);
});
test('short audio and invalid input do not poison the analyzer', () => {
  assert.throws(() => analyze(new Float32Array(), rate)); assert.throws(() => analyze(new Float32Array(100), 0));
  const data = analyze(clicks(120, .1, .01), rate); assert.ok(Number.isFinite(data.bpm)); assert.equal(data.phrases.length, 1);
});
test('quiet phrases use slower choreography; stronger sections use full pace', () => {
  const samples = clicks(120, 64);
  for (let i = 0; i < samples.length; i++) samples[i] = (samples[i] + .15 * Math.sin(i / rate * Math.PI * 2 * 80)) * (i < rate * 24 ? .2 : 1);
  const data = analyze(samples, rate);
  const intro = data.phrases[0];
  const loud = data.phrases.find(p => p.start > 30 && p.kind === 'drop');
  assert.ok(loud); assert.equal(intro.pace, .5); assert.equal(loud.pace, 1);
});
test('beat anchors remain monotonic and hit their exact integer dance phase', () => {
  const data = analyze(clicks(120, 20), rate);
  for (let i = 1; i < data.beats.length; i++) assert.ok(data.beats[i].time > data.beats[i - 1].time);
  for (const beat of data.beats.filter(b => b.time > 0 && b.time < data.duration)) assert.ok(Math.abs(sampleAt(data, beat.time).beatPosition - beat.index) < 1e-8);
});

test('beat clock velocity stays continuous across transient-snapped anchors', () => {
  const data = analyze(clicks(120, 20), rate), epsilon = .00001;
  for (const beat of data.beats.slice(2, -2)) {
    const center = sampleAt(data, beat.time).beatPosition;
    const left = (center - sampleAt(data, beat.time - epsilon).beatPosition) / epsilon;
    const right = (sampleAt(data, beat.time + epsilon).beatPosition - center) / epsilon;
    assert.ok(left > 0 && right > 0);
    assert.ok(Math.abs(left - right) < .01, `velocity jump at ${beat.time}`);
  }
});

// A synthetic EDM arrangement with known answers: two builds with accelerating
// snare rolls and a silent gap, drops deliberately off the 16-count grid, and a
// one-beat fill inside the first drop that must not count as a new drop.
function arrangement() {
  const bpm = 128, beat = 60 / bpm, offset = .2, beats = 190, samples = new Float32Array(Math.ceil((offset + beats * beat + 1) * rate));
  let noise = 12345; const random = () => ((noise = (noise * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff) * 2 - 1;
  const add = (time, length, fn) => { const a = Math.round(time * rate); for (let i = 0; i < length * rate && a + i < samples.length; i++) samples[a + i] += fn(i / rate); };
  const kick = t => Math.sin(2 * Math.PI * (50 + 90 * Math.exp(-t * 30)) * t) * Math.exp(-t * 9) * .9;
  const snare = level => t => random() * Math.exp(-t * 28) * level;
  const hat = t => random() * Math.exp(-t * 90) * .12;
  const bass = t => Math.sin(2 * Math.PI * 55 * t) * .35;
  const drops = [70, 150], builds = [[54, 70], [134, 150]], fill = 86;
  const section = b => b < 22 ? 'intro' : b < 54 ? 'groove' : b < 70 ? 'build' : b < 102 ? 'drop' : b < 134 ? 'break' : b < 150 ? 'build' : b < 182 ? 'drop' : 'outro';
  for (let b = 0; b < beats; b++) {
    const time = offset + b * beat, kind = section(b);
    if (kind === 'drop' && b === fill) continue; // one silent beat inside the drop
    if (kind === 'build') {
      const [start, end] = builds.find(([s, e]) => b >= s && b < e), progress = (b - start) / (end - start);
      if (b === end - 1) continue; // pre-drop gap
      const subdivision = progress < .5 ? 1 : progress < .75 ? 2 : 4;
      for (let s = 0; s < subdivision; s++) add(time + s * beat / subdivision, .12, snare(.25 + progress * .45));
      add(time, beat, t => random() * .04 * (1 + progress * 4)); // rising noise
      continue;
    }
    if (kind === 'intro' || kind === 'outro' || kind === 'break') { add(time, beat, t => Math.sin(2 * Math.PI * 220 * t) * .06 + Math.sin(2 * Math.PI * 277 * t) * .05); add(time + beat / 2, .05, hat); continue; }
    const loud = kind === 'drop' ? 1 : .5;
    add(time, .4, t => kick(t) * loud); add(time, beat, t => bass(t) * loud);
    add(time + beat / 2, .05, hat); if (b % 2) add(time, .15, snare(.35 * loud));
  }
  return { samples, bpm, offset, beat, drops, builds, fill };
}

test('drops are found on their arrival, off the phrase grid, and a fill is not a drop', () => {
  const song = arrangement(), data = analyze(song.samples, rate);
  assert.ok(Math.abs(data.bpm - song.bpm) < 1.5, `tempo ${data.bpm}`);
  const impacts = data.cues.filter(c => c.type === 'impact').map(c => c.time);
  assert.equal(impacts.length, 2, `impacts ${impacts.map(t => t.toFixed(2))}`);
  song.drops.forEach((b, i) => assert.ok(Math.abs(impacts[i] - (song.offset + b * song.beat)) < song.beat * .6, `drop ${i} at ${impacts[i]}`));
  assert.ok(!impacts.some(t => Math.abs(t - (song.offset + (song.fill + 1) * song.beat)) < song.beat * 4));
  // Each drop starts its own phrase, and each has a measured buildup.
  for (const time of impacts) assert.ok(data.phrases.some(p => Math.abs(p.start - time) < song.beat && p.kind === 'drop'));
  assert.equal(data.builds.length, 2);
  data.builds.forEach((build, i) => {
    assert.ok(build.endBeat - build.startBeat >= 8);
    assert.ok(Math.abs(build.end - (song.offset + song.drops[i] * song.beat)) < song.beat * .6);
    assert.ok(build.rolls.at(-3) > build.rolls[0], `roll accelerates ${build.rolls}`);
    assert.ok(build.gap !== null && build.end - build.gap > song.beat * .3, 'the silent last beat is a gap');
  });
  // Tension rises through the build and releases on the drop.
  const [first] = data.builds;
  const early = sampleAt(data, first.start + song.beat), late = sampleAt(data, first.end - song.beat * 1.5), after = sampleAt(data, first.end + song.beat * .5);
  assert.ok(late.build > early.build + .3); assert.equal(after.build, 0);
  assert.equal(sampleAt(data, first.end - song.beat * .5).gap, 1);
  assert.ok(sampleAt(data, first.end - song.beat * 2.2).roll >= 2);
});

test('measured hits drive accents: kicks in the drop, none in the gap', () => {
  const song = arrangement(), data = analyze(song.samples, rate);
  assert.ok(data.hits.kick.times.length > 60 && data.hits.snare.times.length > 40);
  const drop = song.offset + song.drops[0] * song.beat;
  let peak = 0; for (let t = drop + song.beat * 4; t < drop + song.beat * 8; t += .005) peak = Math.max(peak, sampleAt(data, t).kickHit);
  assert.ok(peak > .5, `kick envelope ${peak}`);
  assert.ok(sampleAt(data, drop - song.beat * .2).kickHit < .1);
  const first = sampleAt(data, drop + 1.234); sampleAt(data, 3); assert.deepEqual(sampleAt(data, drop + 1.234), first);
});

test('manual drop edits add and remove releases deterministically', () => {
  const song = arrangement(), data = analyze(song.samples, rate), [first, second] = data.cues.filter(c => c.type === 'impact').map(c => c.time);
  data.dropEdits = { remove: [second], add: [song.offset + 118 * song.beat] };
  plan(data);
  const impacts = data.cues.filter(c => c.type === 'impact').map(c => c.time);
  assert.equal(impacts.length, 2); assert.ok(Math.abs(impacts[0] - first) < 1e-9); assert.ok(Math.abs(impacts[1] - (song.offset + 118 * song.beat)) < song.beat * .3);
});

test('the lead-line estimate prefers a moving sung line to a steady pad or drums', () => {
  const samples = new Float32Array(36 * rate);
  for (let i = 0; i < samples.length; i++) {
    const t = i / rate;
    if (t < 12) samples[i] = [220, 277, 330].reduce((sum, f) => sum + Math.sin(2 * Math.PI * f * t) * .08, 0); // pad
    else if (t < 24) {
      // Voice-like: a melody with vibrato, syllabic swells and formant-shaped harmonics.
      const notes = [196, 220, 247, 220, 262, 247], f0 = notes[Math.floor((t - 12) * 2) % notes.length] * (1 + .03 * Math.sin(2 * Math.PI * 5.5 * t));
      const syllable = .35 + .65 * Math.max(0, Math.sin(2 * Math.PI * 3.5 * t));
      let v = 0; for (let h = 1; h <= 12; h++) { const f = f0 * h, formant = Math.exp(-(((f - 700) / 350) ** 2)) + .6 * Math.exp(-(((f - 1200) / 400) ** 2)) + .3 * Math.exp(-(((f - 2600) / 500) ** 2)); v += Math.sin(2 * Math.PI * f0 * h * t) * formant * .06; }
      samples[i] = v * syllable;
    } else { const b = (t - 24) % .47; samples[i] = Math.sin(2 * Math.PI * (50 + 90 * Math.exp(-b * 30)) * b) * Math.exp(-b * 9) * .8; } // drums
  }
  const data = analyze(samples, rate), mean = (a, b) => { let s = 0, n = 0; for (let t = a; t < b; t += .05) { s += sampleAt(data, t).vocal; n++; } return s / n; };
  const pad = mean(2, 11), voice = mean(14, 23), drums = mean(26, 35);
  assert.ok(voice > pad + .25 && voice > drums + .25, `pad ${pad.toFixed(2)} voice ${voice.toFixed(2)} drums ${drums.toFixed(2)}`);
  assert.ok(data.vocals.some(v => v.start < 16 && v.end > 20));
  assert.ok(data.hits.vocal.times.length > 10);
});
