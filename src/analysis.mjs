// Full-track offline analysis. No network, no microphone, no frame-rate dependency.
import { detectStructure, frameLatency, pickOnsets, vocalPresence, vocalSegments } from './structure.mjs';
export const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const percentile = (values, p) => { const sorted = Array.from(values).sort((a, b) => a - b); return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))] || 0; };

export function fft(real, imag) {
  const n = real.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [real[i], real[j]] = [real[j], real[i]]; [imag[i], imag[j]] = [imag[j], imag[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const angle = -2 * Math.PI / len, wr = Math.cos(angle), wi = Math.sin(angle);
    for (let i = 0; i < n; i += len) {
      let r = 1, im = 0;
      for (let j = 0; j < len / 2; j++) {
        const a = i + j, b = a + len / 2, br = real[b] * r - imag[b] * im, bi = real[b] * im + imag[b] * r;
        real[b] = real[a] - br; imag[b] = imag[a] - bi; real[a] += br; imag[a] += bi;
        const next = r * wr - im * wi; im = r * wi + im * wr; r = next;
      }
    }
  }
}

export function analyze(samples, sampleRate, report = (_progress) => {}) {
  if (!samples.length || !Number.isFinite(sampleRate) || sampleRate <= 0) throw new Error('Audio is empty or invalid.');
  const size = 1024, hop = 256, duration = samples.length / sampleRate;
  const count = Math.max(1, Math.ceil(samples.length / hop));
  const energy = new Float32Array(count), bass = new Float32Array(count), treble = new Float32Array(count), flux = new Float32Array(count);
  // Band-limited onset flux for kick (<150 Hz) and snare/clap/hat (1.5-5 kHz).
  const lowFlux = new Float32Array(count), highFlux = new Float32Array(count);
  // A coarse magnitude spectrogram (43 Hz bins, every other frame) for the
  // harmonic/percussive vocal estimate.
  const coarseBins = 100, coarseFrames = Math.ceil(count / 2), coarse = new Float32Array(coarseFrames * coarseBins);
  const real = new Float32Array(size), imag = new Float32Array(size), previous = new Float32Array(size / 2);
  const window = Float32Array.from({ length: size }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (size - 1)));
  const waveform = new Float32Array(1000);
  const bandCount = 24, spectrum = new Float32Array(count * bandCount);
  for (let f = 0; f < count; f++) {
    let rms = 0;
    for (let j = 0; j < size; j++) { const s = samples[f * hop + j] || 0; real[j] = s * window[j]; imag[j] = 0; rms += s * s; }
    energy[f] = Math.sqrt(rms / size);
    fft(real, imag);
    let lo = 0, hi = 0, onset = 0, low = 0, high = 0;
    for (let j = 1; j < size / 2; j++) {
      const freq = j * sampleRate / size, mag = Math.log1p(Math.hypot(real[j], imag[j]));
      const band = Math.min(bandCount - 1, Math.max(0, Math.floor(Math.log2(freq / 35) / Math.log2(5500 / 35) * bandCount)));
      spectrum[f * bandCount + band] += mag;
      if (freq < 220) lo += mag;
      if (freq > 2500) hi += mag;
      const rise = Math.max(0, mag - previous[j]);
      if (freq < 5000) onset += rise;
      if (freq < 150) low += rise; else if (freq > 1500 && freq < 5000) high += rise;
      if (j <= coarseBins * 4 && !(f & 1)) coarse[(f >> 1) * coarseBins + ((j - 1) >> 2)] += mag;
      previous[j] = mag;
    }
    bass[f] = lo; treble[f] = hi; flux[f] = onset; lowFlux[f] = low; highFlux[f] = high;
    if (f % 250 === 0) report(f / count * 0.8);
  }
  for (let i = 0; i < waveform.length; i++) {
    const start = Math.floor(i * samples.length / waveform.length), end = Math.floor((i + 1) * samples.length / waveform.length);
    let peak = 0; for (let j = start; j < end; j++) peak = Math.max(peak, Math.abs(samples[j]));
    waveform[i] = peak;
  }
  const maxEnergy = percentile(energy, .95);
  const silent = maxEnergy < .0001;
  for (const series of [energy, bass, treble, flux, lowFlux, highFlux]) { const peak = percentile(series, .98) || 1; for (let i = 0; i < count; i++) series[i] = clamp(series[i] / peak, 0, 1.5); }
  for (let band = 0; band < bandCount; band++) {
    const values = Float32Array.from({ length: count }, (_, i) => spectrum[i * bandCount + band]);
    const peak = percentile(values, .98) || 1;
    for (let i = 0; i < count; i++) spectrum[i * bandCount + band] = clamp(values[i] / peak);
  }
  const dt = hop / sampleRate;
  // Adaptive onset threshold removes sustained tones and uses local context.
  const novelty = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    let mean = 0, n = 0;
    for (let j = Math.max(0, i - 12); j <= Math.min(count - 1, i + 12); j++) { mean += flux[j]; n++; }
    novelty[i] = Math.max(0, flux[i] - mean / n * .8);
  }
  let bestBpm = 120, bestScore = -Infinity;
  const scores = [];
  for (let bpm = 70; bpm <= 180; bpm += .5) {
    const lag = 60 / bpm / dt;
    let score = 0;
    for (let i = Math.ceil(lag * 2); i < count; i++) {
      const p = i - lag, k = Math.floor(p), mix = p - k;
      score += novelty[i] * (novelty[k] * (1 - mix) + novelty[k + 1] * mix);
      score += novelty[i] * novelty[Math.round(i - lag * 2)] * .4;
    }
    // Mild preference for common dance tempos, not a fixed BPM.
    score *= 1 + .08 * Math.exp(-Math.pow((bpm - 125) / 30, 2));
    scores.push(score);
    if (score > bestScore) { bestScore = score; bestBpm = bpm; }
  }
  // Refine tempo AND phase jointly across the whole track. Autocorrelation alone
  // can drift and favors integer-hop half-time lags over the actual beat.
  const smooth = Float32Array.from(novelty, (v, i) => v + (novelty[i - 1] || 0) * .5 + (novelty[i + 1] || 0) * .5);
  let offset = 0, phaseScore = -1;
  const candidates = [bestBpm, bestBpm * 2, bestBpm / 2].filter(b => b >= 70 && b <= 180);
  for (const center of candidates) for (let bpm = Math.max(70, center - 1.5); bpm <= Math.min(180, center + 1.5); bpm += .05) {
    const period = 60 / bpm;
    for (let phase = 0; phase < period; phase += dt) {
      let sum = 0, n = 0;
      for (let t = phase; t < duration; t += period) {
        const p = t / dt, i = Math.floor(p), fraction = p - i;
        sum += (smooth[i] || 0) * (1 - fraction) + (smooth[i + 1] || 0) * fraction; n++;
      }
      // Square-root normalization rewards explaining more regularly spaced onsets
      // while discouraging double-time grids full of empty subdivisions.
      const score = sum / Math.sqrt(n || 1);
      if (score > phaseScore) { phaseScore = score; bestBpm = bpm; offset = phase; }
    }
  }
  bestBpm = silent ? 120 : Math.round(bestBpm * 20) / 20;
  offset = silent ? 0 : (offset + size / sampleRate * .5) % (60 / bestBpm);
  const averageScore = scores.reduce((a, b) => a + b, 0) / scores.length;
  const confidence = silent ? 0 : clamp((bestScore / (averageScore + .000001) - 1) / 1.5);
  const motionEnergy = new Float32Array(count), radius = Math.ceil(.22 / dt);
  let sum = 0;
  for (let i = 0; i < count + radius; i++) {
    if (i < count) sum += energy[i];
    if (i - radius * 2 - 1 >= 0) sum -= energy[i - radius * 2 - 1];
    if (i >= radius) motionEnergy[i - radius] = sum / (Math.min(i, count - 1) - Math.max(0, i - radius * 2) + 1);
  }
  report(.86);
  const hits = silent ? { kick: { times: new Float32Array(), strengths: new Float32Array() }, snare: { times: new Float32Array(), strengths: new Float32Array() }, vocal: { times: new Float32Array(), strengths: new Float32Array() } }
    : { kick: pickOnsets(lowFlux, dt), snare: pickOnsets(highFlux, dt) };
  const voice = silent ? undefined : vocalPresence(coarse, coarseFrames, coarseBins, dt * 2, sampleRate / size * 4);
  const vocal = new Float32Array(count);
  if (voice) {
    for (let i = 0; i < count; i++) { const p = i / 2, k = Math.floor(p); vocal[i] = (voice.curve[k] ?? 0) * (1 - (p - k)) + (voice.curve[Math.min(coarseFrames - 1, k + 1)] ?? 0) * (p - k); }
    // Syllable-like onsets inside vocal passages drive expressive accents.
    const syllables = pickOnsets(voice.onset, dt * 2, frameLatency, .12);
    const keep = Array.from(syllables.times, (t, i) => i).filter(i => vocal[Math.min(count - 1, Math.round(syllables.times[i] / dt))] > .35);
    hits.vocal = { times: Float32Array.from(keep, i => syllables.times[i]), strengths: Float32Array.from(keep, i => syllables.strengths[i]) };
  }
  const result = { duration, dt, energy, motionEnergy, bass, treble, flux, lowFlux, highFlux, hits, vocal, vocals: vocalSegments(vocal, dt), waveform, spectrum, bandCount, bpm: bestBpm, offset, confidence, silent, sections: [], phrases: [], cues: [] };
  plan(result);
  report(1);
  return result;
}

export function plan(data, bpm = data.bpm, offset = data.offset) {
  data.bpm = clamp(bpm, 40, 240); data.offset = clamp(offset, 0, 60 / data.bpm);
  const beat = 60 / data.bpm;
  const average = (a, b, series = data.energy) => { let sum = 0, n = 0; for (let i = Math.max(0, Math.floor(a / data.dt)); i < Math.min(series.length, Math.ceil(b / data.dt)); i++) { sum += series[i]; n++; } return n ? sum / n : 0; };
  data.sections = []; data.phrases = []; data.cues = [];
  data.beats = [];
  for (let k = -1; data.offset + k * beat <= data.duration + beat; k++) {
    const predicted = data.offset + k * beat;
    let bestTime = predicted, bestStrength = 0;
    const radius = Math.min(.11, beat * .18);
    for (let j = Math.max(0, Math.floor((predicted - radius - .046) / data.dt)); j < Math.min(data.flux.length, Math.ceil((predicted + radius - .046) / data.dt)); j++) {
      const eventTime = j * data.dt + .046;
      const strength = data.flux[j] * Math.exp(-Math.pow((eventTime - predicted) / (radius * .8), 2));
      if (strength > bestStrength) { bestStrength = strength; bestTime = eventTime; }
    }
    data.beats.push({ time: bestStrength > .08 ? predicted * .35 + bestTime * .65 : predicted, index: k, strength: clamp(bestStrength) });
  }
  data.beats.forEach((anchor, i, beats) => {
    const left = i > 0 ? anchor.time - beats[i - 1].time : beats[1].time - anchor.time;
    const right = i < beats.length - 1 ? beats[i + 1].time - anchor.time : left;
    anchor.slope = 2 / (left + right);
  });
  const structure = detectStructure(data);
  data.drops = structure.drops; data.builds = structure.builds; data.buildCurve = structure.buildCurve; data.downbeat = structure.downbeat; data.dropCandidates = structure.candidates;
  // Phrases: 16-count blocks aligned to the drops (or, without drops, to the
  // bar phase), split at every drop so each release starts its own phrase.
  const beatCount = Math.max(0, Math.floor((data.duration - data.offset) / beat));
  const votes = new Array(16).fill(0);
  for (const drop of structure.drops) votes[drop.beat % 16] += drop.score;
  const phase = structure.drops.length ? votes.indexOf(Math.max(...votes)) : structure.downbeat;
  data.phraseShift = phase % 16;
  const marks = new Set(structure.drops.map(d => d.beat));
  for (let k = data.phraseShift; k < beatCount; k += 16) if (k > 0 && ![...marks].some(m => Math.abs(m - k) < 4 && m !== k)) marks.add(k);
  const edges = [...marks].filter(k => k > 0 && data.offset + k * beat < data.duration - beat).sort((a, b) => a - b);
  const starts = [0, ...edges.map(k => data.offset + k * beat)];
  const phraseData = starts.map((start, i) => {
    const end = starts[i + 1] ?? data.duration;
    return { start, end, energy: average(start, end), bass: average(start, end, data.bass), level: 0 };
  });
  const I = structure.intensity, levelOf = p => { let sum = 0, n = 0; for (let k = Math.max(0, Math.round((p.start - data.offset) / beat)); k < Math.min(I.length, Math.round((p.end - data.offset) / beat)); k++) { sum += I[k]; n++; } return n ? sum / n : 0; };
  phraseData.forEach(p => { p.level = levelOf(p); });
  const high = percentile(I, .6), low = percentile(I, .3);
  const dropAt = p => structure.drops.find(d => Math.abs(data.offset + d.beat * beat - p.start) < 1e-6);
  const building = p => structure.builds.some(b => Math.min(b.end, p.end) - Math.max(b.start, p.start) >= (p.end - p.start) * .5);
  for (let i = 0; i < phraseData.length; i++) {
    const p = phraseData[i], next = phraseData[i + 1], previous = data.phrases[i - 1];
    let kind = 'groove';
    if (data.silent) kind = 'ambient';
    else if (dropAt(p)) kind = 'drop';
    else if (building(p)) kind = 'build';
    else if (previous?.kind === 'drop' && p.level >= Math.min(high, previous.level * .85)) kind = 'drop';
    else if (i === 0) kind = p.level >= high ? 'groove' : 'intro';
    else if (i === phraseData.length - 1 && p.level < high) kind = 'outro';
    else if (p.level <= low) kind = next && next.level > p.level * 1.25 ? 'build' : 'break';
    else if (next && next.level > p.level * 1.15 && !dropAt(next)) kind = 'build';
    const last = data.sections.at(-1);
    if (last && last.kind === kind && !dropAt(p)) last.end = p.end;
    else data.sections.push({ start: p.start, end: p.end, kind, energy: p.energy });
    const moves = kind === 'drop' ? [2, 3, 1, 2] : kind === 'break' || kind === 'intro' || kind === 'ambient' ? [0, 1, 0, 1] : [1, 2, 0, 3];
    const pace = data.silent || p.energy < .08 ? .25 : kind === 'intro' || kind === 'break' || kind === 'outro' || p.energy < .45 ? .5 : 1;
    data.phrases.push({ ...p, kind, pace, startBeat: (p.start - data.offset) / beat, move: moves[i % moves.length], camera: kind === 'drop' ? i % 2 + 1 : i % 3, index: i, vocal: average(p.start, p.end, data.vocal ?? []) });
    const drop = dropAt(p);
    if (drop) {
      // The cue lands on the transient-aligned beat anchor of the arrival.
      const anchor = data.beats.find(b => b.index === drop.beat);
      const time = anchor?.time ?? p.start;
      data.cues.push({ time, prepare: Math.max(0, time - 16 * beat), type: 'impact', label: 'Buildup → release', strength: drop.strength });
    } else if (i > 0) data.cues.push({ time: p.start, prepare: Math.max(0, p.start - 4 * beat), type: 'transition', label: kind === 'build' ? 'Energy rise' : 'Scene transition', strength: .5 });
  }
  data.cues.sort((a, b) => a.time - b.time);
  return data;
}

export function sampleAt(data, time, lookahead = 8) {
  // Live input keeps only its recent frames; `frameStart` is the first one kept.
  const t = clamp(time, 0, data.duration), position = t / data.dt - (data.frameStart ?? 0), i = Math.max(0, Math.min(data.energy.length - 1, Math.floor(position)));
  const fraction = clamp(position - i), read = series => series ? (series[i] || 0) * (1 - fraction) + (series[Math.min(i + 1, series.length - 1)] || 0) * fraction : 0;
  const phrase = data.phrases.find(p => t >= p.start && t < p.end) || data.phrases.at(-1);
  const section = data.sections.find(s => t >= s.start && t < s.end) || data.sections.at(-1);
  const nextCue = data.cues.find(c => c.time > t);
  const lastCue = data.cues.findLast(c => c.time <= t);
  let beatPosition = (t - data.offset) * data.bpm / 60;
  // Live input: a continuously steered beat clock rather than a beat list.
  if (data.clock) beatPosition = data.clock.k0 + (t - data.clock.t0) / data.clock.period;
  else if (data.beats?.length > 1) {
    let lo = 0, hi = data.beats.length - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (data.beats[mid].time <= t) lo = mid; else hi = mid; }
    const a = data.beats[lo], b = data.beats[hi], width = b.time - a.time, u = (t - a.time) / width;
    if (u < 0 || u > 1) beatPosition = a.index + u;
    else {
      // Monotone Hermite interpolation hits every detected beat exactly while
      // preserving dance-clock velocity as the local beat intervals vary.
      const m0 = (a.slope ?? 1 / width) * width, m1 = (b.slope ?? 1 / width) * width;
      beatPosition = a.index + (u ** 3 - 2 * u ** 2 + u) * m0 + (-2 * u ** 3 + 3 * u ** 2) + (u ** 3 - u ** 2) * m1;
    }
  }
  const beatPhase = ((beatPosition % 1) + 1) % 1;
  const anticipation = nextCue ? clamp(1 - (nextCue.time - t) / Math.max(.1, lookahead)) : 0;
  const impact = lastCue?.type === 'impact' ? Math.exp(-(t - lastCue.time) * 2.8) * lastCue.strength : 0;
  const energy = read(data.energy), bass = read(data.bass), treble = read(data.treble), motionEnergy = read(data.motionEnergy ?? data.energy);
  const audible = !data.silent && motionEnergy > .025;
  const bands = data.spectrum?.subarray(i * data.bandCount, (i + 1) * data.bandCount);
  const beatPulse = audible ? Math.exp(-Math.pow(Math.min(beatPhase, 1 - beatPhase) / .15, 2)) : 0;
  const kick = beatPulse * clamp(bass * 1.3);
  const snare = beatPulse * clamp(treble * 1.6) * (Math.round(beatPosition) % 2 ? 1 : .3);
  // Measured hits: decaying envelopes from detected onsets, so accents land
  // on syncopations and fills rather than only on the idealized beat grid.
  const kickHit = audible ? hitEnvelope(data.hits?.kick, t, .11) : 0, snareHit = audible ? hitEnvelope(data.hits?.snare, t, .08) : 0;
  const vocal = audible ? read(data.vocal) : 0, vocalHit = audible ? hitEnvelope(data.hits?.vocal, t, .22) * clamp(vocal * 1.5) : 0;
  const build = data.builds?.find(b => t >= b.start && t < b.end);
  let buildLevel = 0, roll = 1, gap = 0;
  if (build) {
    buildLevel = read(data.buildCurve);
    roll = build.rolls[Math.max(0, Math.min(build.rolls.length - 1, Math.floor(beatPosition) - build.startBeat))] ?? 1;
    gap = build.gap !== null && t >= build.gap ? 1 : 0;
  }
  return { time: t, energy, motionEnergy, bass, treble, bands, beat: beatPulse, kick, snare, kickHit, snareHit, vocal, vocalHit, build: buildLevel, roll, gap, beatPosition, beatPhase, anticipation, impact, phrase, section, nextCue, previousPhrase: data.phrases[Math.max(0, (phrase?.index ?? 0) - 1)] };
}

function hitEnvelope(hits, t, decay) {
  if (!hits?.times.length) return 0;
  let lo = 0, hi = hits.times.length - 1;
  if (hits.times[0] > t) return 0;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (hits.times[mid] <= t) lo = mid; else hi = mid - 1; }
  return hits.strengths[lo] * Math.exp(-(t - hits.times[lo]) / decay);
}
