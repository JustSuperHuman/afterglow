// Musical structure from offline features: percussive hits, a vocal / lead-line
// estimate, drops, buildups and pre-drop gaps. Everything is deterministic and
// computed once per track (or per manual beat-grid edit), never per frame.
import { clamp } from './analysis.mjs';

export const quantile = (values, p) => {
  // Select the one ranked value rather than sorting them all: live input takes
  // thirty of these every second, between two frames of dancing.
  const list = new Float64Array(values); let n = 0;
  for (let i = 0; i < list.length; i++) if (Number.isFinite(list[i])) list[n++] = list[i];
  if (!n) return 0;
  const k = Math.min(n - 1, Math.max(0, Math.floor(n * p)));
  for (let lo = 0, hi = n - 1; lo < hi;) {
    const pivot = list[(lo + hi) >> 1]; let i = lo, j = hi;
    while (i <= j) {
      while (list[i] < pivot) i++;
      while (list[j] > pivot) j--;
      if (i <= j) { const held = list[i]; list[i++] = list[j]; list[j--] = held; }
    }
    if (k <= j) hi = j; else if (k >= i) lo = i; else break;
  }
  return list[k];
};
const mean = (values, a, b) => { let sum = 0, n = 0; for (let i = Math.max(0, a); i < Math.min(values.length, b); i++) { sum += values[i]; n++; } return n ? sum / n : 0; };
const boxcar = (values, radius) => {
  const out = new Float32Array(values.length); let sum = 0;
  for (let i = 0; i < values.length + radius; i++) {
    if (i < values.length) sum += values[i];
    if (i - 2 * radius - 1 >= 0) sum -= values[i - 2 * radius - 1];
    const center = i - radius; if (center >= 0 && center < values.length) out[center] = sum / (Math.min(i, values.length - 1) - Math.max(0, center - radius) + 1);
  }
  return out;
};
// STFT frames are timed at their window centre.
export const frameLatency = 512 / 11025;

/** Peaks of a positive flux series above a local adaptive threshold. */
export function pickOnsets(series, dt, latency = frameLatency, minimumGap = .07) {
  const times = [], strengths = [], radius = Math.max(2, Math.round(.23 / dt)), local = boxcar(series, radius);
  const floor = quantile(series, .5) * .5 + .04;
  let last = -Infinity;
  for (let i = 2; i < series.length - 2; i++) {
    const value = series[i];
    if (value < local[i] * 1.45 + floor || value < series[i - 1] || value < series[i + 1] || value < series[i - 2] || value < series[i + 2]) continue;
    const time = i * dt + latency;
    if (time - last < minimumGap) { if (value > strengths.at(-1)) { strengths[strengths.length - 1] = value; times[times.length - 1] = time; last = time; } continue; }
    times.push(time); strengths.push(value); last = time;
  }
  const peak = quantile(strengths, .95) || 1;
  return { times: Float32Array.from(times), strengths: Float32Array.from(strengths, s => clamp(s / peak)) };
}

function median(values, scratch) {
  for (let i = 0; i < values.length; i++) scratch[i] = values[i];
  const n = values.length; scratch.length = n;
  return scratch.sort((a, b) => a - b)[n >> 1];
}

/**
 * Vocal / lead-line presence. Harmonic-percussive separation by median
 * filtering keeps sustained partials and removes drums. What remains is scored
 * for mid-range harmonic energy that moves in pitch and swells syllabically;
 * steady pads score low. It cannot tell a sung line from an expressive synth
 * lead, so the result is a "vocal or lead melody" estimate, not stem separation.
 */
export function vocalPresence(coarse, frames, bins, frameDt, binHz) {
  const harmonic = new Float32Array(frames * bins), percussive = new Float32Array(frames * bins);
  const tr = Math.max(2, Math.round(.14 / frameDt)), fr = 4, window = [], scratch = [];
  for (let b = 0; b < bins; b++) for (let f = 0; f < frames; f++) {
    window.length = 0; for (let k = Math.max(0, f - tr); k <= Math.min(frames - 1, f + tr); k++) window.push(coarse[k * bins + b]);
    harmonic[f * bins + b] = median(window, scratch);
  }
  for (let f = 0; f < frames; f++) for (let b = 0; b < bins; b++) {
    window.length = 0; for (let k = Math.max(0, b - fr); k <= Math.min(bins - 1, b + fr); k++) window.push(coarse[f * bins + k]);
    percussive[f * bins + b] = median(window, scratch);
  }
  const lo = Math.max(1, Math.round(250 / binHz)), hi = Math.min(bins - 1, Math.round(3500 / binHz));
  const level = new Float32Array(frames), motion = new Float32Array(frames), ratio = new Float32Array(frames), onset = new Float32Array(frames);
  const previous = new Float32Array(bins);
  for (let f = 0; f < frames; f++) {
    let harm = 0, total = 0, shift = 0, rise = 0;
    for (let b = lo; b <= hi; b++) {
      const i = f * bins + b, h = harmonic[i], p = percussive[i], mask = h * h / (h * h + p * p + 1e-9), value = coarse[i] * mask;
      // Formant-range weighting: most vocal energy is between 300 Hz and 3 kHz.
      const weight = b * binHz < 300 ? .6 : b * binHz > 3000 ? .7 : 1;
      harm += value * weight; total += coarse[i] * weight;
      shift += Math.abs(value - previous[b]); rise += Math.max(0, value - previous[b]); previous[b] = value;
    }
    level[f] = harm; ratio[f] = harm / (total + 1e-9); motion[f] = shift / (harm + 1e-9); onset[f] = rise;
  }
  const levelPeak = quantile(level, .97) || 1;
  const slow = boxcar(level, Math.round(.5 / frameDt)), fast = boxcar(level, 1);
  const swell = boxcar(Float32Array.from(fast, (v, i) => Math.abs(v - slow[i]) / (slow[i] + 1e-6)), Math.round(.4 / frameDt));
  const pitch = boxcar(motion, Math.round(.3 / frameDt));
  const swellPeak = quantile(swell, .9) || 1, pitchPeak = quantile(pitch, .9) || 1;
  const raw = Float32Array.from(level, (v, f) => clamp(v / levelPeak) * clamp((ratio[f] - .22) / .45) * clamp(.25 + .45 * clamp(swell[f] / swellPeak) + .45 * clamp(pitch[f] / pitchPeak)));
  const curve = boxcar(raw, Math.round(.3 / frameDt));
  // Relative within the song: where the lead line is most present. Harmonic
  // content that never moves (a pad under drums) stays near zero.
  const floor = quantile(curve, .3), top = quantile(curve, .95);
  for (let f = 0; f < frames; f++) curve[f] = clamp((curve[f] - floor) / (top - floor + 1e-6)) * clamp(raw[f] * 4 + .25);
  return { curve, onset };
}

export function vocalSegments(curve, dt, threshold = .5) {
  const segments = [];
  let start = -1;
  for (let i = 0; i <= curve.length; i++) {
    const on = i < curve.length && curve[i] >= threshold;
    if (on && start < 0) start = i;
    if (!on && start >= 0) {
      const segment = { start: start * dt, end: i * dt };
      const previous = segments.at(-1);
      if (previous && segment.start - previous.end < .45) previous.end = segment.end; else segments.push(segment);
      start = -1;
    }
  }
  return segments.filter(s => s.end - s.start >= .8).map(s => {
    let sum = 0, n = 0; for (let i = Math.floor(s.start / dt); i < Math.min(curve.length, s.end / dt); i++) { sum += curve[i]; n++; }
    return { ...s, strength: n ? sum / n : 0 };
  });
}

/**
 * Drops are sustained arrivals: bass and loudness step up against the bars
 * before them, usually after a withheld-bass build or a short gap, and stay up.
 * A single loud transient, or a wobble inside an ongoing drop, is not a drop.
 */
export function detectStructure(data) {
  const period = 60 / data.bpm, dt = data.dt;
  const beatCount = Math.max(0, Math.floor((data.duration - data.offset) / period));
  const frameOf = time => Math.max(0, Math.min(data.energy.length, Math.round(time / dt)));
  const E = new Float32Array(beatCount), B = new Float32Array(beatCount), T = new Float32Array(beatCount), S = new Float32Array(beatCount);
  for (let k = 0; k < beatCount; k++) {
    const a = frameOf(data.offset + k * period), b = Math.max(a + 1, frameOf(data.offset + (k + 1) * period));
    E[k] = mean(data.energy, a, b); B[k] = mean(data.bass, a, b); T[k] = mean(data.treble, a, b);
  }
  const snare = data.hits?.snare;
  if (snare) for (let i = 0; i < snare.times.length; i++) {
    const k = Math.floor((snare.times[i] - data.offset) / period + .08);
    if (k >= 0 && k < beatCount) S[k]++;
  }
  const raw = Float32Array.from(E, (e, k) => .45 * e + .55 * B[k]);
  const lo = quantile(raw, .05), hi = quantile(raw, .95), I = Float32Array.from(raw, v => clamp((v - lo) / (hi - lo + 1e-6), 0, 1.25));
  const bLo = quantile(B, .05), bHi = quantile(B, .95), Bn = Float32Array.from(B, v => clamp((v - bLo) / (bHi - bLo + 1e-6), 0, 1.25));
  const eLo = quantile(E, .05), eHi = quantile(E, .95), En = Float32Array.from(E, v => clamp((v - eLo) / (eHi - eLo + 1e-6), 0, 1.25));
  // Drops reach near the song's peak loudness; the beat merely coming in after
  // a quiet intro, at half that level, is an entrance rather than a drop.
  const level = Math.max(quantile(I, .5), .65 * quantile(I, .95));
  const candidates = [];
  if (!data.silent && beatCount >= 32) for (let k = 8; k < beatCount - 8; k++) {
    const post8 = mean(I, k, k + 8), post16 = mean(I, k, k + 16);
    if (post16 < level || post16 < post8 * .8) continue;
    // Only arrival edges are candidates. Deeper inside a drop, the 16 counts
    // behind would include the gap itself and inflate the gain.
    if (mean(I, k, k + 4) - mean(I, k - 4, k) < .1) continue;
    // A gap (fill, silence, filter sweep) right before the arrival does not
    // count as the "before": compare with the 16 counts preceding it.
    let gap = 0; while (gap < 6 && k - 1 - gap >= 0 && I[k - 1 - gap] < post8 * .55) gap++;
    const start = k - gap;
    // Loudness gain is the clearest separator: re-entries after a one-bar
    // fill return to the same level, drops arrive above what came before.
    const gainE = mean(En, k, k + 8) - mean(En, start - 16, start), gainI = post8 - mean(I, start - 16, start);
    let area = 0; for (let j = k - 32; j < k; j++) area += clamp(post8 - (I[j] ?? post8), 0, 1);
    const rise = Math.max(0, mean(En, start - 4, start) - mean(En, start - 16, start - 8));
    const score = gainE + .5 * gainI + .6 * area / 32 + .4 * rise;
    if (score < .22) continue;
    candidates.push({ beat: k, score, post: post16 });
  }
  // Non-maximum suppression over 24 beats, then a song-relative threshold.
  candidates.sort((a, b) => b.score - a.score);
  const best = candidates[0]?.score ?? 0, accepted = [];
  for (const candidate of candidates) {
    if (candidate.score < Math.max(.35, best * .35)) break;
    if (accepted.some(a => Math.abs(a.beat - candidate.beat) < 24)) continue;
    accepted.push(candidate);
  }
  accepted.sort((a, b) => a.beat - b.beat);
  // Bar phase: structural arrivals land on downbeats.
  const votes = [0, 0, 0, 0];
  for (let k = 2; k < beatCount; k++) votes[k % 4] += Math.max(0, I[k] - (I[k - 1] + I[k - 2]) / 2) ** 2;
  for (const a of accepted) votes[a.beat % 4] += a.score;
  const downbeat = votes.indexOf(Math.max(...votes));
  // Exact arrival: the beat where the full level arrives (not the steepest
  // part of a riser), preferring a downbeat when it is nearly as convincing.
  const series = Float32Array.from(data.energy, (e, i) => .45 * e + .55 * data.bass[i]);
  const drops = [];
  for (const candidate of accepted) {
    const target = mean(series, frameOf(data.offset + (candidate.beat + 1) * period), frameOf(data.offset + (candidate.beat + 8) * period)) || 1e-6;
    const arrival = k => {
      const f = frameOf(data.offset + k * period), beatFrames = Math.max(1, Math.round(period / dt));
      return Math.min(1, mean(series, f, f + beatFrames * 2) / target) - mean(series, f - beatFrames, f) / target;
    };
    let chosen = candidate.beat, strength = -Infinity;
    for (let k = candidate.beat - 4; k <= candidate.beat + 4; k++) {
      if (k < 4 || k >= beatCount - 4) continue;
      const value = arrival(k) - (k % 4 === downbeat ? 0 : .06);
      if (value > strength) { strength = value; chosen = k; }
    }
    if (drops.length && chosen - drops.at(-1).beat < 16) continue;
    drops.push({ beat: chosen, score: candidate.score, strength: clamp(.55 + candidate.post * .45) });
  }
  // Manual corrections from the timeline win over detection.
  const edits = data.dropEdits;
  if (edits) {
    for (const time of edits.remove ?? []) {
      const index = drops.findIndex(d => Math.abs(data.offset + d.beat * period - time) < period * 2);
      if (index >= 0) drops.splice(index, 1);
    }
    for (const time of edits.add ?? []) {
      const beat = Math.round((time - data.offset) / period);
      if (beat < 4 || beat >= beatCount - 1 || drops.some(d => Math.abs(d.beat - beat) < 8)) continue;
      drops.push({ beat, score: 1, strength: clamp(.55 + mean(I, beat, beat + 16) * .45), manual: true });
    }
    drops.sort((a, b) => a.beat - b.beat);
  }
  // Buildups: the stretch before each drop that withholds the drop's bass or
  // climbs in brightness, 8 to 32 beats, never overlapping the previous drop.
  const builds = [];
  for (const [index, drop] of drops.entries()) {
    const floor = index ? drops[index - 1].beat + 8 : 0, postB = mean(Bn, drop.beat, drop.beat + 8), postI = mean(I, drop.beat, drop.beat + 8);
    const withheld = (a, b) => mean(Bn, a, b) < postB * .82 || mean(I, a, b) < postI * .8 || mean(T, (a + b) >> 1, b) > mean(T, a, (a + b) >> 1) * 1.04;
    let length = 8;
    if (withheld(drop.beat - 16, drop.beat - 8)) length = 16;
    if (length === 16 && withheld(drop.beat - 32, drop.beat - 16) && withheld(drop.beat - 24, drop.beat - 16)) length = 32;
    const startBeat = Math.max(floor, drop.beat - length);
    if (drop.beat - startBeat < 4) continue;
    const rolls = [];
    for (let k = startBeat; k < drop.beat; k++) rolls.push(S[k] >= 4 ? 4 : S[k] >= 2 ? 2 : 1);
    // Pre-drop gap: the loudness falls out in the final two beats.
    const dropTime = data.offset + drop.beat * period, reference = mean(data.energy, frameOf(dropTime - period * 6), frameOf(dropTime - period * 2));
    let gap = null;
    // Each frame's window reaches ~93 ms ahead, so start before the drop's attack.
    for (let f = frameOf(dropTime - .12); f >= frameOf(dropTime - period * 2); f--) {
      if (mean(data.energy, f - 1, f + 2) < reference * .45) gap = f * dt; else break;
    }
    builds.push({ start: data.offset + startBeat * period, end: dropTime, startBeat, endBeat: drop.beat, rolls, gap: gap !== null && dropTime - gap >= period * .3 ? gap : null, drop: index });
  }
  // Monotone tension curve: elapsed build time plus measured brightness and
  // snare density. Once gathered, tension is held until the release.
  const curve = new Float32Array(data.energy.length);
  const riser = boxcar(Float32Array.from(data.treble, (t, i) => t + (data.highFlux?.[i] ?? 0) * .5), Math.max(1, Math.round(period / dt)));
  for (const build of builds) {
    const a = frameOf(build.start), b = frameOf(build.end), base = riser[a] ?? 0;
    let top = base; for (let f = a; f < b; f++) top = Math.max(top, riser[f]);
    let held = 0;
    for (let f = a; f < b; f++) {
      const progress = (f - a) / Math.max(1, b - a), measured = clamp((riser[f] - base) / (top - base + 1e-6));
      held = Math.max(held, clamp(.6 * progress ** 1.5 + .4 * measured));
      curve[f] = build.gap !== null && f * dt >= build.gap ? 1 : held;
    }
  }
  return { drops: drops.map(d => ({ ...d, time: data.offset + d.beat * period })), builds, buildCurve: curve, downbeat, candidates: candidates.slice(0, 40).map(c => ({ time: data.offset + c.beat * period, score: c.score })), intensity: I, bassNorm: Bn, levels: { level, best } };
}
