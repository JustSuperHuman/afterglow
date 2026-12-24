// Live input analysis. The same per-frame features as analysis.mjs, computed
// causally from a stream (system audio or an audio input), with a running beat
// clock, build prediction and drop counting. Nothing reads the future: a drop
// is counted a fraction of a beat after it lands, then confirmed or retracted
// once eight counts have shown whether it holds.
import { clamp, fft } from './analysis.mjs';
import { frameLatency, quantile } from './structure.mjs';

export const liveRate = 11025;
const size = 1024, hop = 256, dt = hop / liveRate, bandCount = 24;
/** Seconds of frame data handed to the renderer (and the second dancer). */
const history = 90;
/** Counts planned ahead of the beat being heard. */
export const liveHorizon = 32;
const silenceLevel = 3e-4, minimumSong = 30;
const mean = (values, a, b) => { let s = 0, n = 0; for (let i = Math.max(0, a); i < Math.min(values.length, b); i++) { s += values[i]; n++; } return n ? s / n : 0; };
const hann = Float32Array.from({ length: size }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / (size - 1)));
const bandOf = Array.from({ length: size / 2 }, (_, j) => { const freq = j * liveRate / size; return Math.min(bandCount - 1, Math.max(0, Math.floor(Math.log2(freq / 35) / Math.log2(5500 / 35) * bandCount))); });

/** A Float32Array that grows by doubling; `view()` is the filled part. */
class Series {
  constructor(width = 1) { this.width = width; this.data = new Float32Array(2048 * width); this.length = 0; }
  push(value) { this.reserve(this.length + 1); this.data[this.length++] = value; }
  reserve(n) { if (n * this.width <= this.data.length) return; const next = new Float32Array(Math.max(n * this.width, this.data.length * 2)); next.set(this.data); this.data = next; }
  at(i) { return this.data[i]; }
  view(from = 0) { return this.data.subarray(from * this.width, this.length * this.width); }
  values() { return this.data.subarray(0, this.length); }
}
/** Song-relative reference level: a high quantile of a strided sample. */
const reference = (series, p, floor = 1e-6) => {
  const n = series.length, stride = Math.max(1, Math.floor(n / 3000)), picked = new Float64Array(Math.ceil(n / stride));
  for (let i = 0; i < picked.length; i++) picked[i] = series.data[i * stride];
  return Math.max(floor, quantile(picked, p));
};

/** Causal onset picker: a peak two frames old above a trailing adaptive threshold. */
class Onsets {
  constructor(minimumGap = .07) { this.minimumGap = minimumGap; this.times = new Series(); this.strengths = new Series(); this.floor = .04; this.peak = 1; }
  update(series, i) {
    if (i < 22) return;
    const v = series[i];
    if (v < series[i - 1] || v < series[i - 2] || v < series[i + 1] || v < series[i + 2]) return;
    const local = mean(series, i - 20, i + 3);
    if (v < local * 1.45 + this.floor) return;
    const time = i * dt + frameLatency, strength = clamp(v / this.peak), last = this.times.length - 1;
    if (last >= 0 && time - this.times.at(last) < this.minimumGap) {
      if (strength > this.strengths.at(last)) { this.times.data[last] = time; this.strengths.data[last] = strength; }
      return;
    }
    this.times.push(time); this.strengths.push(strength);
  }
  calibrate(series) {
    this.floor = quantile(series.values(), .5) * .5 + .04;
    if (this.strengths.length > 8) this.peak = Math.max(.2, quantile(this.strengths.values(), .95) * this.peak);
  }
}

export class LiveAnalyzer {
  constructor() {
    this.ring = new Float32Array(4096); this.total = 0; this.frameCount = 0;
    this.real = new Float32Array(size); this.imag = new Float32Array(size); this.previous = new Float32Array(size / 2);
    this.session = 0; this.version = 0; this.silentFrames = Infinity; this.listening = false;
    /** Offline candidates need .35 against the whole song; with only the song
     * so far, .5 (calibrated with scripts/diagnose-live.mjs). */
    this.minimumScore = .5;
    /** Seconds of silence that end a song; 0 keeps one song until `reset()`. */
    this.songGap = 1.2;
    this.data = { live: true, session: 0, version: 0, dt, bandCount, bpm: 120, offset: 0, duration: 0, silent: false, confidence: 0, phrases: [], sections: [], cues: [], drops: [], builds: [], expected: [], hits: { kick: { times: new Float32Array(), strengths: new Float32Array() }, snare: { times: new Float32Array(), strengths: new Float32Array() }, vocal: { times: new Float32Array(), strengths: new Float32Array() } }, vocal: new Float32Array(), vocals: [], waveform: new Float32Array(1000) };
    this.reset();
  }

  /** Forget the current song. The next sound starts a new one. */
  reset() {
    this.songFrame = null; this.clock = null; this.confidence = 0; this.candidate = null; this.lockedAt = 0;
    this.raw = { energy: new Series(), bass: new Series(), treble: new Series(), flux: new Series(), low: new Series(), high: new Series(), peak: new Series(), pulse: new Series() };
    this.norm = { energy: new Series(), motionEnergy: new Series(), bass: new Series(), treble: new Series(), flux: new Series(), lowFlux: new Series(), highFlux: new Series(), buildCurve: new Series(), spectrum: new Series(bandCount) };
    this.rawBands = new Series(bandCount); this.novelty = new Series();
    this.refs = { energy: 1, bass: 1, treble: 1, flux: 1, low: 1, high: 1, bands: new Float32Array(bandCount).fill(1) };
    this.kick = new Onsets(); this.snare = new Onsets();
    this.beat = { time: new Series(), E: new Series(), B: new Series(), T: new Series(), headE: new Series(), headB: new Series(), S: new Series(), tension: new Series() };
    this.next = 0; this.acc = { e: 0, b: 0, t: 0, n: 0, he: 0, hb: 0, hn: 0 }; this.beatStart = 0;
    this.phraseVotes = new Array(16).fill(0);
    this.drops = []; this.builds = []; this.build = null; this.phrases = []; this.anchor = 0; this.evaluated = -1;
    this.dropBass = 0; this.bestScore = 0; this.quietUntil = -Infinity; this.motion = 0; this.held = 0; this.urgent = false;
    this.session++; this.changed('reset');
  }

  changed(reason, urgent = false) { this.version++; this.reason = reason; if (urgent) this.urgent = true; }

  /** Song seconds of the newest sample. */
  get time() { return this.songFrame === null ? 0 : (this.total - this.songFrame * hop) / liveRate; }
  get frames() { return this.norm.energy.length; }
  get beatCount() { return this.beat.E.length; }
  get dropCount() { return this.drops.length; }
  beatAt(t) { const c = this.clock; return c ? c.k0 + (t - c.t0) / c.period : 0; }
  /** When beat `k` began: as heard for past beats, projected for later ones. */
  beatTime(k) {
    const i = k - this.lockedAt, c = this.clock;
    if (!c) return 0;
    if (i >= 0 && i < this.beat.time.length) return this.beat.time.at(i);
    if (k >= this.next) return this.beatStart + (k - this.next) * c.period;
    return this.timeOf(k);
  }
  timeOf(k) { const c = this.clock; return c ? c.t0 + (k - c.k0) * c.period : 0; }

  /** Mono samples at 11,025 Hz, in any chunk size. */
  push(samples) {
    for (let i = 0; i < samples.length; i++) {
      this.ring[this.total++ & 4095] = samples[i];
      if (this.total >= size && (this.total - size) % hop === 0) this.frame((this.total - size) / hop);
    }
  }

  frame(global) {
    const start = global * hop, real = this.real, imag = this.imag;
    let rms = 0, peak = 0;
    for (let j = 0; j < size; j++) { const s = this.ring[(start + j) & 4095]; real[j] = s * hann[j]; imag[j] = 0; rms += s * s; if (j >= size - hop) peak = Math.max(peak, Math.abs(s)); }
    const energy = Math.sqrt(rms / size);
    // Silence between songs ends one and starts the next. Paused playback
    // captures digital silence, so the dancer settles instead of guessing.
    if (energy < silenceLevel) this.silentFrames++; else {
      if (this.songGap > 0 && this.silentFrames * dt >= this.songGap && this.songFrame !== null && this.time >= minimumSong) this.reset();
      this.silentFrames = 0;
    }
    if (this.songFrame === null) { if (energy < silenceLevel) return; this.songFrame = global; this.previous.fill(0); }
    this.listening = this.silentFrames * dt < 1;
    const f = global - this.songFrame;
    fft(real, imag);
    let lo = 0, hi = 0, onset = 0, low = 0, high = 0;
    this.rawBands.reserve(f + 1); const bands = this.rawBands.data, base = f * bandCount; bands.fill(0, base, base + bandCount);
    for (let j = 1; j < size / 2; j++) {
      const freq = j * liveRate / size, mag = Math.log1p(Math.hypot(real[j], imag[j]));
      bands[base + bandOf[j]] += mag;
      if (freq < 220) lo += mag;
      if (freq > 2500) hi += mag;
      const rise = Math.max(0, mag - this.previous[j]);
      if (freq < 5000) onset += rise;
      if (freq < 150) low += rise; else if (freq > 1500 && freq < 5000) high += rise;
      this.previous[j] = mag;
    }
    this.rawBands.length = f + 1;
    const r = this.raw;
    r.energy.push(energy); r.bass.push(lo); r.treble.push(hi); r.flux.push(onset); r.low.push(low); r.high.push(high); r.peak.push(peak);
    if ((f < 64 && f % 4 === 0) || f % 43 === 0) this.calibrate();
    const n = this.norm, refs = this.refs;
    n.energy.push(clamp(energy / refs.energy, 0, 1.5)); n.bass.push(clamp(lo / refs.bass, 0, 1.5)); n.treble.push(clamp(hi / refs.treble, 0, 1.5));
    n.flux.push(clamp(onset / refs.flux, 0, 1.5)); n.lowFlux.push(clamp(low / refs.low, 0, 1.5)); n.highFlux.push(clamp(high / refs.high, 0, 1.5));
    n.spectrum.reserve(f + 1);
    for (let b = 0; b < bandCount; b++) n.spectrum.data[base + b] = clamp(bands[base + b] / refs.bands[b]);
    n.spectrum.length = f + 1;
    this.motion += (n.energy.at(f) - this.motion) * (1 - Math.exp(-dt / .2)); n.motionEnergy.push(this.motion);
    this.kick.update(n.lowFlux.values(), f - 2); this.snare.update(n.highFlux.values(), f - 2);
    // Novelty needs twelve frames of context on each side, like the offline pass.
    // Kick onsets weigh extra, so the grid lands on the kick rather than offbeat hats.
    r.pulse.push(onset + low * 1.5);
    if (f >= 12) { const i = f - 12, local = mean(r.pulse.data, i - 12, i + 13); this.novelty.push(Math.max(0, r.pulse.at(i) - local * .8)); }
    if (f % 43 === 42 && f * dt >= 6) this.estimateTempo(f);
    this.track(f);
    n.buildCurve.push(this.held);
  }

  calibrate() {
    const r = this.raw, refs = this.refs;
    refs.energy = reference(r.energy, .98); refs.bass = reference(r.bass, .98); refs.treble = reference(r.treble, .98);
    refs.flux = reference(r.flux, .98); refs.low = reference(r.low, .98); refs.high = reference(r.high, .98);
    const n = this.rawBands.length, stride = Math.max(1, Math.floor(n / 1500)), picked = new Float64Array(Math.ceil(n / stride));
    for (let b = 0; b < bandCount; b++) { for (let i = 0; i < picked.length; i++) picked[i] = this.rawBands.data[i * stride * bandCount + b]; refs.bands[b] = Math.max(1e-6, quantile(picked, .98)); }
    if (this.norm.lowFlux.length > 43) { this.kick.calibrate(this.norm.lowFlux); this.snare.calibrate(this.norm.highFlux); }
  }

  /** Tempo and phase over the last twelve seconds, as in the offline search. */
  estimateTempo(f) {
    const end = f - 12, start = Math.max(0, end - Math.round(12 / dt)), novelty = this.novelty.data.subarray(start, end), count = novelty.length;
    let bestBpm = 120, bestScore = -Infinity, total = 0, tried = 0;
    for (let bpm = 70; bpm <= 180; bpm += .5) {
      const lag = 60 / bpm / dt; let score = 0;
      for (let i = Math.ceil(lag * 2); i < count - 1; i++) {
        const p = i - lag, k = Math.floor(p), mix = p - k;
        score += novelty[i] * (novelty[k] * (1 - mix) + novelty[k + 1] * mix) + novelty[i] * novelty[Math.round(i - lag * 2)] * .4;
      }
      score *= 1 + .08 * Math.exp(-Math.pow((bpm - 125) / 30, 2));
      total += score; tried++;
      if (score > bestScore) { bestScore = score; bestBpm = bpm; }
    }
    const confidence = clamp((bestScore / (total / tried + 1e-9) - 1) / 1.5);
    if (bestScore <= 0) return;
    this.confidence = confidence;
    const smooth = Float32Array.from(novelty, (v, i) => v + (novelty[i - 1] || 0) * .5 + (novelty[i + 1] || 0) * .5);
    const known = this.clock ? 60 / this.clock.base : 0;
    let phase = 0, phaseScore = -1, bpmOut = bestBpm;
    const centers = [bestBpm, bestBpm * 2, bestBpm / 2, ...(known ? [known] : [])].filter(b => b >= 70 && b <= 180);
    for (const center of centers) for (let bpm = Math.max(70, center - 1.5); bpm <= Math.min(180, center + 1.5); bpm += .1) {
      const period = 60 / bpm;
      for (let ph = 0; ph < period; ph += dt) {
        let sum = 0, n = 0;
        for (let t = ph; t < count * dt; t += period) { const p = t / dt, i = Math.floor(p), u = p - i; sum += (smooth[i] || 0) * (1 - u) + (smooth[i + 1] || 0) * u; n++; }
        // A slight preference for the tempo already locked keeps the grid steady.
        const score = sum / Math.sqrt(n || 1) * (known && Math.abs(bpm - known) < 1.6 ? 1.04 : 1);
        if (score > phaseScore) { phaseScore = score; bpmOut = bpm; phase = ph; }
      }
    }
    // Kick or offbeat bass? Both fit the same grid; the kick band's sharper
    // attacks decide which half of the beat is the downbeat.
    const low = this.raw.low.data, half = 60 / bpmOut / 2;
    const kickAt = ph => { let sum = 0; for (let t = ph; t < count * dt; t += 60 / bpmOut) { const i = start + Math.round(t / dt); sum += Math.max(low[i - 1] || 0, low[i] || 0, low[i + 1] || 0); } return sum; };
    if (kickAt((phase + half) % (2 * half)) > kickAt(phase) * 1.15) phase = (phase + half) % (2 * half);
    // How clearly the kick marks this phase against the rest of the beat.
    // Breaks and intros without kicks leave the clock coasting on its tempo.
    const beatsIn = Math.max(1, Math.floor(count * dt * bpmOut / 60)), firm = kickAt(phase) / beatsIn >= this.refs.low * .3;
    const clarity = !firm ? 0 : kickAt(phase) / ((kickAt((phase + half / 2) % (2 * half)) + kickAt((phase + half) % (2 * half)) + kickAt((phase + half * 1.5) % (2 * half))) / 3 + 1e-9);
    const period = 60 / bpmOut, origin = start * dt + phase + size / liveRate * .5, now = f * dt;
    // The grid beat nearest a second ago: well inside the window, recent enough to steer by.
    const beatTime = origin + Math.round((now - 1 - origin) / period) * period;
    this.steer(bpmOut, beatTime, confidence, now, clarity);
  }

  steer(bpm, beatTime, confidence, now, clarity = 2) {
    const period = 60 / bpm, clear = clarity >= 1.4;
    if (!this.clock) {
      if (confidence < .08 || (!clear && now < 14)) return;
      this.lock(period, beatTime, now); return;
    }
    const c = this.clock, ratio = period / c.base;
    if (!clear) { this.flip = 0; return; }
    if (Math.abs(ratio - 1) < .03) { c.base += (period - c.base) * .25; this.candidate = null; }
    else {
      // Another tempo, or the other octave of this one (a sparse intro can
      // suggest half time), held for three seconds running.
      this.candidate = this.candidate && Math.abs(this.candidate.period / period - 1) < .02 ? { period, count: this.candidate.count + 1 } : { period, count: 1 };
      if (this.candidate.count < 3 || confidence < .08) return;
      this.candidate = null;
      // Before any drop, start the count again on the new grid. After one,
      // an octave change would reshape every counted phrase, so only a
      // genuinely different tempo (a mix into the next song) moves the clock.
      if (!this.drops.length) { this.lock(period, beatTime, now); return; }
      if (Math.abs(ratio - 2) < .08 || Math.abs(ratio - .5) < .04) return;
      this.retime(now, period, period); this.changed('tempo', true); return;
    }
    // Phase: ease the clock toward the measured beat over about four counts,
    // never faster than 5%, so the dance clock never jumps. A grid half a beat
    // out (locked to offbeats before the kick came in) catches up at up to 12%.
    const b = this.beatAt(beatTime);
    let error = b - Math.round(b);
    const far = Math.abs(error) > .2;
    // A large error must repeat before the grid moves: one odd window is noise.
    this.flip = far && Math.sign(error) === Math.sign(this.lastError ?? 0) ? (this.flip ?? 0) + 1 : far ? 1 : 0;
    this.lastError = error;
    if (far && this.flip < 2) error = 0;
    const before = 60 / c.period;
    // Over the next second the clock drifts corr/period beats; close half the gap.
    const corr = .5 * error * c.base;
    this.retime(now, c.base, c.base * (1 + (far ? clamp(corr, -.12, .12) : clamp(corr, -.05, .05))));
    if (Math.abs(60 / c.base - before) > 1.5) this.changed('tempo');
  }

  /** Start the beat count on a grid through `beatTime`. Frame features stay. */
  lock(period, beatTime, now) {
    const first = beatTime + Math.floor((now - beatTime) / period) * period, relock = !!this.clock;
    this.clock = { t0: first, k0: 0, period, base: period };
    this.next = Math.ceil(this.beatAt(now) + 1e-9); this.beatStart = this.timeOf(this.next); this.lockedAt = this.next;
    this.anchor = this.next; this.acc = { e: 0, b: 0, t: 0, n: 0, he: 0, hb: 0, hn: 0 }; this.evaluated = -1;
    this.beat = { time: new Series(), E: new Series(), B: new Series(), T: new Series(), headE: new Series(), headB: new Series(), S: new Series(), tension: new Series() };
    this.phraseVotes = new Array(16).fill(0); this.build = null; this.builds = []; this.held = 0; this.flip = 0;
    this.phrases = [{ startBeat: this.next, endBeat: this.next + 16, kind: 'intro' }];
    // Arrivals heard before the lock (often the beat coming in) vote too.
    const levels = [];
    for (let k = Math.ceil(this.beatAt(0)); k < this.next; k++) {
      const a = Math.floor(this.timeOf(k) / dt), b = Math.max(a + 1, Math.floor(this.timeOf(k + 1) / dt));
      levels.push({ k, level: this.level(mean(this.raw.energy.data, a, Math.min(b, this.frames)), mean(this.raw.bass.data, a, Math.min(b, this.frames))) });
    }
    for (let j = 2; j < levels.length; j++) this.phraseVotes[(((levels[j].k - this.lockedAt) % 16) + 16) % 16] += Math.max(0, levels[j].level - (levels[j - 1].level + levels[j - 2].level) / 2) ** 2;
    this.changed(relock ? 'relock' : 'tempo', true);
  }

  retime(now, base, period) { const k = this.beatAt(now); Object.assign(this.clock, { t0: now, k0: k, base, period }); }

  level(e, b) { return .45 * e / this.refs.energy + .55 * b / this.refs.bass; }
  I(k) { return this.level(this.beat.E.at(k - this.lockedAt), this.beat.B.at(k - this.lockedAt)); }
  headI(k) { return this.level(this.beat.headE.at(k - this.lockedAt), this.beat.headB.at(k - this.lockedAt)); }
  /** Loudest 4-count stretch before beat `end`, judged with today's references
   * (early references are tiny, so a running maximum would be stale). */
  peak(end, head = false) {
    let top = 0, sum = 0;
    for (let j = this.lockedAt; j < end; j++) {
      sum += head ? this.headI(j) : this.I(j);
      if (j - 4 >= this.lockedAt) sum -= head ? this.headI(j - 4) : this.I(j - 4);
      if (j - 3 >= this.lockedAt) top = Math.max(top, sum / 4);
    }
    return top;
  }
  beatValue(series, k) { const i = k - this.lockedAt; return i >= 0 && i < series.length ? series.at(i) : NaN; }

  /** Beat bookkeeping, build tension, gap and drop detection, per frame. */
  track(f) {
    if (!this.clock) return;
    const center = f * dt + frameLatency, e = this.raw.energy.at(f), b = this.raw.bass.at(f), t = this.raw.treble.at(f);
    while (this.beatAt(center) >= this.next + 1) this.completeBeat();
    if (this.beatAt(center) < this.next) return;
    const a = this.acc, head = Math.min(.2, .45 * this.clock.period);
    a.e += e; a.b += b; a.t += t; a.n++;
    if (center - this.beatStart < head) { a.he += e; a.hb += b; a.hn++; }
    else if (this.evaluated < this.next && a.hn) { this.evaluated = this.next; this.detectDrop(this.next, a.he / a.hn, a.hb / a.hn); }
    this.trackGap(f, center);
    // Monotone tension curve, held through the build and full in the gap.
    const build = this.build;
    if (build) {
      const beat = this.beatAt(center), progress = clamp((beat - build.startBeat) / Math.max(1, build.endBeat - build.startBeat));
      this.held = Math.max(this.held, clamp(.6 * progress ** 1.5 + .4 * build.tension));
      if (build.gap !== null) this.held = 1;
    } else this.held = 0;
  }

  completeBeat() {
    const a = this.acc, k = this.next, s = this.beat;
    const n = Math.max(1, a.n), hn = Math.max(1, a.hn);
    s.time.push(this.beatStart); s.E.push(a.e / n); s.B.push(a.b / n); s.T.push(a.t / n); s.headE.push(a.hn ? a.he / hn : a.e / n); s.headB.push(a.hn ? a.hb / hn : a.b / n);
    const from = this.beatStart, to = this.timeOf(k + 1), times = this.snare.times;
    let snares = 0; for (let i = times.length - 1; i >= 0 && times.at(i) >= from - .03; i--) if (times.at(i) < to - .03) snares++;
    s.S.push(snares);
    this.next = k + 1; this.beatStart = to; this.acc = { e: 0, b: 0, t: 0, n: 0, he: 0, hb: 0, hn: 0 };
    // Phrase alignment before the first drop: arrivals vote for their place in 16.
    const i = k - this.lockedAt;
    if (i >= 2) this.phraseVotes[i % 16] += Math.max(0, this.I(k) - (this.I(k - 1) + this.I(k - 2)) / 2) ** 2;
    this.confirmDrops(k);
    this.updateBuild(k);
    this.updatePhrase(k + 1);
  }

  /** How much a stretch sounds like a build: bass held back while the top end,
   * the level or the snare density climbs. */
  tension(k) {
    const s = this.beat, i = k - this.lockedAt;
    if (i < 11) return 0;
    // Bass held back now: the last four counts, so an arriving bass line
    // (the beat coming in) is not mistaken for tension.
    const bassRef = Math.max(this.dropBass, reference(s.B, .9)), B4 = mean(s.B.data, i - 3, i + 1);
    const withheld = clamp((.8 - B4 / bassRef) / .5);
    const rise = clamp((mean(s.T.data, i - 3, i + 1) / (mean(s.T.data, i - 11, i - 3) + 1e-9) - 1.03) / .25);
    const lift = clamp((mean(s.E.data, i - 3, i + 1) / (mean(s.E.data, i - 11, i - 3) + 1e-9) - 1.03) / .3);
    // A roll is denser than the song's usual hats and claps.
    const usual = this.usualOnsets(), dense = Math.max(3, usual + 2);
    let rolls = 0; for (let j = i - 7; j <= i; j++) if (s.S.at(j) >= dense) rolls++;
    const roll = clamp(rolls / 4);
    return withheld * (.3 + .7 * Math.max(rise, lift, roll));
  }

  usualOnsets() { return this.beat.S.length ? quantile(this.beat.S.values(), .5) : 1; }
  rollOf(n) { const usual = this.usualOnsets(); return n >= Math.max(4, usual + 3) ? 4 : n >= Math.max(3, usual + 2) ? 2 : 1; }

  updateBuild(k) {
    const tension = this.tension(k), s = this.beat;
    s.tension.push(tension);
    const lastDrop = this.drops.at(-1), sinceDrop = lastDrop ? k - lastDrop.beat : Infinity;
    const build = this.build;
    if (!build) {
      const before = this.beatValue(s.tension, k - 1);
      if (tension >= .5 && before >= .45 && k - this.lockedAt >= 16 && sinceDrop >= 8) {
        let start = k - 1; while (start > k - 32 && this.beatValue(s.tension, start - 1) >= .4) start--;
        if (lastDrop) start = Math.max(start, lastDrop.beat + 8);
        const rolls = []; for (let j = start; j <= k; j++) rolls.push(this.rollOf(this.beatValue(s.S, j) || 0));
        this.build = { startBeat: start, endBeat: this.expectDrop(start, k), tension, gap: null, extended: 0, rolls };
        this.phrases.at(-1).kind = 'build';
        this.changed('build', true);
      }
      return;
    }
    build.tension = Math.max(build.tension * .98, tension);
    build.rolls.push(this.rollOf(s.S.at(k - this.lockedAt)));
    // The expected arrival passed without a drop: give it one more bar or
    // two (some builds overrun), then let the build go.
    if (k >= build.endBeat) {
      if (build.extended < 2 && tension >= .3) { build.endBeat += build.extended ? 8 : 4; build.extended++; build.gap = null; this.changed('build-extend'); }
      else this.cancelBuild();
    } else if (tension < .15 && build.gap === null && k - build.startBeat >= 6) this.cancelBuild();
  }

  cancelBuild() {
    this.build = null; this.held = 0;
    const phrase = this.phrases.at(-1); if (phrase?.kind === 'build') phrase.kind = this.phraseKind();
    this.changed('build-cancel', true);
  }

  /** Builds resolve on a phrase line: the next 16-count boundary at least
   * three counts out (the phrase grid follows the last drop, or before any
   * drop, the strongest arrivals so far). */
  expectDrop(start, k) {
    // With no clear arrivals yet, the build's own start is the best phrase line.
    const votes = Math.max(...this.phraseVotes);
    if (!this.drops.length && votes < .01) return start + 16 >= k + 3 ? start + 16 : start + 32;
    const anchor = this.drops.length ? this.anchor : this.lockedAt + this.phraseVotes.indexOf(votes);
    let beat = anchor + Math.ceil((Math.max(k + 3, start + 8) - anchor) / 16) * 16;
    if (beat - start > 32) beat = Math.max(k + 3, start + 32);
    return beat;
  }

  /** Pre-drop gap: loudness falls out during a build. A long silence is a break. */
  trackGap(f, center) {
    const build = this.build; if (!build) return;
    const i = this.next - this.lockedAt, recent = mean(this.beat.E.data, i - 6, i - 1);
    // Sustained for about a third of a beat, not a dip between claps.
    const span = Math.max(3, Math.round(this.clock.period * .3 / dt));
    let now = 0; for (let j = f - span + 1; j <= f; j++) now = Math.max(now, this.raw.energy.at(Math.max(0, j)));
    const beat = this.beatAt(center);
    if (build.gap === null && recent > 0 && now < recent * .45 && beat >= build.startBeat + 4) {
      build.gap = center - frameLatency;
      // The gap is the surest sign: the drop lands on the next beat or so,
      // whatever the phrase grid guessed. (A longer gap extends the build.)
      build.endBeat = Math.ceil(beat + .5);
      this.changed('gap', true);
    } else if (build.gap !== null && this.beatAt(center) - this.beatAt(build.gap) > 4) { build.gap = null; this.changed('gap-cleared'); }
  }

  /** A drop arrives near the song's loudest level, well above the counts before
   * it, after a build or a gap. Judged on the first ~0.2 s of the beat against
   * the same slice of earlier beats, so kick-heavy heads compare like with like. */
  detectDrop(k, headE, headB) {
    const i = k - this.lockedAt;
    const lastDrop = this.drops.at(-1), post = this.level(headE, headB);
    // Within 24 counts of a drop, only a clearly bigger arrival counts: the
    // earlier one was the build's last lift, and the drop moves here.
    const moves = lastDrop && k - lastDrop.beat < 24;
    if (i < 24 || k < this.quietUntil || (moves && (lastDrop.manual || k - lastDrop.beat < 4 || post < lastDrop.head * 1.15))) return;
    let gap = 0; while (gap < 6 && i - 1 - gap >= 0 && this.I(k - 1 - gap) < post * .55) gap++;
    const start = k - gap;
    let pre = 0, preE = 0, preB = 0, n = 0, preTension = 0;
    for (let j = start - 16; j < start; j++) {
      if (j < this.lockedAt) continue;
      pre += this.headI(j); preE += this.beat.headE.at(j - this.lockedAt); preB += this.beat.headB.at(j - this.lockedAt); n++;
      preTension = Math.max(preTension, this.beatValue(this.beat.tension, j) || 0);
    }
    if (n < 8) return;
    pre /= n; preE /= n; preB /= n;
    const peakHead = this.peak(start, true);
    // An arrival edge: well above the last four counts too, not a level
    // reached gradually (the offline pass asks the same of its candidates).
    let recent = 0; for (let j = k - 4; j < k; j++) recent += this.headI(j) / 4;
    // Deliberately permissive: this fires the release on the drop itself.
    // Whether it counts is decided eight counts later (`confirmDrops`).
    const gain = post >= pre * 1.15 && post >= recent * 1.25 && (headB >= preB * 1.15 || headE >= preE * 1.3);
    const loud = post >= peakHead * .7;
    // A drop brings the bass back near full; energy rising over a held-back
    // bass line is still the build.
    const bassRef = Math.max(this.dropBass, reference(this.beat.headB, .9));
    if (headB < bassRef * .6) return;
    const built = !!this.build || gap > 0 || preTension >= .35 || post >= pre * 1.4;
    if (!gain || !loud || !built) return;
    if (moves) this.removeDrop(lastDrop, 'drop-moved');
    const strength = clamp(.55 + .45 * Math.min(1, post / Math.max(1e-6, peakHead * 1.1)));
    let preFull = 0, m = 0; for (let j = Math.max(this.lockedAt, start - 16); j < start; j++) { preFull += this.I(j); m++; }
    this.addDrop({ beat: k, time: this.beatStart, head: post, start, pre: preFull / Math.max(1, m), peak: this.peak(start), strength, confirmed: false, score: post / pre });
  }

  addDrop(drop) {
    const k = drop.beat;
    this.drops.push(drop);
    if (this.build) {
      this.builds.push({ ...this.build, endBeat: k, drop: this.drops.length - 1 });
      this.build = null;
    }
    this.held = 0;
    // Phrases realign on the drop: the current one ends, the drop starts its own.
    const phrase = this.phrases.at(-1);
    if (phrase && phrase.startBeat < k) { phrase.endBeat = k; phrase.kind = phrase.kind === 'drop' ? 'groove' : phrase.kind; this.phrases.push({ startBeat: k, endBeat: k + 16, kind: 'drop' }); }
    else if (phrase) { phrase.kind = 'drop'; phrase.endBeat = k + 16; }
    this.anchor = k;
    this.changed('drop', true);
  }

  /** Eight counts on, a real drop is still up. A lift that fell away is retracted. */
  /** The offline candidate score (structure.mjs), with eight counts of
   * hindsight and the song so far standing in for the whole song. */
  dropScore(drop, k) {
    const from = this.lockedAt, s = this.beat, count = k + 1 - from;
    const raw = Array.from({ length: count }, (_, j) => this.I(from + j)), E = Array.from({ length: count }, (_, j) => s.E.at(j));
    const lo = quantile(raw, .05), hi = quantile(raw, .95), eLo = quantile(E, .05), eHi = quantile(E, .95);
    const I = j => j < from ? NaN : clamp((raw[j - from] - lo) / (hi - lo + 1e-6), 0, 1.25), En = j => j < from ? NaN : clamp((E[j - from] - eLo) / (eHi - eLo + 1e-6), 0, 1.25);
    const avg = (f, a, b) => { let sum = 0, n = 0; for (let j = Math.max(from, a); j < b; j++) { sum += f(j); n++; } return n ? sum / n : 0; };
    const b = drop.beat, start = drop.start, post8 = avg(I, b, b + 8);
    const gainE = avg(En, b, b + 8) - avg(En, start - 16, start), gainI = post8 - avg(I, start - 16, start);
    let area = 0; for (let j = b - 32; j < b; j++) area += clamp(post8 - (j >= from ? I(j) : post8), 0, 1);
    const rise = Math.max(0, avg(En, start - 4, start) - avg(En, start - 16, start - 8));
    const Is = Array.from({ length: count }, (_, j) => I(from + j));
    const level = Math.max(quantile(Is, .5), .65 * quantile(Is, .95));
    // Held, not a single loud bar: the second half keeps most of the first's level.
    const held = avg(I, b + 4, b + 8) >= avg(I, b, b + 4) * .75;
    // Withheld first: the eight counts before sit clearly below the arrival.
    // A re-entry after a one-bar fill inside a drop fails this; so does a
    // gradual swell.
    const withheld = avg(I, start - 8, start) <= post8 * .78;
    return { score: gainE + .5 * gainI + .6 * area / 32 + .4 * rise, level: post8 >= level, held, withheld, post8, threshold: level };
  }

  /** Manual correction: the drop is here (on the nearest beat to `at`, the
   * song time heard). A pending detection within eight counts is confirmed
   * and moved instead of adding a second drop. Returns the drop count. */
  markDrop(at = this.time) {
    if (!this.clock) return this.drops.length;
    const k = Math.max(this.lockedAt, Math.min(this.next, Math.round(this.beatAt(at))));
    const near = this.drops.find(d => Math.abs(d.beat - k) < 8);
    if (near) this.removeDrop(near, 'drop-moved');
    const strength = .9;
    this.addDrop({ beat: k, time: this.beatTime(k), head: Infinity, start: k, pre: 0, peak: 0, strength, confirmed: true, manual: true, score: 1 });
    this.drops.sort((a, b) => a.beat - b.beat);
    return this.drops.length;
  }

  /** Manual correction: the last drop was not one. Detection rests 16 counts. */
  unmarkDrop() {
    const last = this.drops.at(-1);
    if (last) { this.removeDrop(last, 'retract'); this.quietUntil = this.next + 16; }
    return this.drops.length;
  }

  /** Eight counts on, a real drop scores like one offline. The rest are retracted. */
  confirmDrops(k) {
    for (const drop of this.drops) {
      if (drop.confirmed || drop.manual || k < drop.beat + 7) continue;
      const judged = this.dropScore(drop, k);
      this.bestScore = Math.max(this.bestScore, judged.score);
      drop.score = judged.score;
      if (judged.level && judged.held && judged.withheld && judged.score >= Math.max(this.minimumScore, this.bestScore * .4)) { drop.confirmed = true; drop.post = this.level(mean(this.beat.E.data, drop.beat - this.lockedAt, drop.beat - this.lockedAt + 8), mean(this.beat.B.data, drop.beat - this.lockedAt, drop.beat - this.lockedAt + 8)); this.dropBass = Math.max(this.dropBass * .5, mean(this.beat.B.data, drop.beat - this.lockedAt, drop.beat - this.lockedAt + 8)); continue; }
      this.removeDrop(drop, 'retract');
      return;
    }
  }

  removeDrop(drop, reason) {
    const index = this.drops.indexOf(drop);
    this.drops.splice(index, 1);
    const build = this.builds.findIndex(b => b.drop === index);
    // The build led to wherever the drop really lands; hand it back.
    if (build >= 0) { const [restored] = this.builds.splice(build, 1); if (reason === 'drop-moved' && !this.build) this.build = { ...restored, drop: undefined, endBeat: this.next }; }
    const phrase = this.phrases.find(p => p.startBeat === drop.beat); if (phrase) phrase.kind = this.phraseKind();
    this.changed(reason, true);
  }

  phraseKind() {
    const s = this.beat, i = this.next - this.lockedAt;
    if (this.build) return 'build';
    const level = mean(Array.from({ length: Math.min(8, i) }, (_, j) => this.I(this.next - 1 - j)), 0, 8);
    const previous = this.phrases.at(-2), lastDrop = this.drops.at(-1);
    if (previous?.kind === 'drop' && lastDrop && level >= (lastDrop.post ?? lastDrop.peak) * .8) return 'drop';
    const levels = Array.from({ length: Math.min(256, i) }, (_, j) => this.I(this.next - 1 - j));
    if (level <= quantile(levels, .3)) return !this.drops.length && i < 48 ? 'intro' : 'break';
    return 'groove';
  }

  updatePhrase(k) {
    const phrase = this.phrases.at(-1); if (!phrase) return;
    if (k < phrase.endBeat) return;
    this.phrases.push({ startBeat: phrase.endBeat, endBeat: phrase.endBeat + 16, kind: 'groove' });
    this.phrases.at(-1).kind = this.phraseKind();
    this.changed('phrase');
  }

  /** Refresh the renderer's view of the newest frames; cheap enough per frame. */
  refresh() {
    const d = this.data, from = Math.max(0, this.frames - Math.round(history / dt));
    d.frameStart = from;
    for (const key of ['energy', 'motionEnergy', 'bass', 'treble', 'flux', 'lowFlux', 'highFlux', 'buildCurve']) d[key] = this.norm[key].view(from);
    d.spectrum = this.norm.spectrum.view(from);
    const since = from * dt;
    const hits = onsets => { const times = onsets.times.values(); let a = times.length; while (a > 0 && times[a - 1] >= since) a--; return { times: times.subarray(a), strengths: onsets.strengths.values().subarray(a) }; };
    d.hits = { kick: hits(this.kick), snare: hits(this.snare), vocal: d.hits.vocal };
    d.elapsed = this.time; d.listening = this.listening;
    // The beat clock is steered every second; the dance reads it every frame.
    const c = this.clock;
    if (c) { d.clock = { t0: c.t0, k0: c.k0, period: c.period }; d.bpm = 60 / c.period; d.offset = c.t0 - c.k0 * c.period; }
    return d;
  }

  /** The structural score: phrases, cues, builds and the expected drop, `now`
   * being the song time heard. Rebuilt when `version` changes. */
  snapshot(now = this.time) {
    const d = this.refresh(), c = this.clock;
    d.session = this.session; d.version = this.version; d.urgent = this.urgent; this.urgent = false;
    if (!c) { d.clock = undefined; d.bpm = 120; d.offset = 0; }
    d.confidence = this.confidence; d.silent = !c;
    const current = Math.floor(this.beatAt(now)), horizon = current + liveHorizon;
    d.duration = c ? Math.max(now + 1, this.beatTime(horizon)) : now + 8;
    d.keepBeat = current + 2; d.from = c ? Math.max(0, this.beatTime(current - 64)) : 0;
    const period = c?.period ?? .5, at = k => this.beatTime(k);
    const energyOver = (a, b) => { const n = this.norm.energy; return mean(n.data, Math.floor(a / dt), Math.min(n.length, Math.ceil(b / dt))); };
    // Phrases through the horizon: the current kind carries forward.
    const list = this.phrases.map(p => ({ ...p }));
    while (list.length && list.at(-1).endBeat < horizon) { const last = list.at(-1); list.push({ startBeat: last.endBeat, endBeat: last.endBeat + 16, kind: last.kind === 'build' ? 'groove' : last.kind }); }
    // Every phrase since the song began, for the timeline; planning itself is
    // windowed by `from`.
    const live = this.phrases.at(-1);
    d.phrases = list.map((p, index) => {
      const start = at(p.startBeat), end = Math.min(at(p.endBeat), d.duration);
      const energy = energyOver(start, Math.min(end, this.time)) || energyOver(at(live?.startBeat ?? p.startBeat) , this.time);
      const pace = energy < .08 ? .25 : ['intro', 'break', 'outro'].includes(p.kind) || energy < .45 ? .5 : 1;
      return { start, end, kind: p.kind, energy, bass: 0, level: energy, pace, startBeat: p.startBeat, move: [1, 2, 0, 3][index % 4], camera: p.kind === 'drop' ? index % 2 + 1 : index % 3, index, vocal: 0 };
    }).filter(p => p.end > p.start);
    if (!d.phrases.length) d.phrases = [{ start: 0, end: d.duration, kind: 'intro', energy: 0, bass: 0, level: 0, pace: .5, startBeat: 0, move: 0, camera: 0, index: 0, vocal: 0 }];
    d.sections = [];
    for (const p of d.phrases) { const last = d.sections.at(-1); if (last && last.kind === p.kind && p.kind !== 'drop') last.end = p.end; else d.sections.push({ start: p.start, end: p.end, kind: p.kind, energy: p.energy }); }
    d.drops = this.drops.map(drop => ({ beat: drop.beat, time: drop.time, score: drop.score, strength: drop.strength, confirmed: drop.confirmed }));
    d.cues = d.drops.map(drop => ({ time: drop.time, prepare: Math.max(0, drop.time - 16 * period), type: 'impact', label: 'Buildup → release', strength: drop.strength }));
    for (const p of d.phrases.slice(1)) if (p.kind !== 'drop') d.cues.push({ time: p.start, prepare: Math.max(0, p.start - 4 * period), type: 'transition', label: p.kind === 'build' ? 'Energy rise' : 'Scene transition', strength: .5 });
    const build = this.build;
    d.expected = build ? [{ time: at(build.endBeat), beat: build.endBeat }] : [];
    if (build) d.cues.push({ time: at(build.endBeat), prepare: at(build.startBeat), type: 'expected', label: 'Drop expected', strength: build.tension });
    d.cues.sort((a, b) => a.time - b.time);
    const shape = b => ({ start: at(b.startBeat), end: at(b.endBeat), startBeat: b.startBeat, endBeat: b.endBeat, rolls: b.rolls.length ? b.rolls : [1], gap: b.gap, drop: b.drop ?? d.drops.length });
    d.builds = [...this.builds.map(shape), ...(build ? [shape(build)] : [])];
    d.phraseShift = ((this.anchor % 16) + 16) % 16; d.downbeat = this.anchor % 4;
    d.dropCandidates = [];
    return d;
  }

  /** Waveform of the song so far, for the timeline. */
  waveform(bins = 1000) {
    const peak = this.raw.peak, out = new Float32Array(bins), n = peak.length;
    if (!n) return out;
    let top = 1e-6;
    for (let i = 0; i < bins; i++) { let m = 0; for (let j = Math.floor(i * n / bins); j < Math.max(Math.floor(i * n / bins) + 1, Math.floor((i + 1) * n / bins)); j++) m = Math.max(m, peak.at(Math.min(n - 1, j))); out[i] = m; top = Math.max(top, m); }
    for (let i = 0; i < bins; i++) out[i] = Math.min(1, out[i] / top);
    return out;
  }
}

/** A compact copy of a live score for another window: typed-array views
 * would otherwise carry their whole growing buffers across IPC. */
export function portable(data) {
  if (!data?.live) return data;
  const copy = { ...data, hits: { kick: { times: data.hits.kick.times.slice(), strengths: data.hits.kick.strengths.slice() }, snare: { times: data.hits.snare.times.slice(), strengths: data.hits.snare.strengths.slice() }, vocal: data.hits.vocal } };
  for (const key of ['energy', 'motionEnergy', 'bass', 'treble', 'flux', 'lowFlux', 'highFlux', 'buildCurve', 'spectrum']) copy[key] = data[key]?.slice();
  return copy;
}
