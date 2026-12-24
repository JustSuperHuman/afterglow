// Live input capture: downmix to mono, low-pass below the new Nyquist, and
// resample to 11,025 Hz for the live analyzer. Posts ~23 ms blocks. Its
// output (connected only so the stream is pulled) stays silent.
const rate = 11025, cutoff = 4200;
class LiveCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / rate; this.phase = 0; this.previous = 0;
    // Four one-pole stages: a gentle but steep enough anti-alias filter.
    this.alpha = 1 - Math.exp(-2 * Math.PI * cutoff / sampleRate); this.poles = new Float32Array(4);
    this.block = new Float32Array(256); this.filled = 0;
  }
  process(inputs) {
    const input = inputs[0];
    if (!input || !input.length) return true;
    const channels = input.length, frames = input[0].length, poles = this.poles, alpha = this.alpha;
    for (let i = 0; i < frames; i++) {
      let s = 0;
      for (let c = 0; c < channels; c++) s += input[c][i];
      s /= channels;
      for (let p = 0; p < 4; p++) { poles[p] += (s - poles[p]) * alpha; s = poles[p]; }
      this.phase += 1;
      if (this.phase >= this.step) {
        // Linear interpolation between the last two filtered samples.
        this.phase -= this.step;
        const u = 1 - this.phase;
        this.block[this.filled++] = this.previous + (s - this.previous) * u;
        if (this.filled === this.block.length) { this.port.postMessage(this.block.slice(0)); this.filled = 0; }
      }
      this.previous = s;
    }
    return true;
  }
}
registerProcessor('afterglow-live-capture', LiveCapture);
