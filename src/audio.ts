export class AudioEngine {
  context = new AudioContext();
  gain = this.context.createGain();
  recording = this.context.createMediaStreamDestination();
  buffer?: AudioBuffer;
  source?: AudioBufferSourceNode;
  playing = false;
  offset = 0;
  started = 0;
  private generation = 0;
  onEnd = () => {};
  constructor() { this.gain.connect(this.context.destination); this.gain.connect(this.recording); this.gain.gain.value = .7; }
  get duration() { return this.buffer?.duration ?? 0; }
  get time() { return Math.min(this.duration, this.offset + (this.playing ? this.context.currentTime - this.started : 0)); }
  private lastHeard = { generation: -1, time: 0 };
  /** Seconds between the graph clock and the speaker, as the device reports it. */
  get latency() { const c = this.context as AudioContext & { outputLatency?: number }; return Math.max(0, (c.outputLatency || 0) + (c.baseLatency || 0)); }
  /**
   * Song time the listener hears now. The output timestamp maps the sample at
   * the speaker to performance.now(), which also smooths the render-quantum
   * steps of currentTime. `delay` (seconds, may be negative) is a manual
   * visual-sync trim. Holds at the seek point until sound emerges and never
   * steps backwards within one playback.
   */
  heardTime(delay = 0, compensate = true) {
    if (!this.playing) return this.time;
    let now = this.context.currentTime - (compensate ? this.latency : 0);
    const stamp = compensate ? this.context.getOutputTimestamp?.() : undefined;
    if (stamp?.contextTime && stamp.performanceTime) now = stamp.contextTime + (performance.now() - stamp.performanceTime) / 1000;
    // Never ahead of what the graph has rendered, apart from a negative trim.
    now = Math.min(now, this.context.currentTime);
    const time = Math.min(this.duration, this.offset + Math.max(0, now - this.started - delay));
    if (this.lastHeard.generation === this.generation && time < this.lastHeard.time) return this.lastHeard.time;
    this.lastHeard = { generation: this.generation, time };
    return time;
  }
  async decode(bytes: ArrayBuffer) {
    const buffer = await this.context.decodeAudioData(bytes);
    if (buffer.duration > 1200) throw new Error('Please use a track under 20 minutes.');
    if (buffer.duration < .5) throw new Error('This track is too short to analyze.');
    const rate = 11025;
    const offline = new OfflineAudioContext(1, Math.ceil(buffer.duration * rate), rate);
    const source = offline.createBufferSource(); source.buffer = buffer; source.connect(offline.destination); source.start();
    const mono = await offline.startRendering();
    return { buffer, samples: mono.getChannelData(0).slice(), sampleRate: rate };
  }
  load(buffer: AudioBuffer) { this.pause(); this.buffer = buffer; this.offset = 0; }
  async play() {
    if (!this.buffer || this.playing) return;
    const generation = ++this.generation;
    await this.context.resume();
    if (generation !== this.generation) return;
    if (this.offset >= this.duration - .01) this.offset = 0;
    const source = this.context.createBufferSource(); source.buffer = this.buffer; source.connect(this.gain);
    this.source = source; this.started = this.context.currentTime; this.playing = true;
    source.onended = () => { source.disconnect(); if (this.source !== source || !this.playing) return; this.offset = this.duration; this.playing = false; this.source = undefined; this.onEnd(); };
    source.start(0, this.offset);
  }
  pause() { this.generation++; const time = this.time; this.playing = false; this.source?.stop(); this.source?.disconnect(); this.source = undefined; this.offset = time; }
  async seek(time: number) { const playing = this.playing; this.pause(); this.offset = Math.max(0, Math.min(this.duration, time)); if (playing) await this.play(); }
}
