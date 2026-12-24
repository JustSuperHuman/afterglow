import { LiveAnalyzer } from './live.mjs';
import workletUrl from './live-capture.worklet.js?worker&url';

export type LiveSource = { id: string; label: string };
export const systemSource = 'system';

/** System audio (loopback) or an audio input, streamed into the live analyzer. */
export class LiveInput {
  analyzer = new LiveAnalyzer();
  running = false;
  label = '';
  onStop: (reason: string) => void = () => {};
  private context?: AudioContext;
  private stream?: MediaStream;
  private node?: AudioWorkletNode;
  private arrived = 0;
  private generation = 0;

  /** System audio in the desktop app, then every audio input the OS lists. */
  static async sources(): Promise<LiveSource[]> {
    const list: LiveSource[] = window.desktop ? [{ id: systemSource, label: 'This computer' }] : [];
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      devices.filter(d => d.kind === 'audioinput' && d.deviceId !== 'communications').forEach((d, i) => list.push({ id: d.deviceId, label: d.label || (d.deviceId === 'default' ? 'Default input' : `Audio input ${i + 1}`) }));
    } catch { /* No device list: system audio remains. */ }
    return list;
  }

  async start(source: LiveSource) {
    this.stop();
    const generation = this.generation;
    const stream = source.id === systemSource ? await systemAudio() : await navigator.mediaDevices.getUserMedia({ audio: { deviceId: { exact: source.id }, echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 2 } });
    await this.connect(stream, source.label, generation);
  }

  /** Any audio stream; also used by the automated desktop check. */
  async attach(stream: MediaStream, label: string) {
    this.stop();
    await this.connect(stream, label, this.generation);
  }

  private async connect(stream: MediaStream, label: string, generation: number) {
    const canceled = () => generation !== this.generation;
    if (canceled()) { stream.getTracks().forEach(t => t.stop()); throw new DOMException('Live input canceled.', 'AbortError'); }
    const context = new AudioContext({ latencyHint: 'interactive' });
    this.context = context; this.stream = stream;
    try {
      await context.audioWorklet.addModule(workletUrl);
      if (canceled()) throw new DOMException('Live input canceled.', 'AbortError');
      const node = new AudioWorkletNode(context, 'afterglow-live-capture', { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1], channelCountMode: 'explicit', channelCount: 2 });
      this.node = node;
      node.port.onmessage = (event: MessageEvent<Float32Array>) => {
        if (!canceled()) { this.analyzer.push(event.data); this.arrived = performance.now(); }
      };
      // The graph only pulls a stream through nodes that reach the output. The
      // capture node writes silence there, so nothing is heard twice.
      context.createMediaStreamSource(stream).connect(node).connect(context.destination);
      for (const track of stream.getAudioTracks()) track.onended = () => { if (this.stream === stream) { this.stop(); this.onStop('The audio source was disconnected.'); } };
      await context.resume();
      if (canceled()) throw new DOMException('Live input canceled.', 'AbortError');
      Object.assign(this, { context, stream, node, label, running: true, analyzer: new LiveAnalyzer(), arrived: performance.now() });
    } catch (error) {
      stream.getTracks().forEach(t => t.stop());
      if (!canceled()) this.stop();
      else if (context.state !== 'closed') void context.close().catch(() => {});
      throw error;
    }
  }

  stop() {
    this.generation++;
    if (!this.running && !this.context) return;
    this.running = false;
    this.node?.port.close(); this.node?.disconnect();
    this.stream?.getTracks().forEach(t => t.stop());
    if (this.context && this.context.state !== 'closed') void this.context.close().catch(() => {});
    this.context = undefined; this.stream = undefined; this.node = undefined;
  }

  /**
   * Song time heard now: the newest captured sample plus the time since it
   * arrived (capped, so a stalled source does not run on), less the visual
   * trim. Loopback taps the mix just before the output device, so the device's
   * own latency is left to the Visual sync slider.
   */
  time(delay = 0) {
    const a = this.analyzer;
    return Math.max(0, a.time + Math.min(.06, (performance.now() - this.arrived) / 1000) - delay);
  }
}

async function systemAudio() {
  if (!window.desktop) throw new Error('System audio needs the desktop app. Choose an audio input instead.');
  const stream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: true });
  // Only the sound is used; the screen track is required by the API and dropped at once.
  for (const track of stream.getVideoTracks()) { track.stop(); stream.removeTrack(track); }
  if (!stream.getAudioTracks().length) throw new Error('System audio capture is not available on this computer.');
  return stream;
}
