import type { Stage } from './stage';
import type { AudioEngine } from './audio';
import type { DuetPacket, TransportInfo } from './overlay';

/** One audio owner; the second renderer receives the score once, then a clock. */
export function duetSource(stage: Stage, audio: AudioEngine, getAnalysis: () => any, togglePlay: () => void, transport: () => TransportInfo) {
  const bridge = window.desktop;
  bridge?.onDuetPlay(togglePlay);
  let last = -Infinity, previousAnalysis: any, previousSignature = '';
  return (time: number) => {
    if (!bridge?.publishDuet) return;
    const now = performance.timeOrigin + performance.now();
    if (now - last < 30) return;
    last = now;
    const analysis = getAnalysis();
    const signature = JSON.stringify([stage.settings, analysis?.bpm, analysis?.offset, analysis?.dropEdits]);
    const packet: DuetPacket = { time: analysis ? audio.time : time, sentAt: now, playing: analysis ? audio.playing : true, duration: audio.duration || Infinity };
    packet.transport = transport();
    if (analysis !== previousAnalysis || signature !== previousSignature) {
      packet.analysis = analysis ?? null; packet.settings = stage.settings;
      previousAnalysis = analysis; previousSignature = signature;
    }
    bridge.publishDuet(packet);
  };
}
