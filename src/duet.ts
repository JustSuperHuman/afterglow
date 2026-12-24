import type { Stage } from './stage';
import type { DuetPacket, SecondDancer, TransportInfo } from './overlay';

type Clock = { time: number; playing: boolean; duration: number };

/** One audio owner; the second renderer receives the score once, then a clock.
 * A live score changes as it is heard, so it is resent with each replan and
 * every two seconds for its newest frames. */
export function duetSource(stage: Stage, clock: () => Clock, getAnalysis: () => any, portable: (data: any) => any, togglePlay: () => void, transport: () => TransportInfo, second: () => SecondDancer) {
  const bridge = window.desktop;
  bridge?.onDuetPlay(togglePlay);
  let last = -Infinity, previousAnalysis: any, previousSignature = '';
  return (time: number) => {
    if (!bridge?.publishDuet) return;
    const now = performance.timeOrigin + performance.now();
    if (now - last < 30) return;
    last = now;
    const analysis = getAnalysis(), current = clock();
    const score = analysis?.live ? [analysis.session, analysis.version, Math.floor((analysis.elapsed ?? 0) / 2)] : [analysis?.bpm, analysis?.offset, analysis?.dropEdits];
    const partner = second(), signature = JSON.stringify([stage.settings, score, partner]);
    const packet: DuetPacket = { time: analysis ? current.time : time, sentAt: now, playing: analysis ? current.playing : true, duration: current.duration || Infinity };
    packet.transport = transport();
    if (analysis !== previousAnalysis || signature !== previousSignature) {
      packet.analysis = analysis ? portable(analysis) : null; packet.settings = stage.settings; packet.second = partner;
      previousAnalysis = analysis; previousSignature = signature;
    }
    bridge.publishDuet(packet);
  };
}
