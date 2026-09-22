import './controller.css';
import type { ControllerState, ControllerCommand } from './overlay';

const bridge = window.desktop!;
document.title = 'Afterglow — Floating controls';
document.querySelector('#app')!.innerHTML = `
<header class="panel-caption"><span><i></i> Afterglow <b>CONTROLS</b></span><button id="panel-close" aria-label="Close controls" title="Close controls; dancers keep playing">×</button></header>
<main class="panel-main">
  <div class="panel-heading"><span>NOW PLAYING</span><span id="panel-status">Waiting for the studio</span></div>
  <h1 id="panel-track">No track loaded</h1>
  <div class="panel-times"><output id="panel-time">0:00</output><span id="panel-duration">0:00</span></div>
  <input id="panel-seek" aria-label="Song position" type="range" min="0" max="0" step="0.01" value="0" disabled/>
  <div class="panel-transport">
    <button id="panel-restart" title="Restart song" aria-label="Restart song" disabled>↤</button>
    <button id="panel-back" aria-label="Back 10 seconds" disabled>−10s</button>
    <button id="panel-play" class="panel-primary" disabled>Play</button>
    <button id="panel-forward" aria-label="Forward 10 seconds" disabled>+10s</button>
    <button id="panel-loop" aria-pressed="false" disabled>Loop</button>
  </div>
  <label class="panel-volume" for="panel-volume">Volume <input id="panel-volume" type="range" min="0" max="100" value="70"/><output id="panel-volume-value">70%</output></label>
  <div class="panel-scene"><button id="panel-clean" disabled>Clean capture</button><button id="panel-restore" disabled>Show dancer controls</button><button id="panel-studio">Overlay</button></div>
  <p class="panel-hint">Drag the title bar outside your recording area or onto another monitor. This panel stays visible during clean capture.</p>
</main>`;
const element = <T extends HTMLElement>(id: string) => document.querySelector<T>(`#${id}`)!;
const seek = element<HTMLInputElement>('panel-seek'), volume = element<HTMLInputElement>('panel-volume');
let state: ControllerState | undefined, scrubbing = false, overlay = false;
const format = (seconds: number) => { seconds = Math.max(0, Math.floor(seconds || 0)); return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`; };
const duration = () => state?.loaded && Number.isFinite(state.duration) ? state.duration : 0;
const time = () => Math.min(duration(), (state?.time ?? 0) + (state?.playing && state.loaded ? Math.max(0, (performance.timeOrigin + performance.now() - state.sentAt) / 1000) : 0));
function command(action: ControllerCommand['action'], value?: number) {
  void bridge.controllerCommand({ action, value }).catch(() => { element('panel-status').textContent = 'Could not reach the studio'; });
}
function receive(next: ControllerState) {
  if (state && next.sentAt < state.sentAt) return;
  state = next;
  element('panel-track').textContent = next.title;
  element('panel-duration').textContent = format(duration());
  element('panel-status').textContent = !next.loaded ? 'Load a song in Studio' : next.locked ? 'Transport locked' : next.playing ? 'Playing · both dancers synced' : 'Paused';
  const disabled = !next.loaded || next.locked;
  for (const id of ['panel-seek', 'panel-restart', 'panel-back', 'panel-play', 'panel-forward', 'panel-loop']) element<HTMLButtonElement>(id).disabled = disabled;
  element('panel-play').textContent = next.playing && next.loaded ? 'Pause' : 'Play';
  element('panel-loop').setAttribute('aria-pressed', String(next.loop));
  seek.max = String(duration());
  if (document.activeElement !== volume) { volume.value = String(next.volume); element('panel-volume-value').textContent = `${Math.round(next.volume)}%`; }
}
function receiveMode(mode: Awaited<ReturnType<typeof bridge.windowMode>>) {
  overlay = mode.enabled;
  element<HTMLButtonElement>('panel-clean').disabled = !overlay || !mode.controls;
  element<HTMLButtonElement>('panel-restore').disabled = !overlay || mode.controls;
  element('panel-studio').textContent = overlay ? 'Studio' : 'Overlay';
}
bridge.onControllerState(receive); void bridge.controllerSnapshot().then(snapshot => { if (snapshot) receive(snapshot); });
bridge.onWindowMode(receiveMode); void bridge.windowMode().then(receiveMode);
element('panel-close').onclick = () => { void bridge.windowAction('close'); };
element('panel-play').onclick = () => command('toggle');
element('panel-restart').onclick = () => command('seek', 0);
element('panel-back').onclick = () => command('seek', Math.max(0, time() - 10));
element('panel-forward').onclick = () => command('seek', Math.min(duration(), time() + 10));
element('panel-loop').onclick = () => command('loop');
seek.onpointerdown = () => { scrubbing = true; };
seek.oninput = () => { element('panel-time').textContent = format(Number(seek.value)); };
seek.onchange = () => { const value = Number(seek.value); command('seek', value); if (state) state = { ...state, time: value, sentAt: performance.timeOrigin + performance.now() }; scrubbing = false; };
seek.onpointercancel = seek.onblur = () => { scrubbing = false; };
volume.oninput = () => { element('panel-volume-value').textContent = `${volume.value}%`; command('volume', Number(volume.value)); };
element('panel-clean').onclick = () => { void bridge.hideOverlayControls().then(receiveMode); };
element('panel-restore').onclick = () => { void bridge.showOverlayControls().then(receiveMode); };
element('panel-studio').onclick = () => { void bridge.setOverlay(!overlay).then(receiveMode); };
document.addEventListener('keydown', event => {
  if (event.code === 'Space' && !['INPUT', 'BUTTON', 'SELECT'].includes((event.target as HTMLElement).tagName) && state?.loaded && !state.locked) { event.preventDefault(); command('toggle'); }
});
function animate() { requestAnimationFrame(animate); if (!scrubbing) { seek.value = String(time()); element('panel-time').textContent = format(time()); } }
animate();
