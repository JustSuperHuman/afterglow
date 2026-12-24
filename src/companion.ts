import './ui.css';
import './stage.css';
import { savedCharacter } from './preferences';
import { characters } from './characters';
import { Stage } from './stage';
import { sampleAt } from './analysis.mjs';
import { FrameClock, Stillness } from './frame-clock';
import { setupDancerWindow, showContent, type DuetPacket } from './overlay';

document.title = 'Afterglow — Dancer 2';
document.querySelector('#app')!.innerHTML = '<div id="stage-shell" class="stage-shell"><div id="stage"></div></div>';
const initialCharacter = savedCharacter(characters.map(c => c.id), characters.find(c => c.id === 'arissa')?.id ?? characters[0].id, true);
const stage = new Stage(document.querySelector<HTMLElement>('#stage')!, initialCharacter);
stage.setOverlay(true);
let analysis: any, clock: DuetPacket | undefined, settingsKey = '', renderTime = 0, configTime = -Infinity;
let wanted = initialCharacter;
/** The lead's settings choose who dances here. A dancer that cannot load leaves the current one on. */
async function character(id: string) {
  if (id === wanted) return; wanted = id;
  try { if (await stage.loadCharacter(id)) stage.planChoreography(analysis); } catch (error) { console.error(error); }
}
setupDancerWindow(stage, { companion: true });
function applyPacket(packet: DuetPacket) {
  if (!clock || packet.sentAt >= clock.sentAt) clock = packet;
  if (packet.sentAt < configTime) return;
  let replan = false;
  if ('analysis' in packet) { analysis = packet.analysis; replan = true; configTime = packet.sentAt; }
  if (packet.settings) {
    const key = JSON.stringify(packet.settings);
    if (key !== settingsKey) {
      if (stage.settings.palette !== packet.settings.palette) stage.setPalette(packet.settings.palette);
      if (stage.settings.colorMode !== packet.settings.colorMode) stage.setColorMode(packet.settings.colorMode);
      if (stage.settings.colorPace !== packet.settings.colorPace) stage.setColorPace(packet.settings.colorPace);
      Object.assign(stage.settings, packet.settings); settingsKey = key; replan = true; stage.resize();
    }
  }
  if (packet.second) { showContent(stage, packet.second.content); stage.overlayHandTrails = packet.second.handTrails; void character(packet.second.character); }
  if (replan) stage.planChoreography(analysis);
}
window.desktop!.onDuetState(applyPacket);
void window.desktop!.duetSnapshot().then(packet => { if (packet) applyPacket(packet); });
void stage.ready.catch(error => console.error(error));
const frameClock = new FrameClock();
let renderVisible = true;
window.desktop?.onRenderVisible(visible => { renderVisible = visible; });
const stillness = new Stillness();
for (const type of ['pointerdown', 'wheel', 'keydown', 'resize']) addEventListener(type, () => stillness.wake(performance.now()), { capture: true, passive: true });
/** While the song is paused, the same picture does not need drawing sixty times a second. */
function resting(now: number) {
  if (!analysis || !clock || clock.playing) { stillness.wake(now, 600); return false; }
  const box = stage.overlayFrame; return stillness.rests(now, `${clock.time}|${stage.characterId}|${stage.cast}|${settingsKey}|${box ? `${box.x},${box.y},${box.width},${box.height}` : ''}`);
}
function animate(now = performance.now()) {
  requestAnimationFrame(animate);
  if (!frameClock.due(now, !renderVisible || document.hidden || resting(now) ? 4 : stage.settings.frameRate === 'display' ? Infinity : 60)) return;
  if (!clock) return;
  const elapsed = clock.playing ? Math.max(0, (performance.timeOrigin + performance.now() - clock.sentAt) / 1000) : 0;
  renderTime = Math.min(clock.duration, clock.time + elapsed);
  stage.render(renderTime, analysis ? sampleAt(analysis, renderTime, stage.settings.lookahead) : undefined);
}
animate();
document.addEventListener('keydown', event => {
  if (event.code === 'Space' && !['SELECT', 'BUTTON', 'INPUT'].includes((event.target as HTMLElement).tagName)) { event.preventDefault(); window.desktop!.toggleDuetPlay(); }
});
window.__afterglow = { stage, getAnalysis: () => analysis, getTime: () => renderTime, getClock: () => clock, sampleAt };
