import './style.css';
import { savedCharacter, savePreference } from './preferences';
import { characters } from './characters';
import './overlay.css';
import { Stage } from './stage';
import { sampleAt } from './analysis.mjs';
import { setupOverlay, type DuetPacket } from './overlay';

document.title = 'Afterglow — Dancer 2';
document.querySelector('#app')!.innerHTML = '<button id="overlay-open" hidden></button><main><div class="workspace"><section class="preview-column"><div id="stage-shell" class="stage-shell"><div id="stage"></div></div></section></div></main>';
const initialCharacter = savedCharacter(characters.map(c => c.id), characters.find(c => c.id === 'arissa')?.id ?? characters[0].id, true);
const stage = new Stage(document.querySelector<HTMLElement>('#stage')!, initialCharacter);
stage.setOverlay(true);
let analysis: any, clock: DuetPacket | undefined, settingsKey = '', renderTime = 0, configTime = -Infinity;
const status = (message: string) => { document.querySelector('#overlay-character-status')!.textContent = message; };
async function character(id: string) {
  status('Loading character…');
  try {
    if (!await stage.loadCharacter(id)) return;
    savePreference('secondCharacter', id);
    stage.planChoreography(analysis);
    document.querySelector<HTMLSelectElement>('#overlay-character')!.value = stage.characterId;
    status('Synced to the studio song');
  } catch { document.querySelector<HTMLSelectElement>('#overlay-character')!.value = stage.characterId; status('Could not load that character. Previous dancer kept.'); }
}
setupOverlay(stage, { companion: true, recording: () => false, togglePlay: () => window.desktop!.toggleDuetPlay(), toast: status, character });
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
  if (replan) stage.planChoreography(analysis);
}
window.desktop!.onDuetState(applyPacket);
void window.desktop!.duetSnapshot().then(packet => { if (packet) applyPacket(packet); });
void stage.ready.then(() => { document.querySelector<HTMLSelectElement>('#overlay-character')!.value = stage.characterId; status('Synced to the studio song'); }).catch(() => status('Character could not load.'));
function animate() {
  requestAnimationFrame(animate);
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
