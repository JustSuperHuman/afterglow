import { persistControls, readPreference } from './preferences';
import type { Stage } from './stage';
import { characters } from './characters';

type WindowMode = { enabled: boolean; controls: boolean; clickThrough: boolean; shortcut: boolean; second: boolean; staggerEffects: boolean; frame?: { x: number; y: number; width: number; height: number } };
export type TransportInfo = { title: string; volume: number; loop: boolean; locked: boolean; loaded: boolean };
export type ControllerState = TransportInfo & { time: number; sentAt: number; playing: boolean; duration: number };
export type ControllerCommand = { action: 'toggle' | 'seek' | 'volume' | 'loop'; value?: number };
export type DuetPacket = { time: number; sentAt: number; playing: boolean; duration: number; analysis?: any; settings?: Stage['settings']; transport?: TransportInfo };
export type DesktopBridge = {
  musicLibrary: () => Promise<MusicLibraryState>; readMusic: (id: string) => Promise<{ name: string; bytes: Uint8Array }>;
  openMusicFolder: () => Promise<void>; onMusicLibrary: (callback: (state: MusicLibraryState) => void) => () => void;
  gpu: () => Promise<unknown>; saveVideo: (bytes: Uint8Array) => Promise<boolean>; openSource: (url: string) => Promise<void>;
  windowMode: () => Promise<WindowMode>; setOverlay: (enabled: boolean) => Promise<WindowMode>; hideOverlayControls: () => Promise<WindowMode>;
  windowAction: (action: 'close' | 'minimize' | 'maximize') => Promise<void>;
  showOverlayControls: () => Promise<WindowMode>; openController: () => Promise<void>;
  controllerSnapshot: () => Promise<ControllerState | undefined>; controllerCommand: (request: ControllerCommand) => Promise<void>;
  onControllerState: (callback: (state: ControllerState) => void) => () => void;
  onControllerCommand: (callback: (request: ControllerCommand) => void) => () => void;
  resizeStart: (edge: string, point: { x: number; y: number }) => void; resizeMove: (point: { x: number; y: number }) => void; resizeEnd: () => void;
  onWindowMode: (callback: (state: WindowMode) => void) => () => void;
  addDancer: () => Promise<WindowMode>; removeDancer: () => Promise<WindowMode>;
  duetSnapshot: () => Promise<DuetPacket | undefined>;
  staggerEffects: (enabled: boolean) => Promise<WindowMode>;
  publishDuet: (packet: DuetPacket) => void; toggleDuetPlay: () => void;
  onDuetState: (callback: (packet: DuetPacket) => void) => () => void; onDuetPlay: (callback: () => void) => () => void;
};
export type MusicLibraryState = { path: string; tracks: { id: string; name: string; bytes: number; modified: number }[]; error?: string };

export function setupOverlay(stage: Stage, options: { recording: () => boolean; togglePlay: () => void; toast: (text: string) => void; companion?: boolean; character?: (id: string) => Promise<void> }) {
  const desktop = window.desktop, entry = document.querySelector<HTMLButtonElement>('#overlay-open')!;
  if (!desktop?.setOverlay) { entry.hidden = true; const button = document.querySelector<HTMLElement>('#controls-open'); if (button) button.hidden = true; return; }
  document.documentElement.classList.add('desktop-app');
  document.body.insertAdjacentHTML('beforeend', `
    <div class="window-caption"><span>Afterglow Studio</span><div><button id="window-minimize" aria-label="Minimize">−</button><button id="window-maximize" aria-label="Maximize or restore">□</button><button id="window-close" aria-label="Close Afterglow">×</button></div></div>
    <div id="overlay-toolbar" class="overlay-toolbar">
      <div class="overlay-grip" data-edge="move">⠿ Dancer ${options.companion ? '2' : '1'} · drag to move <span>ALWAYS ON TOP</span></div>
      <button id="overlay-studio" title="Return to the studio (Escape)">Studio</button>
      <button id="overlay-play" title="Play or pause (Space)">Play / pause</button>
      <button id="overlay-controller">Floating controls</button>
      <select id="overlay-content" aria-label="Overlay content"><option value="scene">Dancer + all effects</option><option value="soft">Dancer + soft explosions</option><option value="performer">Dancer only</option></select>
      <label title="Show hand motion trails independently of the effects preset"><input type="checkbox" id="overlay-hand-trails" checked/> Hand trails</label>
      <button id="overlay-clean">Clean capture</button>
      <button id="overlay-add-dancer">Add second dancer</button>
      <button id="overlay-remove-dancer" hidden>Remove second dancer</button>
      <label id="overlay-stagger-label" hidden title="The second dancer's timed effects arrive two beats later"><input type="checkbox" id="overlay-stagger"/> Stagger explosions</label>
      ${options.companion ? `<select id="overlay-character" aria-label="Second character">${characters.map(c => `<option value="${c.id}">${c.name}</option>`).join('')}</select><span id="overlay-character-status" role="status">Loading second dancer…</span>` : ''}
      <small id="overlay-help">Drag an edge to size the dancer. Ctrl+Shift+O restores controls.</small>
    </div>
    <div id="window-resize-handles">${['n', 's', 'e', 'w', 'ne', 'nw', 'se', 'sw'].map(edge => `<div class="window-resize resize-${edge}" data-edge="${edge}"></div>`).join('')}</div>`);
  let enabled = false;
  function apply(state: WindowMode) {
    enabled = state.enabled;
    document.documentElement.classList.toggle('overlay-mode', state.enabled);
    document.documentElement.classList.toggle('overlay-clean', state.enabled && !state.controls);
    document.querySelector('#stage-shell')?.classList.toggle('immersive', !state.enabled && readPreference('immersive') === true);
    stage.overlayFrame = state.enabled ? state.frame : undefined;
    for (const [key, value] of Object.entries(state.frame ?? { x: 0, y: 0, width: innerWidth, height: innerHeight })) {
      document.documentElement.style.setProperty(`--dancer-${key}`, `${value}px`);
    }
    if (stage.overlayMode !== state.enabled) stage.setOverlay(state.enabled);
    stage.resize();
    document.querySelector('#overlay-help')!.textContent = state.shortcut ? 'Drag an edge to size the dancer. Ctrl+Shift+O restores controls.' : 'Drag an edge to size the dancer. The Afterglow tray icon restores controls.';
    document.querySelector<HTMLButtonElement>('#overlay-add-dancer')!.hidden = state.second || !!options.companion;
    document.querySelector<HTMLButtonElement>('#overlay-remove-dancer')!.hidden = !state.second;
    document.querySelector('#overlay-clean')!.textContent = state.second ? 'Clean capture · both' : 'Clean capture';
    document.querySelector<HTMLElement>('#overlay-stagger-label')!.hidden = !state.second;
    document.querySelector<HTMLInputElement>('#overlay-stagger')!.checked = state.staggerEffects;
    stage.overlayEffectDelayBeats = state.staggerEffects && options.companion ? 2 : 0;
  }
  desktop.onWindowMode(apply); void desktop.windowMode().then(apply);
  entry.onclick = async () => {
    if (options.recording()) { options.toast('Stop video export before changing the window mode.'); return; }
    apply(await desktop.setOverlay(true));
  };
  document.querySelector<HTMLButtonElement>('#overlay-studio')!.onclick = async () => apply(await desktop.setOverlay(false));
  document.querySelector<HTMLButtonElement>('#overlay-play')!.onclick = options.togglePlay;
  document.querySelector<HTMLButtonElement>('#overlay-controller')!.onclick = () => { void desktop.openController(); };
  const controllerEntry = document.querySelector<HTMLButtonElement>('#controls-open');
  if (controllerEntry) controllerEntry.onclick = () => { void desktop.openController(); };
  document.querySelector<HTMLButtonElement>('#overlay-clean')!.onclick = async () => apply(await desktop.hideOverlayControls());
  document.querySelector<HTMLButtonElement>('#overlay-add-dancer')!.onclick = async () => {
    try { apply(await desktop.addDancer()); } catch (error) { options.toast(`Could not add dancer: ${String(error)}`); }
  };
  document.querySelector<HTMLButtonElement>('#overlay-remove-dancer')!.onclick = async () => { await desktop.removeDancer(); };
  document.querySelector<HTMLInputElement>('#overlay-stagger')!.onchange = async event => apply(await desktop.staggerEffects((event.target as HTMLInputElement).checked));
  document.querySelector<HTMLInputElement>('#overlay-hand-trails')!.onchange = event => { stage.overlayHandTrails = (event.target as HTMLInputElement).checked; };
  const character = document.querySelector<HTMLSelectElement>('#overlay-character');
  if (character) character.onchange = () => { void options.character?.(character.value); };
  document.querySelector<HTMLSelectElement>('#overlay-content')!.onchange = event => { const mode = (event.target as HTMLSelectElement).value; stage.overlayPerformerOnly = mode === 'performer'; stage.overlaySoftExplosions = mode === 'soft'; };
  persistControls(['#overlay-content', '#overlay-hand-trails'], options.companion ? 'overlay.second' : 'overlay.primary');
  for (const action of ['minimize', 'maximize', 'close'] as const) document.querySelector<HTMLButtonElement>(`#window-${action}`)!.onclick = () => { void desktop.windowAction(action); };
  document.querySelectorAll<HTMLElement>('[data-edge]').forEach(handle => {
    let dragging = false;
    handle.onpointerdown = event => {
      if (event.button !== 0) return;
      event.preventDefault(); dragging = true; handle.setPointerCapture(event.pointerId);
      desktop.resizeStart(handle.dataset.edge!, { x: event.screenX, y: event.screenY });
    };
    handle.onpointermove = event => { if (dragging) desktop.resizeMove({ x: event.screenX, y: event.screenY }); };
    const end = () => { dragging = false; desktop.resizeEnd(); };
    handle.onpointerup = end; handle.onpointercancel = end; handle.onlostpointercapture = end;
  });
  document.addEventListener('keydown', event => {
    if (enabled && event.key === 'Escape') { event.preventDefault(); void desktop.setOverlay(false).then(apply); }
  });
}
