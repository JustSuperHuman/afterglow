import { icon } from './icons';
import type { Stage } from './stage';
import type { Rect, Side } from './dock.mjs';

export type WindowMode = { enabled: boolean; controls: boolean; full: boolean; clickThrough: boolean; shortcut: boolean; second: boolean; staggerEffects: boolean; frame?: { x: number; y: number; width: number; height: number } };
/** Everything the floating controls show, sent along with the clock. */
export type TransportInfo = { title: string; note?: string; volume: number; loop: boolean; locked: boolean; loaded: boolean; live?: boolean; tempo?: string; beat?: number; songs?: number; dancer?: string; thumb?: string; crop?: string; recording?: boolean; loading?: { title: string; message: string; value: number }; notice?: { id: number; text: string } };
export type ControllerState = TransportInfo & { time: number; sentAt: number; playing: boolean; duration: number; view?: 'desktop' | 'stage'; fixed?: boolean };
export type ControllerCommand = { action: 'toggle' | 'seek' | 'volume' | 'live' | 'take' | 'previous' | 'next' | 'cancel' | 'record' | 'settings' | 'view' | 'lock'; value?: number | string };
/** The second dancer follows the lead's settings, plus what only they wear. */
export type SecondDancer = { character: string; content: string; handTrails: boolean };
export type DuetPacket = { time: number; sentAt: number; playing: boolean; duration: number; analysis?: any; settings?: Stage['settings']; transport?: TransportInfo; second?: SecondDancer };
export type DesktopBridge = {
  onRenderVisible: (callback: (visible: boolean) => void) => () => void;
  musicLibrary: () => Promise<MusicLibraryState>; readMusic: (id: string) => Promise<{ name: string; bytes: Uint8Array }>;
  openMusicFolder: () => Promise<void>; onMusicLibrary: (callback: (state: MusicLibraryState) => void) => () => void;
  gpu: () => Promise<unknown>; saveVideo: (bytes: Uint8Array) => Promise<boolean>; openSource: (url: string) => Promise<void>;
  windowMode: () => Promise<WindowMode>; setOverlay: (enabled: boolean) => Promise<WindowMode>; lockDancer: (locked: boolean) => Promise<WindowMode>;
  windowAction: (action: 'close' | 'minimize' | 'fullscreen') => Promise<void>; openController: () => Promise<void>;
  showSettings: () => Promise<boolean>; hideSettings: () => Promise<void>; onSettingsVisible: (callback: (visible: boolean) => void) => () => void;
  controlsHit: (rect: Rect, dragging: boolean) => void; controlsMenu: (dock: Side | null) => void; importFile: (file: { name: string; bytes: Uint8Array }) => void;
  onControlsDock: (callback: (side: Side | null) => void) => () => void; onControlsPointer: (callback: (inside: boolean) => void) => () => void; onImportFile: (callback: (file: { name: string; bytes: Uint8Array }) => void) => () => void;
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

/** What a dancer shows on the desktop: everything, softer bursts, or nobody but them. */
export function showContent(stage: Stage, content: string) { stage.overlayPerformerOnly = content === 'performer'; stage.overlaySoftExplosions = content === 'soft'; stage.overlayPortal = content === 'portal'; }

/**
 * The dancer's own window. On the desktop it is clear glass: drag the dancer to move them, drag the frame that
 * appears around them to resize. On stage it is a plain window whose caption shows when the pointer visits.
 */
export function setupDancerWindow(stage: Stage, options: { companion?: boolean; onMode?: (mode: WindowMode) => void } = {}) {
  const desktop = window.desktop; if (!desktop?.setOverlay) return;
  document.documentElement.classList.add('desktop-app');
  document.body.insertAdjacentHTML('beforeend', `<div class="stage-caption"><span>Afterglow</span><div><button data-window="minimize" aria-label="Minimize" title="Minimize">${icon('minimize', 16)}</button><button data-window="fullscreen" aria-label="Full screen" title="Full screen (F)">${icon('expand', 15)}</button><button data-window="close" aria-label="Close Afterglow" title="Close">${icon('close', 16)}</button></div></div>
<div id="dancer-frame">${['n', 's', 'e', 'w', 'ne', 'nw', 'se', 'sw'].map(edge => `<div class="edge edge-${edge}" data-edge="${edge}"></div>`).join('')}</div>`);
  const root = document.documentElement, canvas = stage.renderer.domElement;
  let mode: WindowMode | undefined, moving = false, hoverAt = 0;
  const free = () => !!mode?.enabled && mode.controls;
  const endMove = (event?: Event) => {
    if (moving) {
      // Pointer moves may be coalesced while the native window is updating.
      // Commit the release position before ending the native drag.
      if (event?.type === 'pointerup') { const pointer = event as PointerEvent; desktop.resizeMove({ x: pointer.screenX, y: pointer.screenY }); }
      desktop.resizeEnd();
    }
    moving = false; canvas.style.cursor = ''; root.removeAttribute('data-moving');
  };
  canvas.addEventListener('pointerdown', event => {
    if (!free() || event.button !== 0 || !stage.hitPerformer(event.clientX, event.clientY)) return;
    event.preventDefault(); moving = true; root.toggleAttribute('data-moving', true);
    canvas.setPointerCapture(event.pointerId); canvas.style.cursor = 'grabbing';
    desktop.resizeStart('move', { x: event.screenX, y: event.screenY });
  });
  canvas.addEventListener('pointermove', event => {
    if (moving) { desktop.resizeMove({ x: event.screenX, y: event.screenY }); return; }
    if (performance.now() - hoverAt < 80) return;
    hoverAt = performance.now();
    canvas.style.cursor = free() && stage.hitPerformer(event.clientX, event.clientY) ? 'grab' : '';
  });
  for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) canvas.addEventListener(name, endMove);
  window.addEventListener('blur', endMove);
  // The frame shows itself while the pointer is inside it, and bows out when the pointer rests or leaves.
  let quiet: ReturnType<typeof setTimeout> | undefined;
  window.addEventListener('pointermove', event => {
    const f = mode?.frame, inside = free() && !!f && event.clientX >= f.x && event.clientY >= f.y && event.clientX <= f.x + f.width && event.clientY <= f.y + f.height;
    root.toggleAttribute('data-near', mode?.enabled ? inside : event.clientY < 90);
    clearTimeout(quiet); quiet = setTimeout(() => root.removeAttribute('data-near'), 1600);
  });
  document.addEventListener('pointerleave', () => root.removeAttribute('data-near'));
  function apply(next: WindowMode) {
    mode = next; if (!free()) endMove();
    root.classList.toggle('overlay-mode', next.enabled); root.classList.toggle('dancer-locked', next.enabled && !next.controls); root.classList.toggle('stage-full', next.full);
    stage.overlayFrame = next.enabled ? next.frame : undefined;
    for (const [key, value] of Object.entries(next.frame ?? { x: 0, y: 0, width: innerWidth, height: innerHeight })) root.style.setProperty(`--dancer-${key}`, `${value}px`);
    if (stage.overlayMode !== next.enabled) stage.setOverlay(next.enabled);
    stage.resize(); stage.overlayEffectDelayBeats = next.staggerEffects && options.companion ? 2 : 0;
    options.onMode?.(next);
  }
  desktop.onWindowMode(apply); void desktop.windowMode().then(apply);
  document.querySelectorAll<HTMLButtonElement>('[data-window]').forEach(button => { button.onclick = () => { void desktop.windowAction(button.dataset.window as 'close' | 'minimize' | 'fullscreen'); }; });
  document.querySelectorAll<HTMLElement>('[data-edge]').forEach(handle => {
    let dragging = false;
    handle.onpointerdown = event => {
      if (event.button !== 0) return;
      event.preventDefault(); dragging = true; handle.setPointerCapture(event.pointerId);
      desktop.resizeStart(handle.dataset.edge!, { x: event.screenX, y: event.screenY });
    };
    handle.onpointermove = event => { if (dragging) desktop.resizeMove({ x: event.screenX, y: event.screenY }); };
    const end = () => { if (dragging) desktop.resizeEnd(); dragging = false; };
    handle.onpointerup = end; handle.onpointercancel = end; handle.onlostpointercapture = end;
  });
}
