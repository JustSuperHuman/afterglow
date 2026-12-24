import './ui.css';
import './controls.css';
import { icon } from './icons';
import { card as size, dockFor, Glide, grabAfter, layout, outline, placeAt, readPlace, type Placement, type Rect, type Side } from './dock.mjs';
import { readPreference, savePreference } from './preferences';
import type { ControllerCommand, ControllerState } from './overlay';

/** What the floating controls need from whoever hosts them: the desktop app's own window, or the page itself. */
export type ControlsHost = {
  command: (action: ControllerCommand['action'], value?: number | string) => void;
  /** The part of the window that takes clicks; everything else falls through to the desktop. */
  hit?: (rect: Rect, dragging: boolean) => void;
  menu?: (dock: Side | null) => void;
  drop?: (file: File) => void;
};
const timeLabel = (seconds: number) => { seconds = Math.max(0, Math.floor(seconds || 0)); return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`; };

/** The controls that are always there: a small card that opens under the pointer and melts into any screen edge. */
export function mountControls(root: HTMLElement, host: ControlsHost) {
  const ring = '<svg class="ring" viewBox="0 0 44 44" aria-hidden="true"><circle cx="22" cy="22" r="20.500"/><circle class="ring-now" cx="22" cy="22" r="20.500" pathLength="100"/></svg>';
  const tile = (id: string, name: Parameters<typeof icon>[0], label: string, title: string) => `<button id="hud-${id}" class="hud-tile" title="${title}">${icon(name, 19)}<span>${label}</span></button>`;
  root.classList.add('hud');
  root.innerHTML = `<svg class="hud-shape" aria-hidden="true"><path/></svg>
<section class="hud-card" aria-label="Floating controls" tabindex="-1">
  <div class="hud-main">
    <header class="hud-head"><button id="hud-dancer" class="hud-dancer" title="Choose a dancer" aria-label="Choose a dancer"><img alt="" draggable="false"/></button>
      <div class="hud-copy"><strong id="hud-title">Afterglow</strong><span id="hud-note">Getting ready</span></div>
      <button id="hud-play" class="hud-play" aria-label="Play">${ring}<span class="hud-play-icon">${icon('play', 20)}</span></button></header>
    <div class="hud-body">
      <div class="hud-scrub"><output id="hud-time">0:00</output><input id="hud-seek" class="bar" type="range" min="0" max="1" step="0.01" value="0" aria-label="Song position"/><span id="hud-left">0:00</span></div>
      <div class="hud-live" hidden><span class="levels" aria-hidden="true"><i></i><i></i><i></i><i></i></span><span id="hud-tempo">Finding the beat</span></div>
      <div class="hud-transport"><button id="hud-previous" class="round" aria-label="Previous song" title="Previous song">${icon('previous', 18)}</button><button id="hud-next" class="round" aria-label="Next song" title="Next song">${icon('next', 18)}</button><button id="hud-listen" class="round" aria-pressed="false" aria-label="Dance to this computer" title="Dance to whatever this computer is playing">${icon('listen', 18)}</button>
        <label class="hud-volume" title="Volume">${icon('volume', 17)}<input id="hud-volume" class="bar" type="range" min="0" max="100" value="70" aria-label="Volume"/></label></div>
      <div class="hud-tiles">${tile('take', 'take', 'New take', 'Dance this song again with different moves')}${tile('lock', 'unlock', 'Lock', 'Hold the dancer in place and let clicks pass through')}${tile('view', 'stage', 'Stage', 'Give the dancer a stage with the full scene')}${tile('settings', 'settings', 'Settings', 'Open settings')}</div>
    </div>
  </div>
  <div class="hud-tab"><button id="hud-tab-open" class="hud-dancer" aria-label="Open the controls" title="Open the controls"><img alt="" draggable="false"/></button><button id="hud-tab-play" class="hud-play" aria-label="Play">${ring}<span class="hud-play-icon">${icon('play', 18)}</span></button><button id="hud-tab-settings" class="round" aria-label="Settings" title="Settings">${icon('settings', 18)}</button></div>
</section>`;
  const $ = <T extends Element = HTMLElement>(selector: string) => root.querySelector<T>(selector)!;
  const card = $('.hud-card'), main = $('.hud-main'), path = $<SVGPathElement>('.hud-shape path');
  const seek = $<HTMLInputElement>('#hud-seek'), volume = $<HTMLInputElement>('#hud-volume');

  // Shape and place
  const still = matchMedia('(prefers-reduced-motion:reduce)');
  let place: Placement = readPlace(readPreference('controls.place')), open = false, area = { width: innerWidth, height: innerHeight }, dragging = false;
  let flareSide: Side | null = place.dock, openHeight = 232;
  const holds = () => place.dock ? 1 : 0, sideways = () => place.dock === 'left' || place.dock === 'right';
  const glide = new Glide({ ...pick(layout(place, open, area, openHeight)), held: holds() });
  function pick({ x, y, width, height }: Rect) { return { x, y, width, height }; }
  let running = false, last = 0;
  function draw() {
    const now = glide.now, held = Math.max(0, Math.min(1, now.held));
    // The held side runs a little past the screen, so no hairline shows along the edge itself.
    const past = 2 * held, across = flareSide === 'left' || flareSide === 'right';
    path.setAttribute('d', outline({ x: now.x - (flareSide === 'left' ? past : 0), y: now.y - (flareSide === 'top' ? past : 0), width: now.width + (across ? past : 0), height: now.height + (flareSide && !across ? past : 0), held }, flareSide));
    card.style.transform = `translate(${now.x.toFixed(2)}px,${now.y.toFixed(2)}px)`; card.style.width = `${now.width.toFixed(2)}px`; card.style.height = `${now.height.toFixed(2)}px`;
  }
  function run(now = performance.now()) {
    const moving = glide.step(last ? (now - last) / 1000 : 1 / 60); last = now; draw();
    if (moving) requestAnimationFrame(run); else { running = false; last = 0; if (!place.dock) flareSide = null; }
  }
  /** Settle into the current placement. While a loose card is dragged it stays exactly under the pointer. */
  function settle(target: Rect & { up?: boolean } = layout(place, open, area, openHeight), follow = false) {
    if (place.dock) flareSide = place.dock;
    glide.to({ ...pick(target), held: holds() }, follow ? ['x', 'y'] : []);
    if (still.matches) glide.settle();
    root.dataset.dock = place.dock ?? ''; root.dataset.open = String(open); root.dataset.tab = String(sideways() && !open); root.dataset.up = String(!!target.up);
    main.inert = sideways() && !open; $('.hud-tab').inert = !(sideways() && !open); $('.hud-body').inert = !open;
    if (!running) { running = true; requestAnimationFrame(run); }
    const margin = place.dock ? 6 : 0; host.hit?.({ x: target.x - margin, y: target.y - margin, width: target.width + margin * 2, height: target.height + margin * 2 }, dragging);
  }
  function measure() { const body = $('.hud-body'); openHeight = size.rest + body.scrollHeight; }
  let timer: ReturnType<typeof setTimeout> | undefined;
  function setOpen(value: boolean, wait = 0) {
    clearTimeout(timer);
    if (value === open) return;
    timer = setTimeout(() => { if (dragging) return; open = value; measure(); settle(); }, wait);
  }
  let inside = false;
  /** Resting under the pointer opens the card. On the left and right edges the small tab waits for a click. */
  function hover(value: boolean) {
    if (value === inside) return; inside = value; root.toggleAttribute('data-hover', value);
    if (dragging) return;
    if (value) { if (!sideways() || open) setOpen(true, 130); }
    else setOpen(false, card.contains(document.activeElement) && document.activeElement!.matches(':focus-visible') ? 4000 : 650);
  }
  card.addEventListener('pointerenter', () => hover(true)); card.addEventListener('pointerleave', () => { if (!dragging) hover(false); });
  card.addEventListener('focusin', event => { if ((event.target as HTMLElement).matches(':focus-visible')) setOpen(true); });
  card.addEventListener('focusout', event => { if (!inside && !card.contains(event.relatedTarget as Node)) setOpen(false, 200); });
  const resize = () => { area = { width: innerWidth, height: innerHeight }; settle(); glide.settle(); draw(); };
  window.addEventListener('resize', resize);

  // Dragging: anywhere on the card except its sliders. A short press still reaches the button beneath.
  let press: { x: number; y: number; grab: { x: number; y: number }; id: number } | undefined, moved = false;
  card.addEventListener('pointerdown', event => {
    if (event.button !== 0 || (event.target as HTMLElement).closest('input,label')) return;
    const now = glide.now; moved = false;
    press = { x: event.clientX, y: event.clientY, id: event.pointerId, grab: { x: event.clientX - now.x, y: event.clientY - now.y } };
  });
  window.addEventListener('pointermove', event => {
    if (!press || event.pointerId !== press.id) return;
    if (!dragging) {
      if (Math.hypot(event.clientX - press.x, event.clientY - press.y) < 5) return;
      dragging = moved = true; clearTimeout(timer); card.setPointerCapture(press.id); root.toggleAttribute('data-dragging', true);
      if (place.dock) press.grab = grabAfter(place.dock);
      else if (open) { const now = layout(place, true, area, openHeight); press.grab.y = now.up ? size.rest - (now.y + now.height - event.clientY) : Math.min(press.grab.y, size.rest - 6); }
      open = false;
    }
    const pointer = { x: event.clientX, y: event.clientY }, held = place.dock;
    const loose = { x: pointer.x - press.grab.x, y: pointer.y - press.grab.y, width: size.width, height: size.rest };
    const dock = dockFor(pointer, loose, area, held);
    if (held && !dock) { press.grab = grabAfter(held); loose.x = pointer.x - press.grab.x; loose.y = pointer.y - press.grab.y; }
    place = dock ? { dock, u: pointer.x / area.width, v: pointer.y / area.height } : { ...placeAt(loose, area) };
    // Only the frame that changes hands springs; every other one follows the pointer.
    settle(dock ? undefined : loose, dock === held);
  });
  function drop(event: PointerEvent) {
    if (!press || event.pointerId !== press.id) return;
    press = undefined; if (!dragging) return;
    dragging = false; root.removeAttribute('data-dragging'); if (card.hasPointerCapture(event.pointerId)) card.releasePointerCapture(event.pointerId);
    const rest = layout(place, false, area, openHeight); if (!place.dock) place = placeAt(rest, area);
    savePreference('controls.place', place); settle(rest);
    inside = false; if (card.matches(':hover')) hover(true);
  }
  window.addEventListener('pointerup', drop); window.addEventListener('pointercancel', drop);
  card.addEventListener('click', event => {
    if (moved) { event.preventDefault(); event.stopImmediatePropagation(); moved = false; return; }
    if (sideways() && !open && !(event.target as HTMLElement).closest('.hud-play,.round')) setOpen(true);
  }, true);
  function dockTo(dock: Side | null) {
    const now = layout(place, false, area, openHeight), rect = dock || !place.dock ? now : { ...now, x: Math.max(72, Math.min(area.width - size.width - 72, now.x)), y: Math.max(72, Math.min(area.height - size.rest - 72, now.y)), width: size.width, height: size.rest };
    place = placeAt(rect, area, dock); open = false; savePreference('controls.place', place); settle();
  }
  card.addEventListener('contextmenu', event => { event.preventDefault(); host.menu?.(place.dock); });

  // What is playing
  let state: ControllerState | undefined, scrubbing = false, drawn = '', noticed = 0, notice = '', noticeUntil = 0;
  const duration = () => state?.loaded && Number.isFinite(state.duration) ? state.duration : 0;
  const time = () => Math.min(duration(), (state?.time ?? 0) + (state?.playing && state.loaded ? Math.max(0, (performance.timeOrigin + performance.now() - state.sentAt) / 1000) : 0));
  const text = (selector: string, value: string) => { const el = $(selector); if (el.textContent !== value) el.textContent = value; };
  function receive(next: ControllerState) {
    if (state && next.sentAt < state.sentAt) return;
    state = next;
    if (next.notice && next.notice.id !== noticed) { noticed = next.notice.id; notice = next.notice.text; noticeUntil = performance.now() + 4500; }
    const said = performance.now() < noticeUntil ? notice : '';
    const busy = next.loading, live = !!next.live;
    text('#hud-title', busy ? busy.title : next.title);
    text('#hud-note', busy ? busy.message : said || next.note || '');
    if (live) text('#hud-tempo', next.tempo || 'Finding the beat');
    const signature = JSON.stringify([next.volume, next.locked, next.loaded, next.duration, next.playing, live, !!busy, next.view, next.fixed, next.thumb, next.crop, next.recording, next.songs, next.dancer]);
    if (signature === drawn) return; drawn = signature;
    root.toggleAttribute('data-live', live); root.toggleAttribute('data-busy', !!busy); root.toggleAttribute('data-playing', !!next.playing);
    const name = busy || next.recording ? 'stop' : live ? 'stop' : next.playing && next.loaded ? 'pause' : 'play';
    const label = busy ? 'Cancel' : next.recording ? 'Stop recording' : live ? 'Stop listening' : name === 'pause' ? 'Pause' : 'Play';
    root.querySelectorAll<HTMLElement>('.hud-play').forEach(play => { play.setAttribute('aria-label', label); play.title = label; play.querySelector('.hud-play-icon')!.innerHTML = icon(name, 20); });
    root.querySelectorAll<HTMLElement>('.hud-dancer').forEach(dancer => { const image = dancer.querySelector('img')!; image.hidden = !next.thumb; if (next.thumb && image.getAttribute('src') !== next.thumb) image.src = next.thumb; image.style.setProperty('object-view-box', next.crop ?? 'none'); });
    $('#hud-dancer').title = next.dancer ? `${next.dancer} · choose a dancer` : 'Choose a dancer';
    const scrub = $('.hud-scrub'), listening = $('.hud-live'); const was = scrub.hidden; scrub.hidden = live; listening.hidden = !live;
    seek.max = String(duration() || 1); seek.disabled = !next.loaded || next.locked;
    for (const id of ['previous', 'next']) $<HTMLButtonElement>(`#hud-${id}`).disabled = !next.songs || !!busy || !!next.recording;
    $<HTMLButtonElement>('#hud-take').disabled = !next.loaded || !!next.recording; $('#hud-listen').setAttribute('aria-pressed', String(live)); $<HTMLButtonElement>('#hud-listen').disabled = !!next.recording;
    volume.disabled = live; $('.hud-volume').title = live ? 'Change the volume in your music player' : 'Volume'; if (document.activeElement !== volume) paint(volume, next.volume);
    const lock = $('#hud-lock'), view = $('#hud-view'), desktop = next.view === 'desktop'; lock.hidden = view.hidden = !next.view; $<HTMLButtonElement>('#hud-lock').disabled = !desktop; $<HTMLButtonElement>('#hud-view').disabled = !!next.recording;
    lock.setAttribute('aria-pressed', String(desktop && !!next.fixed)); lock.innerHTML = `${icon(desktop && next.fixed ? 'lock' : 'unlock', 19)}<span>${desktop && next.fixed ? 'Locked' : 'Lock'}</span>`;
    view.innerHTML = `${icon(desktop ? 'stage' : 'desktop', 19)}<span>${desktop ? 'Stage' : 'Desktop'}</span>`; view.title = desktop ? 'Give the dancer a stage with the full scene' : 'Put the dancer back on your desktop';
    if (was !== live && open) { measure(); settle(); }
  }
  function paint(input: HTMLInputElement, value: number) { input.value = String(value); input.style.setProperty('--fill', `${(Number(input.value) - Number(input.min)) / (Number(input.max) - Number(input.min) || 1) * 100}%`); }
  /** Song position and the ring round the play button, a few times a second. */
  function tick() {
    if (!state) return;
    const total = duration(), now = time(), busy = state.loading, share = busy ? busy.value : state.live ? 0 : total ? now / total : 0;
    root.style.setProperty('--now', String(Math.round(share * 1000) / 10));
    if (!scrubbing && !state.live) { paint(seek, now); text('#hud-time', timeLabel(now)); text('#hud-left', `−${timeLabel(total - now)}`); }
    const beat = state.beat; root.style.setProperty('--level', String(state.live ? beat ?? 0 : 0));
  }
  setInterval(tick, 100);
  const press2 = (selector: string, run: () => void) => { $(selector).addEventListener('click', run); };
  const playOrStop = () => host.command(state?.loading ? 'cancel' : state?.recording ? 'record' : state?.live ? 'live' : state?.loaded ? 'toggle' : 'live');
  press2('#hud-play', playOrStop); press2('#hud-tab-play', playOrStop);
  press2('#hud-previous', () => host.command('previous')); press2('#hud-next', () => host.command('next')); press2('#hud-listen', () => host.command('live')); press2('#hud-take', () => host.command('take'));
  press2('#hud-lock', () => host.command('lock')); press2('#hud-view', () => host.command('view')); press2('#hud-settings', () => host.command('settings')); press2('#hud-tab-settings', () => host.command('settings'));
  press2('#hud-dancer', () => host.command('settings', 'dancer'));
  seek.addEventListener('pointerdown', () => { scrubbing = true; });
  seek.addEventListener('input', () => { paint(seek, Number(seek.value)); text('#hud-time', timeLabel(Number(seek.value))); });
  seek.addEventListener('change', () => { const value = Number(seek.value); host.command('seek', value); if (state) state = { ...state, time: value, sentAt: performance.timeOrigin + performance.now() }; scrubbing = false; });
  for (const event of ['pointercancel', 'blur']) seek.addEventListener(event, () => { scrubbing = false; });
  volume.addEventListener('input', () => { paint(volume, Number(volume.value)); host.command('volume', Number(volume.value)); });
  root.addEventListener('keydown', event => {
    if (event.key === 'Escape') { (document.activeElement as HTMLElement | null)?.blur(); setOpen(false); }
    if (event.code === 'Space' && !(event.target as HTMLElement).closest('button,input') && state?.loaded && !state.locked) { event.preventDefault(); host.command('toggle'); }
  });
  if (host.drop) {
    root.addEventListener('dragover', event => { event.preventDefault(); root.toggleAttribute('data-drop', true); });
    root.addEventListener('dragleave', () => root.removeAttribute('data-drop'));
    root.addEventListener('drop', event => { event.preventDefault(); root.removeAttribute('data-drop'); const file = event.dataTransfer?.files[0]; if (file) host.drop!(file); });
  }
  measure(); settle(); glide.settle(); draw(); requestAnimationFrame(() => root.toggleAttribute('data-ready', true));
  void document.fonts?.ready.then(() => { measure(); settle(); });
  return { receive, dockTo, hover, getPlace: () => place, isOpen: () => open, rect: () => glide.now };
}
