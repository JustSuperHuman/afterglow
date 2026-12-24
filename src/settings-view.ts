import { icon, type Icon } from './icons';
import { palettes } from './stage';
import { coupleDances } from './ensemble';
import { characters } from './characters';
import { worlds, journeys } from './show.mjs';
import { danceStyles, styleShelves, type DanceStyle } from './styles.mjs';
import { momentCatalog, momentParts } from './moments.mjs';
import { readPreference, savePreference } from './preferences';

export type Pane = 'music' | 'dancer' | 'dance' | 'look' | 'effects' | 'display' | 'record' | 'help';
export const cap = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
export const sectionColors: Record<string, string> = { intro: '#64667f', groove: '#6b8da8', build: '#c3a5ef', drop: '#94ddc5', break: '#777da4', outro: '#686776', ambient: '#696f78' };
// Effects wear the color of the part of the song they belong to.
export const partColors: Record<string, string> = { intro: '#8f93b8', groove: sectionColors.groove, vocal: '#f0a869', build: sectionColors.build, drop: sectionColors.drop, break: '#8d95cf', finale: '#f3cf7a' };

const options = (entries: [string, string][], selected = '') => entries.map(([value, label]) => `<option value="${value}"${value === selected ? ' selected' : ''}>${label}</option>`).join('');
const label = (id: string, text: string, hint = '') => `<label class="row-label" for="${id}">${text}${hint ? `<small>${hint}</small>` : ''}</label>`;
const row = (body: string, extra = '') => `<div class="row${extra ? ` ${extra}` : ''}">${body}</div>`;
const select = (id: string, text: string, items: string, hint = '', extra = '') => row(`${label(id, text, hint)}<span class="select"><select id="${id}">${items}</select></span>`, extra);
const slider = (id: string, text: string, value: number, hint = '', range = 'min="0" max="100"', unit = '%') => row(`${label(id, text, hint)}<span class="slide"><input id="${id}" type="range" ${range} value="${value}"/><output id="${id}-value" for="${id}">${value}${unit === '%' ? '' : ' '}${unit}</output></span>`);
const toggle = (id: string, text: string, checked = false, hint = '', extra = '') => row(`${label(id, text, hint)}<input type="checkbox" class="switch" id="${id}"${checked ? ' checked' : ''}/>`, extra);
const group = (body: string, title = '', aside = '') => `<section class="group-block">${title ? `<header><h3>${title}</h3>${aside}</header>` : ''}<div class="group">${body}</div></section>`;
const more = (id: string, body: string, title = 'Advanced') => `<details class="more" id="more-${id}"><summary>${title}</summary><div class="group">${body}</div></details>`;

/** A style introduces itself: its own dancer, moving at its own tempo. Showcase lines up a few of the styles it draws on. */
const pose = (id: string) => `<span class="style-pose"><i style="background-image:url(./dances/${id}.webp);animation-duration:${(480 / (danceStyles[id].tempo ?? 120)).toFixed(2)}s"></i></span>`;
const styleCard = (id: string, style: DanceStyle) => `<button class="style-card${style.moves ? '' : ' showcase'}" data-style="${id}" aria-pressed="${!style.moves}" title="${style.note}"><span><strong>${style.label}</strong>${style.moves ? '' : `<small>${style.note}</small>`}</span>${style.moves ? pose(id) : `<span class="style-lineup" aria-hidden="true">${['vogue', 'krump', 'disco', 'jumpstyle', 'waacking', 'house'].map(pose).join('')}</span>`}</button>`;

const music = `
${group(`<div class="now"><div class="now-copy"><strong id="track-name">Nothing playing yet</strong><span id="track-subtitle">Choose a song below, or start one in any player.</span></div>
<div id="loading" class="now-loading hidden" role="status"><span id="loading-message">Reading the song</span><div class="meter"><i id="progress"></i></div><button id="cancel-load" class="button">Cancel</button></div>
<div class="now-transport"><button id="restart" class="round" aria-label="Back to the start" title="Back to the start" disabled>${icon('previous', 17)}</button><button id="play" class="round big" aria-label="Play" disabled>${icon('play', 20)}</button><button id="loop" class="round" aria-pressed="false" aria-label="Repeat" title="Play the song again when it ends">${icon('repeat', 16)}</button><label class="now-volume" title="Volume">${icon('volume', 17)}<input id="volume" class="bar" type="range" min="0" max="100" value="70" aria-label="Volume"/></label></div></div>
<div class="map"><div class="lanes"><span class="lane-name">Song</span><div id="section-strip" class="section-strip"></div><span class="lane-name">Moves</span><div id="routine-strip" class="routine-strip" aria-hidden="true"></div><span class="lane-name">Effects</span><div id="moment-strip" class="moment-strip" aria-hidden="true"></div><span class="lane-name">Sound</span><div class="waveform-wrap"><canvas id="waveform" aria-hidden="true"></canvas><div id="drop-markers" aria-hidden="true"></div><input id="seek" type="range" min="0" max="100" step="0.01" value="0" aria-label="Song position" disabled/><div id="playhead"></div><div id="timeline-empty">The song’s parts, moves and effects appear here.</div></div><span class="lane-name"></span><div class="time-ruler"><span id="current-time">0:00</span><span id="total-time">0:00</span></div></div>
<div class="map-foot"><span id="plan-status">No song yet</span><span class="drop-hint"><kbd>Shift</kbd> click the sound to add or remove a drop</span><span id="live-tools" class="live-tools" hidden><button id="live-mark" class="button" title="The drop is now (D)">Drop now</button><button id="live-unmark" class="button" title="The last drop was not one (Shift+D)">Not a drop</button><button id="live-song" class="button" title="A new song starts now (N)">New song</button></span></div></div>`)}
${group(`${toggle('live-toggle', 'Dance to whatever is playing', false, 'Follows any player, browser or game, live.')}${select('live-source', 'Listen to', '<option value="">This computer</option>')}`, 'Live')}
${group(`<div id="song-list" class="song-list" role="group" aria-label="Songs"></div><div class="row actions"><button id="import" class="button">${icon('add', 15)} Add a song</button><button id="music-folder" class="button">${icon('folder', 15)} Open music folder</button><span id="music-library-status" class="row-note"></span></div>`, 'Songs')}
${more('timing', `${row(`${label('bpm', 'Tempo', '<span id="bpm-confidence">Measured when a song loads.</span>')}<span class="numbers"><input id="bpm" type="number" min="40" max="240" step="0.5" value="120" aria-label="Beats per minute" disabled/> BPM</span>`)}${row(`${label('offset', 'First beat')}<span class="numbers"><input id="offset" type="number" min="0" max="1.5" step="0.01" value="0" disabled/> s <button id="apply-timing" class="button" disabled>Apply</button></span>`)}${slider('visual-sync', 'Picture timing', 0, 'Nudge it if the beats look early or late.', 'min="-150" max="150" step="5"', 'ms')}${toggle('latency-compensation', 'Match my speakers', true, '<span id="latency-note">Waits for the delay your speakers or headphones report.</span>')}`, 'Fix the timing')}`;

const dancer = `<div class="cast-now"><span class="cast-portrait"><img id="character-thumb" alt=""/></span><div><strong id="performer-name"></strong><span id="character-status"></span></div><button id="model-import" class="button" title="A GLB or FBX with a standard humanoid skeleton">${icon('add', 15)} Bring your own</button></div><div id="cast"></div>
${group(`${toggle('second-dancer', 'Second dancer', false, 'A duet partner, wherever you put them on the desktop.', 'desktop-only')}<div id="second-options" class="desktop-only" hidden>${select('second-character', 'Partner', characters.map(c => `<option value="${c.id}">${c.name}</option>`).join(''))}${toggle('second-stagger', 'Partner’s effects follow', false, 'Their lights land two beats after the lead’s.')}</div>
${select('backup-dancers', 'Backup dancers', `<option value="off">Off</option><option value="lead">Same as lead</option>${characters.map(c => `<option value="${c.id}">${c.name}</option>`).join('')}`, '<span id="backup-status">Two backups join at the third drop.</span>')}
<div id="backup-options" hidden>${select('backup-couples', 'Partner dances', `<option value="auto">Take turns</option><option value="off">Off</option>${coupleDances.map(d => `<option value="${d.id}">${d.label}</option>`).join('')}`)}${toggle('backup-stagger', 'Enter one after the other', true)}</div>
${toggle('marshmallow-mode', 'Marshmallow crew', false, '<span id="marshmallow-status">They drift in from the first drop, and misbehave after that.</span>')}`, 'Company')}`;

const dance = `<select id="dance-style" class="sr-only" tabindex="-1" aria-hidden="true">${options(Object.entries(danceStyles).map(([id, style]): [string, string] => [id, style.label]))}</select>
<div class="style-shelves" role="group" aria-label="Dance style">${styleCard('cinematic', danceStyles.cinematic)}${styleShelves.map(({ label, styles }) => `<div class="style-shelf" role="group" aria-label="${label}"><h3>${label}</h3><div class="style-grid">${styles.map(id => styleCard(id, danceStyles[id])).join('')}</div></div>`).join('')}</div>
${group(`<div id="choreo-live" class="routine"><div class="routine-copy"><strong id="combo-name">Every song gets its own routine</strong><span id="combo-next">Play one to see it here, move by move.</span></div><span id="combo-phase" class="chip">Ready</span><span id="dance-live" hidden></span><div class="meter tension"><i id="tension-fill"></i></div></div>
<div class="row"><span class="row-label"><span id="take-label" role="status">Take 1</span><small>Each song remembers the take you leave it on.</small></span><button id="take-back" class="button" aria-label="Previous take" disabled>${icon('back', 15)} Back</button><button id="take-next" class="button" disabled>${icon('take', 15)} New take</button></div>
<details id="style-moves" class="style-moves"><summary><span id="style-moves-title"></span><span id="style-moves-count"></span></summary><div id="style-moves-list"></div></details>`, 'Routine')}
${group(`${slider('complexity', 'Variety', 80, 'How often one move gives way to the next.')}${slider('fluidity', 'Flow', 85, 'How softly moves melt together.')}${slider('joint-sync', 'Beat accents', 70, 'How sharply the body hits each beat.')}`, 'Feel')}
${more('dance', `${select('dance-pace', 'Pace', options([['auto', 'Follow the music'], ['half', 'Half-time'], ['full', 'Full groove']]))}${row(`<span class="row-label">Your own dance<small>A Mixamo FBX or GLB, danced in place of the library.</small></span><button id="dance-import" class="button">Choose a file</button>`)}`)}`;

const look = `
${group(`<div class="palettes">${Object.entries(palettes).map(([name, colors]) => `<button class="palette" data-palette="${name}" aria-pressed="${name === 'ultraviolet'}"><i style="background:linear-gradient(120deg,${colors[0]},${colors[1]} 60%,${colors[2]})"></i><span>${cap(name)}</span></button>`).join('')}</div>${select('color-mode', 'Colors', options([['phrase', 'Drift from palette to palette'], ['spectrum', 'Flow through the spectrum'], ['locked', 'Stay on this palette']]))}`, 'Color')}
${group(`${slider('intensity', 'Energy', 75, 'How hard everything moves with the music.')}${slider('bloom', 'Glow', 65, '', 'min="0" max="120"')}${slider('model-lighting', 'Light on the dancer', 100, '', 'min="100" max="200" step="5"')}`, 'Light')}
${group(`${select('environment', 'Scene', `${Object.entries(journeys).map(([value, j]) => `<option value="${value}">${j.name}</option>`).join('')}${worlds.map((name, i) => `<option value="${i}">${name}</option>`).join('')}`)}${select('camera', 'Camera', options([['director', 'Follows the music'], ['orbit', 'Slow orbit'], ['locked', 'Holds still']]))}${select('finish', 'Film look', options([['auto', 'With retro scenes'], ['crt', 'Old television'], ['vhs', 'VHS tape'], ['off', 'Clean']]))}`, 'On stage')}
${more('look', `${select('color-pace', 'Color speed', options([['0.4', 'Very slow'], ['0.75', 'Slow'], ['1.15', 'Flowing']], '0.75'))}${slider('finish-strength', 'Film strength', 100, '', 'min="0" max="150"')}${toggle('finish-scan', 'Scanlines', true)}${toggle('finish-fringe', 'Colors split on the beat', true)}${toggle('finish-track', 'Tape tracking', true)}${toggle('finish-grain', 'Film grain', true)}${select('retro-tempo', 'Retro scene speed', options([['half', 'Half-time'], ['beat', 'On the beat'], ['double', 'Double-time']], 'beat'))}${slider('retro-pulse', 'Retro scene pulse', 100, '', 'min="0" max="150"')}`)}`;

const layers: [string, string, string, Icon][] = [['dancer', 'Dancer', 'The performer and their shadow', 'person'], ['portal', 'Portal', 'The gate of light behind the dancer', 'portal'], ['geometry', 'Orbitals', 'Crystals and ribbons of light', 'gem'], ['atmosphere', 'Atmosphere', 'The world and its beams', 'globe'], ['foreground', 'Foreground', 'Starbursts, comets and song effects', 'spark']];
const effects = `
${group(`${slider('effects', 'Strength', 85, '<span id="show-live">Scored to your song, part by part.</span>')}${select('overlay-content', 'On the desktop, show', options([['scene', 'The dancer and their effects'], ['portal', 'A portal into the scene'], ['soft', 'Softer bursts'], ['performer', 'Only the dancer']]), '', 'desktop-only')}${toggle('overlay-hand-trails', 'Hand trails', true, 'Light follows their hands across the desktop.', 'desktop-only')}`)}
${momentParts.map(part => `<section class="group-block part" style="--part:${partColors[part.id]}"><header><h3>${part.label}</h3></header><div class="group">${momentCatalog.filter(m => m.part === part.id).map(m => `<div class="row moment-row" data-row="${m.id}"><button class="moment-play" data-preview="${m.id}" aria-label="Preview ${m.label.toLowerCase()}" title="Preview">${icon('play', 13)}</button><label class="row-label" for="moment-${m.id}">${m.label}<small>${m.note}</small></label><span class="moment-count" data-count="${m.id}"></span><input type="checkbox" class="switch" id="moment-${m.id}" data-moment="${m.id}" checked/></div>`).join('')}</div></section>`).join('')}
${more('layers', layers.map(([key, name, note, symbol]) => row(`<span class="row-icon">${icon(symbol, 16)}</span><label class="row-label" for="layer-${key}">${name}<small>${note}</small></label><input type="checkbox" class="switch" id="layer-${key}" data-layer="${key}" checked/>`)).join(''), 'Layers <span id="layer-count">All on</span>')}`;

const display = `
<div class="places desktop-only" role="radiogroup" aria-label="Where they dance"><button id="view-desktop" class="place" role="radio" aria-checked="true"><span class="place-art desk"><b></b><b></b>${pose('vogue')}</span><strong>On your desktop</strong><small>Above your windows, wherever you drag them.</small></button><button id="view-stage" class="place" role="radio" aria-checked="false"><span class="place-art scene">${pose('waacking')}</span><strong>On stage</strong><small>In a window of its own, with the full scene.</small></button></div>
<div class="desktop-only">${group(`${toggle('lock-dancer', 'Lock in place', false, 'Clicks pass through to whatever is behind. <kbd>Ctrl</kbd> <kbd>Shift</kbd> <kbd>O</kbd>')}${row(`<span class="row-label">Move and resize<small>Drag the dancer to move. Drag a corner of the frame to resize.</small></span>`)}`, 'Desktop')}</div>
${group(`${select('quality', 'Quality', options([['auto', 'Automatic'], ['balanced', 'Easy on the computer'], ['high', 'High'], ['ultra', 'Highest']], 'auto'))}${select('frame-rate', 'Frame rate', options([['60', '60 fps'], ['display', 'Match my display']], '60'))}${toggle('reduce-motion', 'Reduce motion', false, 'Calms the camera, the background and the brightest effects.')}`, 'Picture')}
${more('display', `${select('lookahead', 'Plan ahead', options([['4', '4 seconds'], ['8', '8 seconds'], ['16', '16 seconds']], '8'), 'How early the show starts building to the next big moment.')}${row(`<span class="row-label"><span id="engine-label">Graphics</span><small id="fps"></small></span><button id="gpu-details" class="button">Details</button>`)}<pre id="gpu-output" class="report" hidden></pre>`)}`;

const record = `
${group(`<div class="record-card"><span class="place-art scene">${pose('disco')}${pose('house')}${pose('vogue')}</span><strong id="record-title">Record the whole performance</strong><p id="record-note">Choose a song first. It plays from the top while Afterglow films it, sound and all.</p><div class="record-spec"><span>Length <b id="record-length">0:00</b></span><span>Picture <b id="record-size">0 × 0</b></span><span>Format <b>WebM, 60 fps</b></span></div><button id="record-start" class="button primary large" disabled>${icon('record', 17)} Start recording</button></div>`)}`;

const help = `<ol class="steps">
<li><strong>Press play, anywhere.</strong><p>Afterglow listens to your computer from the moment it opens. Start a song in Spotify, a browser or any player, or add a file of your own.</p></li>
<li><strong>Keep the controls close.</strong><p>Rest the pointer on the floating card to open it. Drag it to any screen edge and it tucks itself in.</p></li>
<li><strong>Choose how they dance.</strong><p>Showcase gives each part of the song a style of its own, or hold one all the way through. New take choreographs the same song again.</p></li>
<li><strong>Light every part of the song.</strong><p>A vortex pulls toward the drop, flames land on it, petals fall through the break and fireworks close the show.</p></li>
<li><strong>Take it with you.</strong><p>Record films the full performance, sound included, as a video on your computer.</p></li></ol>
<p class="footnote">Everything stays on this computer. Tempo, parts and drops are estimates: if a beat is off, fix it under Music.</p>`;

const panes: [Pane, string, Icon, string, string][] = [['music', 'Music', 'music', '#ff375f', music], ['dancer', 'Dancer', 'dancer', '#5e5ce6', dancer], ['dance', 'Dance', 'dance', '#ff9f0a', dance], ['look', 'Look', 'look', '#bf5af2', look], ['effects', 'Effects', 'effects', '#30b0c7', effects], ['display', 'Display', 'display', '#0a84ff', display], ['record', 'Record', 'record', '#ff453a', record], ['help', 'How it works', 'help', '#8e8e93', help]];

export function settingsMarkup() {
  return `<nav class="side"><div class="side-top"><strong>Afterglow</strong></div><div class="side-list" role="tablist" aria-orientation="vertical" aria-label="Settings">${panes.map(([id, name, symbol, color]) => `<button id="tab-${id}" role="tab" data-pane="${id}" aria-controls="pane-${id}"><i style="background:${color}">${icon(symbol, 15)}</i>${name}</button>`).join('')}</div></nav>
<div class="content"><header class="content-top"><h1 id="pane-title"></h1></header><div class="scroll">${panes.map(([id, , , , body]) => `<div class="pane" role="tabpanel" id="pane-${id}" aria-labelledby="tab-${id}" hidden>${body}</div>`).join('')}</div></div><div class="settings-toast" role="status"></div>`;
}

/**
 * Settings live in one element that moves to wherever it is shown: a native window in the desktop app, a
 * floating panel in a browser. The controls stay the same objects, so they act on the stage directly.
 */
export class Settings {
  readonly root = document.createElement('div');
  readonly store = document.createElement('div');
  /** Called when a page comes into view, so its drawings can catch up. */
  onShow: (pane: Pane) => void = () => {};
  onKey: (event: KeyboardEvent) => void = () => {};
  onDrop: (file: File) => void = () => {};
  visible = false; pane: Pane = 'music';
  private popup?: Window | null; private toastTimer?: ReturnType<typeof setTimeout>;

  constructor() {
    this.root.className = 'settings'; this.root.innerHTML = settingsMarkup(); this.store.hidden = true; this.store.append(this.root); document.body.append(this.store);
    if (window.desktop) this.root.classList.add('in-app');
    const tabs = this.root.querySelector<HTMLElement>('.side-list')!;
    tabs.addEventListener('click', event => { const tab = (event.target as Element).closest<HTMLElement>('[data-pane]'); if (tab) this.select(tab.dataset.pane as Pane); });
    tabs.addEventListener('keydown', event => {
      const at = panes.findIndex(([id]) => id === this.pane), step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
      const next = step ? (at + step + panes.length) % panes.length : event.key === 'Home' ? 0 : event.key === 'End' ? panes.length - 1 : -1; if (next < 0) return;
      event.preventDefault(); this.select(panes[next][0]); this.root.querySelector<HTMLElement>(`#tab-${panes[next][0]}`)!.focus();
    });
    // Sliders fill as they go, whoever moves them.
    this.root.addEventListener('input', event => fill(event.target as HTMLInputElement));
    this.root.querySelectorAll<HTMLInputElement>('input[type=range]').forEach(fill);
    const saved = readPreference('settings.pane'); this.select(panes.some(([id]) => id === saved) ? saved as Pane : 'music', false);
    window.desktop?.onSettingsVisible(visible => { this.visible = visible; if (visible) this.onShow(this.pane); });
  }
  select(pane: Pane, remember = true) {
    this.pane = pane;
    for (const [id, name] of panes) { const on = id === pane, tab = this.root.querySelector<HTMLElement>(`#tab-${id}`)!; tab.setAttribute('aria-selected', String(on)); tab.tabIndex = on ? 0 : -1; this.root.querySelector<HTMLElement>(`#pane-${id}`)!.hidden = !on; if (on) this.root.querySelector('#pane-title')!.textContent = name; }
    this.root.querySelector('.scroll')!.scrollTop = 0;
    if (remember) savePreference('settings.pane', pane);
    if (this.visible) this.onShow(pane);
  }
  async open(pane?: Pane) {
    if (pane) this.select(pane);
    if (!window.desktop) { if (!this.root.isConnected || this.store.contains(this.root)) { this.root.classList.add('in-page'); document.body.append(this.root); } this.visible = true; this.root.hidden = false; this.onShow(this.pane); return; }
    if (!this.popup || this.popup.closed) await this.build();
    await window.desktop.showSettings();
  }
  close() { this.visible = false; if (window.desktop) void window.desktop.hideSettings(); else this.root.hidden = true; }
  private async build() {
    const popup = this.popup = window.open('about:blank', 'afterglow-settings'); if (!popup) throw new Error('Settings could not open.');
    const page = popup.document; page.documentElement.lang = 'en'; page.title = 'Afterglow Settings'; page.documentElement.className = 'settings-window';
    const base = page.createElement('base'); base.href = document.baseURI; page.head.append(base);
    const loads = Array.from(document.head.querySelectorAll<HTMLElement>('link[rel=stylesheet],style'), sheet => {
      const copy = page.importNode(sheet, true); if (copy instanceof popup.window.HTMLLinkElement || copy.tagName === 'LINK') (copy as HTMLLinkElement).href = (sheet as HTMLLinkElement).href;
      page.head.append(copy); return copy.tagName === 'LINK' ? new Promise(done => { copy.onload = copy.onerror = done; }) : undefined;
    });
    page.body.append(this.root);
    page.addEventListener('keydown', event => { if (event.key === 'Escape' && !(event.target as Element).closest?.('input[type=search]')) this.close(); else this.onKey(event); });
    page.addEventListener('dragover', event => event.preventDefault());
    page.addEventListener('drop', event => { event.preventDefault(); const file = event.dataTransfer?.files[0]; if (file) this.onDrop(file); });
    popup.addEventListener('resize', () => { if (this.visible) this.onShow(this.pane); });
    // Should the window ever really close, the controls come home first.
    popup.addEventListener('pagehide', () => { this.store.append(this.root); this.visible = false; });
    await Promise.race([Promise.all(loads), new Promise(done => setTimeout(done, 2000))]);
  }
  toast(message: string) {
    const el = this.root.querySelector<HTMLElement>('.settings-toast')!; el.textContent = message; el.toggleAttribute('data-on', true);
    clearTimeout(this.toastTimer); this.toastTimer = setTimeout(() => el.removeAttribute('data-on'), 4500);
  }
}
export function fill(input: HTMLInputElement) { if (input.type === 'range') input.style.setProperty('--fill', `${(Number(input.value) - Number(input.min)) / (Number(input.max) - Number(input.min) || 1) * 100}%`); }
