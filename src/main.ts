import './style.css';
import { persistControls, readPreference, savePreference, savedCharacter } from './preferences';
import './overlay.css';
import './studio.css';
import { mountCharacterLibrary } from './character-library';
import { setupDirectorTabs } from './studio-ui';
import { Stage, palettes } from './stage';
import { AudioEngine } from './audio';
import { plan, sampleAt } from './analysis.mjs';
import { characters, defaultCharacter, thumbnailUrl } from './characters';
import { demoTracks } from './demos';
import { setupMusicLibrary } from './music-library';
import { worlds } from './show.mjs';
import { setupOverlay, type DesktopBridge } from './overlay';
import { duetSource } from './duet';

declare global {
  interface Window { desktop?: DesktopBridge; __afterglow: Record<string, unknown> }
}
const icons = {
  play: '<path d="m9 5 11 7-11 7z"/>', pause: '<path d="M8 5v14M16 5v14"/>', upload: '<path d="M12 16V3m-5 5 5-5 5 5M4 15v6h16v-6"/>', expand: '<path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5"/>', music: '<path d="M9 18V5l12-2v13M9 9l12-2"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/>', back: '<path d="M5 5v14m14-14L8 12l11 7z"/>', arrow: '<path d="M5 12h14m-5-5 5 5-5 5"/>', record: '<circle cx="12" cy="12" r="7"/>', layers: '<path d="m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5"/>', close: '<path d="m6 6 12 12M6 18 18 6"/>', check: '<path d="m5 12 4 4L19 6"/>', eye: '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12"/><circle cx="12" cy="12" r="3"/>', bolt: '<path d="m13 2-9 12h7l-1 8 10-12h-7z"/>', gear: '<circle cx="12" cy="12" r="4"/><path d="M12 2v3m0 14v3M2 12h3m14 0h3M5 5l2 2m10 10 2 2M5 19l2-2M17 7l2-2"/>', download: '<path d="M12 3v13m-5-5 5 5 5-5M4 16v5h16v-5"/>', volume: '<path d="m11 4-6 5H2v6h3l6 5zM15 8c3 2 3 6 0 8m3-11c5 4 5 10 0 14"/>'
};
const icon = (name: keyof typeof icons, size = 18) => `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name]}</svg>`;
const $ = <T extends HTMLElement = HTMLElement>(selector: string) => document.querySelector<T>(selector)!;
const timeLabel = (seconds: number) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
const initialCharacter = characters.find(c => c.id === savedCharacter(characters.map(c => c.id), defaultCharacter.id))!;
const sectionColors: Record<string, string> = { intro: '#64667f', groove: '#6b8da8', build: '#c3a5ef', drop: '#94ddc5', break: '#777da4', outro: '#686776', ambient: '#696f78' };

$('#app').innerHTML = `
<header class="topbar"><a class="brand" href="#" aria-label="Afterglow Studio"><span class="brand-mark">a<span>°</span></span><span>afterglow<span class="brand-sub">MOTION STUDIO</span></span></a><nav><span class="nav-active">Studio</span><button id="guide-open">How it works ${icon('arrow', 14)}</button></nav><div class="top-actions"><span class="local-pill"><i></i> LOCAL ENGINE</span><button class="button subtle" id="cast-open">Characters</button><button class="button subtle" id="controls-open">Controls</button><button class="button subtle" id="overlay-open" title="Transparent always-on-top scene">${icon('layers', 15)} Overlay</button><button class="button subtle" id="export-open">${icon('record', 15)} Export video</button><button class="button primary" id="import">${icon('upload', 15)} Import track</button></div></header>
<main><div class="workspace-heading"><div><span class="eyebrow">YOUR MUSIC. YOUR CAST. YOUR WORLD.</span><h1>Set the stage<span>.</span></h1></div><div class="engine-status"><span class="status-dot"></span><span id="engine-label">Starting render engine</span><button id="gpu-details" class="icon-button" aria-label="GPU diagnostics">${icon('gear', 16)}</button></div></div>
<div class="workspace"><section class="preview-column"><div class="stage-shell" id="stage-shell"><div id="stage"></div><div class="stage-top"><span class="stage-badge"><i></i> LIVE PREVIEW</span><span id="stage-scene">01 / ULTRAVIOLET</span><button id="fullscreen" class="icon-button" title="Immersive view (F)" aria-label="Immersive view">${icon('expand', 17)}</button></div><div class="stage-corner left"><span class="tiny">PERFORMER 01</span><strong id="performer-name">${initialCharacter.name}</strong><button id="stage-cast" class="stage-cast-button" aria-label="Change performer">Change performer ↗</button><span id="motion-name">Beat-locked · Adaptive choreography</span></div><div class="stage-corner right"><span class="tiny">UP NEXT</span><strong id="next-cue">Waiting for a track</strong><span id="cue-countdown">The whole song. Planned ahead.</span></div><div class="stage-bottom"><span><i class="status-dot"></i><span id="fps">— FPS</span><b> / </b><span id="render-quality">ULTRA</span></span><span id="frame-section">IDLE SCENE</span><span>3D / REALTIME</span></div><button id="exit-immersive" class="button subtle">${icon('close', 15)} Exit immersive</button><div id="drop-overlay">${icon('upload', 40)}<strong>Drop your next performance.</strong><span>MP3, WAV, M4A, OGG or FLAC</span></div></div>
<div class="track-panel"><div class="track-icon">${icon('music', 22)}</div><div class="track-copy"><strong id="track-name">Your sound. A whole new dimension.</strong><span id="track-subtitle">Drop an audio file, or choose a song below.</span></div><div class="demo-controls"><div class="song-picker"><select id="demo-track" aria-label="Song">${demoTracks.map(track => `<option value="${track.id}">${track.label}</option>`).join('')}</select><span id="music-library-status">Demo songs</span></div><div class="song-buttons"><button class="button subtle" id="demo">Load track ${icon('arrow', 15)}</button><button class="button subtle" id="music-folder">MP3s folder ↗</button></div></div></div>
<div class="timeline-panel"><div class="timeline-heading"><span class="eyebrow">PERFORMANCE TIMELINE</span><div class="timeline-legend"><i class="legend build"></i> Build <i class="legend drop"></i> Drop <span class="drop-hint" title="Shift+click the waveform to add a drop there, or Shift+click a drop marker to remove it">Shift+click: edit drops</span> <span id="plan-status">No track analyzed</span></div></div><div id="section-strip" class="section-strip"></div><div id="routine-strip" class="routine-strip" aria-label="Choreography combinations"></div><div class="waveform-wrap"><canvas id="waveform" aria-hidden="true"></canvas><div id="drop-markers" aria-hidden="true"></div><input id="seek" type="range" min="0" max="100" step="0.01" value="0" aria-label="Seek through track" disabled/><div id="playhead"></div><div id="timeline-empty">A full-track plan appears here after import</div></div><div class="time-ruler"><span>0:00</span><span id="quarter">—</span><span id="half">—</span><span id="three-quarter">—</span><span id="duration">—</span></div><div class="transport"><div class="transport-left"><button id="restart" class="icon-button" aria-label="Restart track" disabled>${icon('back', 17)}</button><button id="play" class="play-button" aria-label="Play" disabled>${icon('play', 20)}</button><span class="transport-time"><strong id="current-time">0:00</strong><span> / </span><span id="total-time">0:00</span></span></div><div class="beat-dots"><i></i><i></i><i></i><i></i></div><div class="transport-right">${icon('volume', 16)}<input type="range" id="volume" min="0" max="100" value="70" aria-label="Volume"/><button id="loop" class="loop-button" aria-pressed="false" title="Loop track">LOOP</button></div></div></div></section>
<aside class="director"><div class="director-title"><div>${icon('bolt', 18)}<h2>Creative direction</h2></div><span class="version">01</span></div><div class="director-content"><section class="control-section"><div class="section-heading"><h3>Atmosphere</h3><span>01</span></div><div class="palette-grid color-palettes">${Object.entries(palettes).map(([name, colors]) => `<button class="palette ${name === 'ultraviolet' ? 'active' : ''}" data-palette="${name}" aria-pressed="${name === 'ultraviolet'}"><span class="palette-image" style="background:radial-gradient(ellipse at 35% 30%,${colors[2]}aa,transparent 48%),linear-gradient(135deg,${colors[0]},${colors[1]})"></span><span>${name.charAt(0).toUpperCase() + name.slice(1)}</span></button>`).join('')}</div><div class="select-row"><label for="environment">World</label><select id="environment"><option value="auto">Auto · full-song journey</option>${worlds.map((name, i) => `<option value="${i}">${name}</option>`).join('')}</select></div><div class="select-row"><label for="color-mode">Color changes</label><select id="color-mode"><option value="phrase">Silk palette journey</option><option value="spectrum">Liquid spectrum</option><option value="locked">Fixed palette</option></select></div><div class="select-row"><label for="color-pace">Color flow</label><select id="color-pace"><option value="0.4">Glacial</option><option value="0.75" selected>Slow &amp; smooth</option><option value="1.15">Flowing</option></select></div><label class="range-label" for="effects">Timed effects <output id="effects-value">85%</output></label><input id="effects" type="range" min="0" max="100" value="85"/><span class="small-note" id="show-live">Light sweeps, starbursts and floor echoes, scored to your track.</span><label class="range-label" for="intensity">Energy <output id="intensity-value">75%</output></label><input id="intensity" type="range" min="0" max="100" value="75"/><label class="range-label" for="bloom">Bloom <output id="bloom-value">65%</output></label><input id="bloom" type="range" min="0" max="120" value="65"/></section>
<section class="control-section"><div class="section-heading"><h3>Choreography</h3><span>02</span></div><div class="performer-card"><div class="performer-avatar"><img id="character-thumb" src="${thumbnailUrl(`thumbs/${initialCharacter.thumbnail ?? `${initialCharacter.id}.png`}`)}" alt=""/></div><div><strong id="character-label">${initialCharacter.name}</strong><span id="character-status">Rigged character · mocap</span></div><button id="model-import" class="icon-button" aria-label="Import animated character" title="Import animated GLB or FBX">${icon('upload', 16)}</button></div><button id="character-browse" class="button character-browse">Choose character <span>${characters.length} models →</span></button><div class="select-row"><label for="camera">Camera</label><select id="camera"><option value="director">Auto director</option><option value="orbit">Slow orbit</option><option value="locked">Locked front</option></select></div><div class="select-row"><label for="lookahead">Look ahead</label><select id="lookahead"><option value="4">4 seconds</option><option value="8" selected>8 seconds</option><option value="16">16 seconds</option></select></div><div class="select-row"><label for="dance-pace">Dance pace</label><select id="dance-pace"><option value="auto">Follow the music</option><option value="half">Half-time</option><option value="full">Full groove</option></select></div><label class="range-label" for="model-lighting">Model lighting <output id="model-lighting-value">100%</output></label><input id="model-lighting" type="range" min="100" max="200" step="5" value="100"/><span class="small-note">Brighten the performers while keeping the scene lighting.</span><div class="select-row"><label for="dance-style">Dance style</label><select id="dance-style"><option value="cinematic">Cinematic combinations</option><option value="street">Street / hip-hop</option><option value="flow">Fluid / lyrical</option><option value="club">Club / footwork</option></select></div><div class="select-row"><label for="backup-dancers">Backup dancers</label><select id="backup-dancers"><option value="off">Off</option><option value="lead">Same as lead</option>${characters.map(c => `<option value="${c.id}">${c.name}</option>`).join('')}</select></div><label class="reduce-motion" title="Each backup dances and enters two beats after the dancer before them, like Stagger explosions"><input type="checkbox" id="backup-stagger" checked/> Stagger backups · 2 beats each</label><span class="small-note" id="backup-status">Two backups join at the third drop.</span><label class="range-label" for="fluidity">Flow <output id="fluidity-value">85%</output></label><input id="fluidity" type="range" min="0" max="100" value="85"/><label class="range-label" for="complexity">Combined moves <output id="complexity-value">80%</output></label><input id="complexity" type="range" min="0" max="100" value="80"/><label class="range-label" for="joint-sync">Joint beat accents <output id="joint-sync-value">70%</output></label><input id="joint-sync" type="range" min="0" max="100" value="70"/><span class="small-note" id="dance-live">Slows down in quiet sections.</span><div id="choreo-live" class="choreo-live"><div><span id="combo-phase">DIRECTOR</span><span class="choreo-dot"></span></div><strong id="combo-name">Six motifs. Endless combinations.</strong><small id="combo-next">Call, answer, reprise. Grounded in the beat.</small><div class="tension-track"><i id="tension-fill"></i></div></div><button id="dance-import" class="text-button">${icon('upload', 13)} Import Mixamo dance</button><div class="insight"><span>${icon('bolt', 14)}</span><p id="insight">The director reads the entire track before playback, preparing movement and effects for what's coming.</p></div></section>
<section class="control-section layers-section"><div class="section-heading"><h3>Scene layers</h3><span id="layer-count">5 ACTIVE</span></div>${[['dancer', 'Performer', 'Rigged motion'], ['portal', 'Portal', 'Radial geometry'], ['geometry', 'Orbitals', 'Crystals & light ribbons'], ['atmosphere', 'Atmosphere', 'Six worlds & light fans'], ['foreground', 'Foreground', 'Starbursts, comets & trails']].map(([key, name, desc]) => `<label class="layer-row"><span class="layer-symbol">${icon(key === 'dancer' ? 'eye' : 'layers', 15)}</span><span><strong>${name}</strong><small>${desc}</small></span><input type="checkbox" data-layer="${key}" checked/><span class="switch"></span></label>`).join('')}</section>
<section class="control-section final-section"><div class="section-heading"><h3>Render & timing</h3><span>04</span></div><div class="select-row"><label for="quality">Quality</label><select id="quality"><option value="balanced">Balanced · 1×</option><option value="high">High · 1.5× + MSAA</option><option value="ultra" selected>Ultra · 2× + MSAA</option></select></div><div class="timing-row"><label>BPM <input id="bpm" type="number" min="40" max="240" step="0.5" value="120" disabled/></label><label>Beat offset <input id="offset" type="number" min="0" max="1.5" step="0.01" value="0" disabled/></label><button id="apply-timing" class="icon-button" aria-label="Apply tempo and beat offset" disabled>${icon('check', 18)}</button></div><span id="bpm-confidence" class="small-note">Tempo is estimated when a track loads.</span><label class="reduce-motion"><input type="checkbox" id="reduce-motion"/> Reduced camera & background motion</label></section></div><div class="director-footer"><i></i> Everything stays on your machine.</div></aside></div><footer class="page-footer"><span>AFTERGLOW STUDIO <b>/</b> MADE OF MUSIC & MOTION</span><span><kbd>SPACE</kbd> Play / pause <kbd>F</kbd> Immersive</span></footer></main>
<input id="audio-file" type="file" accept="audio/*,.mp3,.wav,.flac,.m4a,.ogg" hidden/><input id="model-file" type="file" accept=".glb,.fbx" hidden/><input id="dance-file" type="file" accept=".fbx,.glb" hidden/>
<div id="loading" class="loading hidden" role="status"><div class="loading-card"><span class="eyebrow">READING THE ROOM. AND THE TRACK.</span><h2 id="loading-title">Planning your performance</h2><p id="loading-message">Decoding audio locally…</p><div class="progress-track"><div id="progress"></div></div><button id="cancel-load" class="text-button">Cancel</button></div></div><div id="toast" class="toast hidden" role="status"></div>
<dialog id="dialog" aria-labelledby="dialog-tag"><div class="dialog-head"><span class="eyebrow" id="dialog-tag">AFTERGLOW</span><button id="dialog-close" class="icon-button" aria-label="Close dialog">${icon('close')}</button></div><div id="dialog-body"></div></dialog>`;

let stage: Stage;
try { stage = new Stage($('#stage'), initialCharacter.id); } catch (error) { $('#engine-label').textContent = 'GPU unavailable'; $('#stage').innerHTML = '<div class="stage-error">WebGL 2 could not start. Enable hardware acceleration and restart Afterglow.</div>'; throw error; }
const audio = new AudioEngine();
let analysis: any, loadingId = 0, worker: Worker | undefined, toastTimer: ReturnType<typeof setTimeout>, loop = false;
let recording: MediaRecorder | undefined, recordChunks: Blob[] = [], recordingStart = 0;
let loadedName = '', importBusy = false, trackKey = '';
let preferenceErrorShown = false;
document.addEventListener('preference-save-error', () => { if (!preferenceErrorShown) { preferenceErrorShown = true; toast('Settings could not be saved. Check available disk space.'); } });
const toast = (message: string) => { $('#toast').textContent = message; $('#toast').classList.remove('hidden'); clearTimeout(toastTimer); toastTimer = setTimeout(() => $('#toast').classList.add('hidden'), 6000); };
const setText = (id: string, value: string) => { const el = $(id); if (el.textContent !== value) el.textContent = value; };
const modal = (tag: string, html: string) => { $('#dialog-tag').textContent = tag; $('#dialog-body').onclick = null; $('#dialog-body').innerHTML = html; $('#dialog').classList.remove('wide'); $('#dialog').scrollTop = 0; if (!$<HTMLDialogElement>('#dialog').open) $<HTMLDialogElement>('#dialog').showModal(); };
const syncPlay = () => { $('#play').innerHTML = icon(audio.playing ? 'pause' : 'play', 20); $('#play').setAttribute('aria-label', audio.playing ? 'Pause' : 'Play'); };
stage.ready.then(() => { $('#engine-label').textContent = /Direct3D11/i.test(stage.rendererName) ? 'D3D11 accelerated' : /swiftshader|llvmpipe|software/i.test(stage.rendererName) ? 'Software renderer detected' : 'GPU accelerated'; if (analysis) updatePlan(); }).catch(error => { toast(stage.modelError); console.error(error); });

function progress(value: number, message: string) { $('#progress').style.width = `${value * 100}%`; $('#loading-message').textContent = message; }
function lockTransport(locked: boolean) { for (const id of ['play', 'restart', 'seek', 'bpm', 'offset', 'apply-timing']) $<HTMLButtonElement>(`#${id}`).disabled = locked; }
async function loadTrack(bytes: ArrayBuffer, name: string) {
  if (recording?.state === 'recording') { toast('Stop recording before importing another track.'); return; }
  const id = ++loadingId; worker?.terminate(); audio.pause(); syncPlay(); lockTransport(true);
  $('#loading').classList.remove('hidden'); progress(.03, 'Decoding audio locally…');
  try {
    const digest = await crypto.subtle.digest('SHA-256', bytes);
    const decoded = await audio.decode(bytes);
    const key = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join(''); if (id !== loadingId) return;
    progress(.12, 'Mapping energy, transients and the beat grid…');
    const result: any = await new Promise((resolve, reject) => {
      worker = new Worker(new URL('./analysis.worker.ts', import.meta.url), { type: 'module' });
      worker.onmessage = event => { if (event.data.error) reject(new Error(event.data.error)); else if (event.data.result) resolve(event.data.result); else progress(.12 + event.data.progress * .86, event.data.progress > .8 ? 'Arranging choreography and scene cues…' : 'Mapping energy, transients and the beat grid…'); };
      worker.onerror = () => reject(new Error('Audio analysis failed. Try a shorter track.'));
      worker.postMessage({ samples: decoded.samples, sampleRate: decoded.sampleRate }, [decoded.samples.buffer]);
    });
    if (id !== loadingId) return;
    worker?.terminate(); worker = undefined; audio.load(decoded.buffer); analysis = result; loadedName = name; trackKey = key;
    const timing = readPreference(`timing.${trackKey}`) as { bpm?: number; offset?: number } | null;
    const restoredTiming = timing && typeof timing.bpm === 'number' && Number.isFinite(timing.bpm) && timing.bpm >= 40 && timing.bpm <= 240 && typeof timing.offset === 'number' && timing.offset >= 0 && timing.offset < 60 / timing.bpm;
    // Manual drop corrections are keyed to the audio digest, like the beat grid.
    const edits = readPreference(`drops.${trackKey}`) as { add?: unknown; remove?: unknown } | null;
    const list = (value: unknown) => Array.isArray(value) && value.every(n => typeof n === 'number' && Number.isFinite(n)) ? value as number[] : null;
    const add = list(edits?.add ?? []), remove = list(edits?.remove ?? []);
    const restoredDrops = !!edits && !!add && !!remove && (add.length + remove.length > 0);
    if (restoredDrops) analysis.dropEdits = { add, remove };
    if (restoredTiming) plan(analysis, timing.bpm, timing.offset); else if (restoredDrops) plan(analysis);
    $('#track-name').textContent = name; $('#track-subtitle').textContent = `${timeLabel(analysis.duration)} · Analyzed locally · ${analysis.phrases.length} choreographed phrases`;
    $<HTMLInputElement>('#seek').max = String(analysis.duration); $<HTMLInputElement>('#seek').value = '0';
    $<HTMLInputElement>('#bpm').value = String(analysis.bpm); $<HTMLInputElement>('#offset').value = analysis.offset.toFixed(2);
    $('#bpm-confidence').textContent = restoredTiming ? 'Saved manual beat grid restored.' : analysis.silent ? 'Silent track · no rhythmic cues generated.' : `${Math.round(analysis.confidence * 100)}% tempo confidence · adjust if half/double time.`;
    $('#total-time').textContent = timeLabel(analysis.duration); $('#duration').textContent = timeLabel(analysis.duration);
    $('#quarter').textContent = timeLabel(analysis.duration / 4); $('#half').textContent = timeLabel(analysis.duration / 2); $('#three-quarter').textContent = timeLabel(analysis.duration * .75);
    $('#timeline-empty').classList.add('hidden'); updatePlan(); drawWaveform(); lockTransport(false);
    toast('Performance ready. Press Space to play.');
  } catch (error) { if (id === loadingId) { toast(error instanceof Error ? error.message : 'Could not load this audio file.'); lockTransport(!analysis); worker?.terminate(); worker = undefined; } }
  finally { if (id === loadingId) $('#loading').classList.add('hidden'); }
}
function updatePlan() {
  if (!analysis) return;
  const routine = stage.planChoreography(analysis);
  $('#section-strip').innerHTML = analysis.sections.map((section: any) => `<button style="width:${(section.end - section.start) / analysis.duration * 100}%;--section-color:${sectionColors[section.kind]}" data-time="${section.start}" title="${section.kind} at ${timeLabel(section.start)}">${section.kind}</button>`).join('');
  $('#plan-status').textContent = `${routine.length} linked moves`;
  $('#section-strip').querySelectorAll<HTMLButtonElement>('button').forEach(button => button.onclick = () => { if (recording?.state !== 'recording') void audio.seek(Number(button.dataset.time)); });
  $('#insight').textContent = `${routine.length} linked moves from ${stage.actions.length} motion takes. Buildups gather, lift and suspend before the release.`;
  const impacts = analysis.cues.filter((cue: any) => cue.type === 'impact');
  $('#drop-markers').innerHTML = impacts.map((cue: any, i: number) => `<i class="${analysis.drops?.[i]?.manual ? 'manual' : ''}" style="left:${cue.time / analysis.duration * 100}%" title="Drop ${i + 1} at ${timeLabel(cue.time)}"><span>${i + 1}</span></i>`).join('');
  $('#routine-strip').innerHTML = routine.map((segment: any) => `<button class="routine-${segment.role}" style="width:${(segment.end - segment.start) / analysis.duration * 100}%" data-time="${segment.start}" title="${segment.actName} · ${segment.combo}: ${segment.label}"><span>${segment.combo}</span></button>`).join('');
  $('#routine-strip').querySelectorAll<HTMLButtonElement>('button').forEach(button => button.onclick = () => { if (recording?.state !== 'recording') void audio.seek(Number(button.dataset.time)); });
}
function drawWaveform() {
  const canvas = $<HTMLCanvasElement>('#waveform'), ctx = canvas.getContext('2d')!;
  const rect = canvas.getBoundingClientRect(), ratio = devicePixelRatio; canvas.width = rect.width * ratio; canvas.height = rect.height * ratio; ctx.scale(ratio, ratio);
  if (!analysis) return;
  const width = rect.width, height = rect.height, wave = analysis.waveform;
  // Measured builds along the top edge, lead-line presence along the bottom.
  ctx.globalAlpha = .75; ctx.fillStyle = '#c3a5ef';
  for (const build of analysis.builds ?? []) ctx.fillRect(build.start / analysis.duration * width, 0, (build.end - build.start) / analysis.duration * width, 2);
  ctx.fillStyle = '#f0a869';
  for (const vocal of analysis.vocals ?? []) ctx.fillRect(vocal.start / analysis.duration * width, height - 2, (vocal.end - vocal.start) / analysis.duration * width, 2);
  const bars = Math.floor(width / 3);
  for (let i = 0; i < bars; i++) {
    const pointTime = i / bars * analysis.duration, section = analysis.sections.find((s: any) => pointTime >= s.start && pointTime < s.end);
    ctx.fillStyle = sectionColors[section?.kind] || '#75859e';
    const size = Math.max(2, Math.pow(wave[Math.floor(i / bars * wave.length)], .7) * (height - 12)); ctx.globalAlpha = .72; ctx.fillRect(i * 3, (height - size) / 2, 1.5, size);
  }
}
new ResizeObserver(drawWaveform).observe($('#waveform'));
$('#cancel-load').onclick = () => { loadingId++; worker?.terminate(); worker = undefined; $('#loading').classList.add('hidden'); lockTransport(!analysis); toast('Import canceled.'); };
$('#import').onclick = () => { if (recording?.state === 'recording') return toast('Stop recording before importing.'); $<HTMLInputElement>('#audio-file').click(); };
$<HTMLInputElement>('#audio-file').onchange = async event => { const input = event.target as HTMLInputElement, file = input.files?.[0]; input.value = ''; if (file) await importAudio(file); };
async function importAudio(file: File) { if (file.size > 250 * 1024 * 1024) return toast('Please use an audio file under 250 MB.'); await loadTrack(await file.arrayBuffer(), file.name.replace(/\.[^.]+$/, '')); }
$('#demo').onclick = async () => {
  if (importBusy || recording?.state === 'recording') return; importBusy = true;
  try {
    const selected = $<HTMLSelectElement>('#demo-track').value;
    if (selected.startsWith('local:')) {
      if (!window.desktop?.readMusic) throw new Error('Open the desktop app to use the MP3s folder.');
      const track = await window.desktop.readMusic(selected.slice(6));
      await loadTrack(new Uint8Array(track.bytes).buffer, track.name);
    } else {
      const demo = demoTracks.find(track => track.id === selected) ?? demoTracks[0];
      const response = await fetch(`./audio/${demo.id}.m4a`);
      if (!response.ok) throw new Error('Demo audio is missing. Import a local track to continue.');
      await loadTrack(await response.arrayBuffer(), demo.name);
    }
  }
  catch (error) { toast(error instanceof Error ? error.message : 'Could not load track.'); }
  finally { importBusy = false; }
};
setupMusicLibrary(toast);
async function togglePlay() { if (!analysis || !$<HTMLButtonElement>('#play').disabled) { if (!analysis) return; if (audio.playing) audio.pause(); else await audio.play(); syncPlay(); } }
$('#play').onclick = () => { void togglePlay(); };
$('#restart').onclick = () => { void audio.seek(0); };
let editingDrops = false;
$<HTMLInputElement>('#seek').oninput = event => { if (!editingDrops) void audio.seek(Number((event.target as HTMLInputElement).value)); };
// Shift+click the waveform: add a drop there, or remove the nearest marker.
$('#seek').addEventListener('pointerdown', event => {
  if (!event.shiftKey || !analysis || recording?.state === 'recording') return;
  event.preventDefault(); editingDrops = true; setTimeout(() => { editingDrops = false; }, 250);
  const rect = $('#seek').getBoundingClientRect(), time = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)) * analysis.duration;
  toggleDrop(time);
});
function toggleDrop(time: number) {
  const beat = 60 / analysis.bpm, edits = { add: [...(analysis.dropEdits?.add ?? [])], remove: [...(analysis.dropEdits?.remove ?? [])] };
  const near = analysis.cues.find((cue: any) => cue.type === 'impact' && Math.abs(cue.time - time) < Math.max(beat * 2, analysis.duration * .006));
  if (near) {
    const added = edits.add.findIndex(t => Math.abs(t - near.time) < beat * 2);
    if (added >= 0) edits.add.splice(added, 1); else edits.remove.push(near.time);
  } else {
    const removed = edits.remove.findIndex(t => Math.abs(t - time) < beat * 2);
    if (removed >= 0) edits.remove.splice(removed, 1); else edits.add.push(time);
  }
  analysis.dropEdits = edits; plan(analysis); savePreference(`drops.${trackKey}`, edits); updatePlan(); drawWaveform();
  const count = analysis.cues.filter((cue: any) => cue.type === 'impact').length;
  toast(`${near ? `Drop at ${timeLabel(near.time)} removed` : `Drop added at ${timeLabel(time)}`}. ${count} drop${count === 1 ? '' : 's'}; choreography replanned.`);
}
$<HTMLInputElement>('#volume').oninput = event => { audio.gain.gain.setTargetAtTime(Number((event.target as HTMLInputElement).value) / 100, audio.context.currentTime, .015); };
$('#loop').onclick = () => { if (recording?.state === 'recording') return; loop = !loop; savePreference('loop', loop); $('#loop').setAttribute('aria-pressed', String(loop)); };
audio.onEnd = () => { if (recording?.state === 'recording') stopRecording(); else if (loop) void audio.play().then(syncPlay); syncPlay(); };
for (const key of ['intensity', 'bloom', 'effects'] as const) $<HTMLInputElement>(`#${key}`).oninput = event => { const value = Number((event.target as HTMLInputElement).value); stage.settings[key] = value / 100; $(`#${key}-value`).textContent = `${value}%`; };
document.querySelectorAll<HTMLButtonElement>('[data-palette]').forEach(button => button.onclick = () => {
  stage.setPalette(button.dataset.palette as keyof typeof palettes); savePreference('palette', button.dataset.palette);
  document.querySelectorAll('[data-palette]').forEach(el => { el.classList.toggle('active', el === button); el.setAttribute('aria-pressed', String(el === button)); });
  $('#stage-scene').textContent = `0${Object.keys(palettes).indexOf(stage.settings.palette) + 1} / ${stage.settings.palette.toUpperCase()}`;
});
for (const key of ['camera', 'quality', 'environment'] as const) $<HTMLSelectElement>(`#${key}`).onchange = event => { stage.settings[key] = (event.target as HTMLSelectElement).value; if (key === 'quality') { stage.resize(); $('#render-quality').textContent = stage.settings.quality.toUpperCase(); } };
$<HTMLSelectElement>('#color-mode').onchange = event => { stage.setColorMode((event.target as HTMLSelectElement).value); };
$<HTMLSelectElement>('#color-pace').onchange = event => { stage.setColorPace(Number((event.target as HTMLSelectElement).value)); };
$<HTMLSelectElement>('#lookahead').onchange = event => { stage.settings.lookahead = Number((event.target as HTMLSelectElement).value); };
$<HTMLSelectElement>('#dance-pace').onchange = event => { stage.settings.dancePace = (event.target as HTMLSelectElement).value; updatePlan(); };
$<HTMLSelectElement>('#dance-style').onchange = event => { stage.settings.danceStyle = (event.target as HTMLSelectElement).value; updatePlan(); };
$<HTMLSelectElement>('#backup-dancers').onchange = event => { stage.settings.backupDancers = (event.target as HTMLSelectElement).value; };
$<HTMLInputElement>('#backup-stagger').onchange = event => { stage.settings.backupStagger = (event.target as HTMLInputElement).checked; };
function backupStatus() {
  const b = stage.backupStatus;
  if (b.state === 'off') return 'Two backups join at the third drop, sync up for group moves, and finish with a high-five.';
  if (b.state === 'loading') return `Preloading ${b.name} backups…`;
  if (b.state === 'error') return 'Backups could not load. The lead keeps dancing.';
  if (!analysis) return `${b.name} backups ready for the third drop.`;
  if (b.entrance === undefined) return `${b.name} backups ready · this track has ${b.drops} drop${b.drops === 1 ? '' : 's'}; they join at the third.`;
  if (b.finale > 0) return b.finale >= .96 ? 'High-five! The whole crew finishes together.' : 'Finale · coming together for a high-five.';
  if (b.together > .5) return 'Together · the whole crew dances in sync.';
  return b.visible ? `${b.name} backups · group moves and a high-five finale.` : `${b.name} backups ready · enter at ${timeLabel(b.entrance)}.`;
}
for (const key of ['fluidity', 'complexity'] as const) $<HTMLInputElement>(`#${key}`).oninput = event => {
  const value = Number((event.target as HTMLInputElement).value); stage.settings[key] = value / 100; $(`#${key}-value`).textContent = `${value}%`;
};
$<HTMLInputElement>('#complexity').onchange = updatePlan;
$<HTMLInputElement>('#joint-sync').oninput = event => { const value = Number((event.target as HTMLInputElement).value); stage.settings.jointSync = value / 100; $('#joint-sync-value').textContent = `${value}%`; };
$<HTMLInputElement>('#model-lighting').oninput = event => { const value = Number((event.target as HTMLInputElement).value); stage.settings.modelLighting = value / 100; $('#model-lighting-value').textContent = `${value}%`; };
$<HTMLInputElement>('#reduce-motion').onchange = event => { stage.settings.motion = (event.target as HTMLInputElement).checked ? .12 : 1; };
document.querySelectorAll<HTMLInputElement>('[data-layer]').forEach(input => input.onchange = () => { stage.settings.layers[input.dataset.layer as keyof typeof stage.settings.layers] = input.checked; $('#layer-count').textContent = `${Object.values(stage.settings.layers).filter(Boolean).length} ACTIVE`; });
$('#apply-timing').onclick = () => {
  if (!analysis) return; const bpm = Number($<HTMLInputElement>('#bpm').value), offset = Number($<HTMLInputElement>('#offset').value);
  if (!Number.isFinite(bpm) || bpm < 40 || bpm > 240 || !Number.isFinite(offset) || offset < 0 || offset >= 60 / bpm) return toast('Use 40–240 BPM and an offset shorter than one beat.');
  plan(analysis, bpm, offset); savePreference(`timing.${trackKey}`, { bpm, offset }); updatePlan(); drawWaveform(); $('#bpm-confidence').textContent = 'Manual beat grid · choreography replanned.'; toast('Beat grid and performance plan updated.');
};
function showCharacters() {
  modal('CHARACTER LIBRARY', '');
  $('#dialog').classList.add('wide');
  mountCharacterLibrary({
    host: $('#dialog-body'), current: () => stage.characterId,
    select: async character => {
      if (recording?.state === 'recording') throw new Error('Stop recording before changing the character.');
      if (!await stage.loadCharacter(character.id)) return false;
      savePreference('character', character.id);
      $('#performer-name').textContent = character.name; $('#character-label').textContent = character.name;
      $('#character-status').textContent = `${stage.motionSource} · ${stage.actions.length} phrases`;
      const thumb = $<HTMLImageElement>('#character-thumb'); thumb.src = thumbnailUrl(`thumbs/${character.thumbnail ?? `${character.id}.png`}`); thumb.hidden = false;
      toast(`${character.name} is ready to dance.`); updatePlan(); return true;
    },
    import: () => { $<HTMLDialogElement>('#dialog').close(); $<HTMLInputElement>('#model-file').click(); },
    source: async url => { if (window.desktop) await window.desktop.openSource(url); else window.open(url, '_blank', 'noopener,noreferrer'); },
  });
}
for (const id of ['character-browse', 'cast-open', 'stage-cast']) $(`#${id}`).onclick = showCharacters;
setupDirectorTabs();

async function importCharacter(file: File, dance = false) {
  if (recording?.state === 'recording') return toast('Stop recording before changing the character.');
  if (file.size > 100 * 1024 * 1024) return toast('Use an embedded GLB or FBX under 100 MB.');
  try { await stage.ready.catch(() => {}); if (dance) { const count = await stage.importDance(file); $('#motion-name').textContent = `${count} imported dance clip${count === 1 ? '' : 's'}`; } else { if (!await stage.importModel(file)) return; $('#performer-name').textContent = file.name.replace(/\.[^.]+$/, ''); $('#character-label').textContent = file.name; $('#character-status').textContent = `${stage.motionSource} · ${stage.actions.length} phrases`; $('#character-thumb').setAttribute('hidden', ''); } updatePlan(); toast(dance ? 'Dance animation loaded.' : 'Character loaded.'); }
  catch (error) { toast(error instanceof Error ? error.message : 'Import failed.'); }
}
$('#model-import').onclick = () => $<HTMLInputElement>('#model-file').click(); $('#dance-import').onclick = () => $<HTMLInputElement>('#dance-file').click();
for (const kind of ['model', 'dance']) $<HTMLInputElement>(`#${kind}-file`).onchange = event => { const input = event.target as HTMLInputElement, file = input.files?.[0]; input.value = ''; if (file) void importCharacter(file, kind === 'dance'); };
let dragDepth = 0;
document.addEventListener('dragenter', event => { if (event.dataTransfer?.types.includes('Files')) { event.preventDefault(); dragDepth++; $('#drop-overlay').classList.add('visible'); } });
document.addEventListener('dragover', event => event.preventDefault());
document.addEventListener('dragleave', event => { event.preventDefault(); dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) $('#drop-overlay').classList.remove('visible'); });
document.addEventListener('drop', event => { event.preventDefault(); dragDepth = 0; $('#drop-overlay').classList.remove('visible'); const file = event.dataTransfer?.files[0]; if (file) { if (/\.(glb|fbx)$/i.test(file.name)) void importCharacter(file); else void importAudio(file); } });
function immersive() { if (stage.overlayMode) return; $('#stage-shell').classList.toggle('immersive'); savePreference('immersive', $('#stage-shell').classList.contains('immersive')); stage.resize(); }
$('#fullscreen').onclick = immersive; $('#exit-immersive').onclick = immersive;
document.addEventListener('keydown', event => { if (/INPUT|SELECT|TEXTAREA|BUTTON/.test((event.target as HTMLElement).tagName) || $<HTMLDialogElement>('#dialog').open || !$('#loading').classList.contains('hidden')) return; if (event.code === 'Space') { event.preventDefault(); if (recording?.state !== 'recording') void togglePlay(); } if (event.code === 'KeyF' && recording?.state !== 'recording') immersive(); if (event.code === 'Escape' && $('#stage-shell').classList.contains('immersive')) immersive(); });
$('#dialog-close').onclick = () => $<HTMLDialogElement>('#dialog').close();
$('#guide-open').onclick = () => modal('THE PROCESS', `<h2>A little foresight.<br>A lot of feeling.</h2><ol class="guide-list"><li><strong>Bring the music.</strong><p>Import an MP3, WAV, M4A, FLAC or OGG, up to 20 minutes. The reference track is available locally after downloading.</p></li><li><strong>Let the director listen.</strong><p>The whole song is analyzed for energy, spectral changes, tempo and beat alignment. Every 16-beat phrase gets a dance and camera plan. Upcoming transitions begin gathering energy before they arrive.</p></li><li><strong>Make it yours.</strong><p>Choose a palette, isolate layers, tune the energy and bloom. Correct BPM and beat offset for difficult tracks. Import animated GLB/FBX characters or matching Mixamo dance rigs.</p></li><li><strong>Capture the performance.</strong><p>Export records the GPU canvas and audio together in real time to WebM. UI overlays stay out of the video. Keep the app visible during capture.</p></li></ol><p class="small-note">${defaultCharacter.name} is the default character. Your selected performer and controls are saved automatically. Fifty mocap takes cover waves, locking, tutting, running man, kick steps, uprock, turns and Latin footwork. The director matches entry poses and movement speeds, blends compatible upper-body and footwork patterns, and sequences anticipation, suspension and release. Quiet music slows the movement. Deterministic foot planting and delayed joint accents add weight and follow-through. Automatic matching requires compatible humanoid bones. Section labels are musical estimates, not stem separation or semantic AI.</p>`);
$('#gpu-details').onclick = async () => { modal('RENDER DIAGNOSTICS', '<h2>Your render engine</h2><pre id="gpu-output"></pre>'); const info = window.desktop ? await window.desktop.gpu() : undefined; $('#gpu-output').textContent = `${stage.rendererName}\n\nCanvas: ${stage.renderer.domElement.width} × ${stage.renderer.domElement.height}\nFPS: ${stage.fps}\nAnimation phrases: ${stage.actions.length}\n\n${info ? JSON.stringify(info, null, 2) : 'Browser preview. Launch the desktop app for the explicit D3D11 configuration.'}`; };

$('#export-open').onclick = () => {
  if (recording?.state === 'recording') { stopRecording(); return; }
  if (!analysis) return toast('Import a track before exporting.');
  modal('CAPTURE PERFORMANCE', `<h2>Take the stage with you.</h2><p>Record the full performance from the beginning, with audio, to a WebM video. Capture runs in real time at the current canvas size.</p><div class="export-spec"><span>CANVAS <strong>${stage.renderer.domElement.width} × ${stage.renderer.domElement.height}</strong></span><span>DURATION <strong>${timeLabel(analysis.duration)}</strong></span><span>FORMAT <strong>WebM / 60 fps target</strong></span></div><p class="small-note">Keep this window visible and sized consistently while recording. Export uses the current volume setting. Capture stops at the end of the track, or when you click Stop recording.</p><button id="record-start" class="button primary">${icon('record', 15)} Start recording</button>`);
  $('#record-start').onclick = () => { void startRecording(); };
};
async function startRecording() {
  try {
    await stage.ready; if (!audio.buffer) return;
    const mime = ['video/webm;codecs=vp9,opus', 'video/webm;codecs=vp8,opus', 'video/webm'].find(type => MediaRecorder.isTypeSupported(type));
    if (!mime) throw new Error('WebM recording is not supported by this renderer.');
    audio.pause(); await audio.seek(0); recordChunks = [];
    const stream = stage.renderer.domElement.captureStream(60); for (const track of audio.recording.stream.getAudioTracks()) stream.addTrack(track);
    recording = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 16_000_000, audioBitsPerSecond: 192_000 });
    recording.ondataavailable = event => { if (event.data.size) recordChunks.push(event.data); };
    recording.onerror = () => { toast('Recording failed. Try Balanced quality.'); stopRecording(); };
    recording.onstop = async () => {
      stream.getVideoTracks().forEach(track => track.stop()); lockTransport(false); $('#export-open').innerHTML = `${icon('record', 15)} Export video`; $('#export-open').classList.remove('recording');
      const blob = new Blob(recordChunks, { type: mime }); recordChunks = [];
      if (!blob.size) return;
      try { if (window.desktop) { const saved = await window.desktop.saveVideo(new Uint8Array(await blob.arrayBuffer())); toast(saved ? 'Performance saved.' : 'Save canceled.'); } else { download(blob, 'Afterglow-performance.webm'); toast('Performance exported.'); } } catch (error) { toast(`Could not save video: ${error instanceof Error ? error.message : error}`); }
    };
    lockTransport(true); recordingStart = performance.now(); recording.start(1000); await audio.play(); syncPlay(); $<HTMLDialogElement>('#dialog').close(); $('#export-open').classList.add('recording');
  } catch (error) { toast(error instanceof Error ? error.message : 'Could not record.'); if (recording?.state === 'recording') stopRecording(); else lockTransport(!analysis); }
}
function stopRecording() { if (recording?.state === 'recording') { audio.pause(); syncPlay(); recording.stop(); } }
function download(blob: Blob, name: string) { const url = URL.createObjectURL(blob), a = document.createElement('a'); a.href = url; a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(url), 30000); }

setupOverlay(stage, { recording: () => recording?.state === 'recording', togglePlay: () => { void togglePlay(); }, toast });
persistControls(['#intensity', '#model-lighting', '#bloom', '#effects', '#environment', '#color-mode', '#color-pace', '#camera', '#quality', '#lookahead', '#dance-pace', '#dance-style', '#backup-dancers', '#backup-stagger', '#fluidity', '#complexity', '#joint-sync', '#reduce-motion', '[data-layer]', '#volume', '#demo-track']);
const savedPalette = readPreference('palette');
if (typeof savedPalette === 'string' && savedPalette in palettes) document.querySelector<HTMLButtonElement>(`[data-palette="${savedPalette}"]`)?.click();
if (readPreference('loop') === true) $('#loop').click();
if (readPreference('immersive') === true) immersive();
window.desktop?.onControllerCommand(request => {
  if (request.action === 'volume') {
    const volume = $<HTMLInputElement>('#volume'); volume.value = String(Math.max(0, Math.min(100, request.value ?? 0))); volume.dispatchEvent(new Event('input')); return;
  }
  if (!analysis || recording?.state === 'recording' || $<HTMLButtonElement>('#play').disabled) return;
  if (request.action === 'toggle') void togglePlay();
  if (request.action === 'seek') void audio.seek(request.value ?? 0);
  if (request.action === 'loop') $('#loop').click();
});
const publishDuet = duetSource(stage, audio, () => analysis, () => { void togglePlay(); }, () => ({
  title: loadedName || 'No track loaded', volume: Number($<HTMLInputElement>('#volume').value), loop,
  locked: recording?.state === 'recording' || $<HTMLButtonElement>('#play').disabled, loaded: !!analysis,
}));
const bootTime = performance.now();
function animate() {
  requestAnimationFrame(animate);
  const time = analysis ? audio.time : (performance.now() - bootTime) / 1000;
  const frame = analysis ? sampleAt(analysis, time, stage.settings.lookahead) : undefined;
  if (frame?.phrase) stage.previousMove = analysis.phrases[Math.max(0, frame.phrase.index - 1)].move;
  stage.render(time, frame);
  publishDuet(time);
  const show = stage.spectacle.state;
  setText('#stage-scene', `${show.name.toUpperCase()} / ${stage.settings.palette.toUpperCase()}`);
  const effectNames: Record<string, string> = { burst: 'Starburst', fan: 'Light fan', floor: 'Floor echo', comet: 'Comet cascade', riser: 'Gathering light' };
  setText('#show-live', show.active.length ? [...new Set(show.active.map(event => effectNames[event.type]))].join(' · ') : show.next ? `${effectNames[show.next.type]} in ${(show.next.time - time).toFixed(1)}s` : 'Light sweeps, starbursts and floor echoes, scored to your track.');
  setText('#fps', `${stage.fps || '—'} FPS`);
  setText('#backup-status', backupStatus());
  if (analysis && frame) {
    setText('#dance-live', `${stage.danceState.move} · ${stage.danceState.pace <= .5 ? 'HALF-TIME' : 'FULL GROOVE'}`); setText('#current-time', timeLabel(time)); $<HTMLInputElement>('#seek').value = String(time); $('#playhead').style.left = `${time / analysis.duration * 100}%`;
    setText('#frame-section', `${frame.section?.kind.toUpperCase()} / ${stage.danceState.combo.toUpperCase()}`);
    setText('#motion-name', stage.danceState.move); setText('#combo-name', stage.danceState.combo); setText('#combo-next', `Then ${stage.danceState.next}`);
    $('#tension-fill').style.width = `${Math.max(stage.danceState.tension, stage.danceState.release) * 100}%`;
    $('#choreo-live').classList.toggle('release', stage.danceState.release > .5); setText('#combo-phase', stage.danceState.release > .5 ? 'RELEASE' : stage.danceState.gap ? 'FREEZE' : stage.danceState.role === 'surge' ? 'SURGE' : stage.danceState.tension > .15 ? 'BUILDING' : stage.danceState.vocal > .6 ? 'WITH THE VOCAL' : stage.danceState.blended ? 'IN FLOW' : 'ON THE BEAT');
    setText('#next-cue', frame.nextCue?.label || 'Final movement'); setText('#cue-countdown', frame.nextCue ? `In ${(frame.nextCue.time - time).toFixed(1)}s · prepared ahead` : 'Let the last note linger.');
    document.querySelectorAll('.beat-dots i').forEach((el, i) => el.classList.toggle('active', audio.playing && ((Math.floor(frame.beatPosition) % 4) + 4) % 4 === i));
  }
  if (recording?.state === 'recording') setText('#export-open', `● Stop recording · ${timeLabel((performance.now() - recordingStart) / 1000)}`);
}
animate();
// Local diagnostics used by the automated desktop smoke test.
window.__afterglow = { stage, audio, getAnalysis: () => analysis, loadTrack, sampleAt, startRecording, stopRecording, getRecording: () => recording?.state, getTrackName: () => loadedName };
