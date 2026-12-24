import './ui.css';
import './stage.css';
import './settings.css';
import { persistControls, readPreference, savePreference, savedCharacter } from './preferences';
import { FrameClock, Stillness } from './frame-clock';
import { mountCharacterLibrary } from './character-library';
import { mountControls } from './controls';
import { icon } from './icons';
import { cap, fill, partColors, sectionColors, Settings, type Pane } from './settings-view';
import { Stage, palettes } from './stage';
import { AudioEngine } from './audio';
import { plan, sampleAt } from './analysis.mjs';
import { characters, defaultCharacter, thumbnailUrl } from './characters';
import { demoTracks } from './demos';
import { setupMusicLibrary, split } from './music-library';
import { framing } from './portrait';
import { worlds } from './show.mjs';
import { setupDancerWindow, showContent, type ControllerCommand, type DesktopBridge, type SecondDancer, type TransportInfo, type WindowMode } from './overlay';
import { duetSource } from './duet';
import { LiveInput, systemSource, type LiveSource } from './live-input';
import { portable } from './live.mjs';
import { danceStyles, styleShelves } from './styles.mjs';
import { moveCatalog } from './moves.mjs';
import { momentCatalog } from './moments.mjs';

declare global {
  interface Window { desktop?: DesktopBridge; __afterglow: Record<string, unknown> }
}
const timeLabel = (seconds: number) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
const initialCharacter = characters.find(c => c.id === savedCharacter(characters.map(c => c.id), defaultCharacter.id))!;

// This window is the stage and nothing else. The floating controls and the settings have windows of their own.
document.querySelector('#app')!.innerHTML = `<h1 class="sr-only">Afterglow</h1><main class="stage-shell" id="stage-shell"><div id="stage"></div><div id="drop-overlay"><strong>Drop it here</strong><span>A song to dance to, or a character to dance</span></div></main>
<input id="audio-file" type="file" accept="audio/*,.mp3,.wav,.flac,.m4a,.ogg" hidden/><input id="model-file" type="file" accept=".glb,.fbx" hidden/><input id="dance-file" type="file" accept=".fbx,.glb" hidden/><div id="toast" class="sr-only" role="status"></div>`;
const settings = new Settings();
const $ = <T extends HTMLElement = HTMLElement>(selector: string) => (settings.root.querySelector<T>(selector) ?? document.querySelector<T>(selector))!;
const all = <T extends HTMLElement = HTMLElement>(selector: string) => settings.root.querySelectorAll<T>(selector);

let stage: Stage;
try { stage = new Stage($('#stage'), initialCharacter.id); } catch (error) { $('#stage').innerHTML = '<div class="stage-error">WebGL 2 could not start. Turn on hardware acceleration and restart Afterglow.</div>'; throw error; }
const audio = new AudioEngine();
const stillness = new Stillness();
let analysis: any, loadingId = 0, worker: Worker | undefined, loop = false;
let recording: MediaRecorder | undefined, recordChunks: Blob[] = [], recordingStart = 0;
let loadedName = '', pendingName = '', importBusy = false, trackKey = '';
let preferenceErrorShown = false;
document.addEventListener('preference-save-error', () => { if (!preferenceErrorShown) { preferenceErrorShown = true; toast('Settings could not be saved. Check available disk space.'); } });
let notice: TransportInfo['notice'], loadingNow: TransportInfo['loading'];
/** Say something once: the floating controls show it, and so do the settings when they are open. */
const toast = (message: string) => { notice = { id: (notice?.id ?? 0) + 1, text: message }; $('#toast').textContent = message; settings.toast(message); };
const textNodes = new Map<string, HTMLElement>();
const setText = (id: string, value: string) => { let el = textNodes.get(id); if (!el) { el = $(id); textNodes.set(id, el); } if (el.textContent !== value) el.textContent = value; };
// A move and its mirror image are one move.
const performerNote = () => { const moves = stage.director?.profiles.filter(p => p.mirrorOf === undefined).length ?? stage.actions.length; return `${stage.motionSource}${stage.motionSource ? ' · ' : ''}${moves} ${moves === 1 ? 'move' : 'moves'}`; };
const syncPlay = () => { $('#play').innerHTML = icon(audio.playing ? 'pause' : 'play', 20); $('#play').setAttribute('aria-label', audio.playing ? 'Pause' : 'Play'); };
stage.ready.then(() => { $('#character-status').textContent = performerNote(); $('#engine-label').textContent = /swiftshader|llvmpipe|software/i.test(stage.rendererName) ? 'Drawing without a graphics card' : 'Drawing on your graphics card'; if (analysis) updatePlan(); }).catch(error => { toast(stage.modelError); console.error(error); });

function progress(value: number, message: string) { loadingNow = { title: split('', pendingName).name, message, value }; $('#progress').style.width = `${value * 100}%`; $('#loading-message').textContent = message; }
function lockTransport(locked: boolean) { for (const id of ['play', 'restart', 'seek', 'bpm', 'offset', 'apply-timing']) $<HTMLButtonElement>(`#${id}`).disabled = locked; }
async function loadTrack(bytes: ArrayBuffer, name: string) {
  if (recording?.state === 'recording') { toast('Stop recording before changing the song.'); return false; }
  if (liveMode || liveConnecting) stopLive();
  const id = ++loadingId; worker?.terminate(); audio.pause(); syncPlay(); lockTransport(true);
  pendingName = name; $('#loading').classList.remove('hidden'); progress(.03, 'Opening the song…');
  try {
    const digest = await crypto.subtle.digest('SHA-256', bytes);
    const decoded = await audio.decode(bytes);
    const key = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join(''); if (id !== loadingId) return false;
    progress(.12, 'Listening from start to finish…');
    const result: any = await new Promise((resolve, reject) => {
      worker = new Worker(new URL('./analysis.worker.ts', import.meta.url), { type: 'module' });
      worker.onmessage = event => { if (event.data.error) reject(new Error(event.data.error)); else if (event.data.result) resolve(event.data.result); else progress(.12 + event.data.progress * .86, event.data.progress > .8 ? 'Choreographing the show…' : 'Listening from start to finish…'); };
      worker.onerror = () => reject(new Error('That song could not be read. Try a shorter one.'));
      worker.postMessage({ samples: decoded.samples, sampleRate: decoded.sampleRate }, [decoded.samples.buffer]);
    });
    if (id !== loadingId) return false;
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
    $<HTMLInputElement>('#seek').value = '0';
    showTrack(restoredTiming ? 'Your own timing, saved with this song.' : tempoNote());
    return true;
  } catch (error) { if (id === loadingId) { toast(error instanceof Error ? error.message : 'That file could not be opened.'); lockTransport(!analysis); worker?.terminate(); worker = undefined; } return false; }
  finally { if (id === loadingId) { $('#loading').classList.add('hidden'); loadingNow = undefined; } }
}
const tempoNote = () => analysis.silent ? 'This file is silent, so there is no beat to find.' : analysis.confidence > .6 ? 'Measured from the song.' : 'A best guess. If the dance feels half or double speed, set it here.';
/** The loaded track's details, timeline and unlocked transport. */
const count = (n: number, thing: string) => `${n} ${thing}${n === 1 ? '' : 's'}`;
function showTrack(note: string) {
  const song = split('', loadedName); $('#track-name').textContent = song.name; $('#track-subtitle').textContent = `${song.artist ? `${song.artist} · ` : ''}${timeLabel(analysis.duration)} · ${Math.round(analysis.bpm)} BPM · ${count(analysis.cues.filter((cue: any) => cue.type === 'impact').length, 'drop')}`;
  $<HTMLInputElement>('#seek').max = String(analysis.duration);
  $<HTMLInputElement>('#bpm').value = String(analysis.bpm); $<HTMLInputElement>('#offset').value = analysis.offset.toFixed(2);
  $('#bpm-confidence').textContent = note;
  timeRuler(analysis.duration);
  const take = readPreference(`take.${trackKey}`); setTake(typeof take === 'number' && Number.isInteger(take) && take >= 0 ? take : 0, false);
  $('#timeline-empty').classList.add('hidden'); updatePlan(); drawWaveform(); lockTransport(false); recordFacts();
}
function timeRuler(duration: number) { setText('#total-time', timeLabel(duration)); }
const html = new Map<string, string>();
/** Live replans several times a second and most strips come out the same. */
const setHtml = (id: string, value: string) => { if (html.get(id) !== value) { html.set(id, value); $(id).innerHTML = value; } };
function updatePlan() {
  if (!analysis) return;
  const routine = stage.planChoreography(analysis), at = (time: number) => (time / analysis.duration * 100).toFixed(3);
  // Live input plans from where it started listening; the strips keep time with the waveform.
  const lead = (start: number) => start > analysis.duration * .002 ? `<i class="strip-gap" style="width:${at(start)}%"></i>` : '';
  setHtml('#section-strip', lead(analysis.sections[0]?.start ?? 0) + analysis.sections.map((section: any) => `<button style="width:${at(section.end - section.start)}%;--section-color:${sectionColors[section.kind]}" data-time="${section.start}" title="${cap(section.kind)} at ${timeLabel(section.start)}"><span${section.kind.length > 5 ? ' class="long"' : ''}>${cap(section.kind)}</span></button>`).join(''));
  $('#plan-status').textContent = count(routine.length, 'move');
  const impacts = analysis.cues.filter((cue: any) => cue.type === 'impact');
  setHtml('#drop-markers', impacts.map((cue: any, i: number) => `<i class="${analysis.drops?.[i]?.manual ? 'manual' : ''}${analysis.live && !analysis.drops?.[i]?.confirmed ? ' pending' : ''}" style="left:${at(cue.time)}%" title="Drop ${i + 1} at ${timeLabel(cue.time)}"><span>${i + 1}</span></i>`).join(''));
  setHtml('#routine-strip', lead(routine[0]?.start ?? 0) + routine.map((segment: any) => `<i class="routine-${segment.role}" style="width:${at(segment.end - segment.start)}%" data-time="${segment.start}" title="${segment.label} · ${segment.flavorLabel ?? segment.actName}"></i>`).join(''));
  drawMoments();
}
/** The effects lane: up to three rows, so overlapping effects stay readable. */
function drawMoments() {
  countMoments();
  if (!analysis) return;
  const rows: number[] = [];
  setHtml('#moment-strip', stage.spectacle.plan.moments.filter((m: any) => stage.settings.moments[m.type] !== false).map((m: any) => {
    let row = rows.findIndex(end => end <= m.time + .01); if (row < 0) row = rows.length < 3 ? rows.length : rows.indexOf(Math.min(...rows));
    rows[row] = m.time + m.duration;
    const kind = momentCatalog.find(c => c.id === m.type)!;
    return `<i style="left:${(m.time / analysis.duration * 100).toFixed(3)}%;width:${(m.duration / analysis.duration * 100).toFixed(3)}%;top:${row * 6}px;--part:${partColors[kind.part]}" data-time="${m.time}" title="${kind.label} at ${timeLabel(m.time)}"></i>`;
  }).join(''));
}
/** How often each effect plays in this song, beside its switch. */
function countMoments() {
  const planned: any[] = analysis ? stage.spectacle.plan.moments : [];
  for (const { id, label } of momentCatalog) {
    const count = planned.filter(m => m.type === id).length, el = $(`[data-count="${id}"]`);
    el.textContent = count ? `${count}×` : ''; el.title = count ? `${label}: ${count} ${count === 1 ? 'time' : 'times'} in this song` : '';
  }
}
$('.lanes').addEventListener('click', event => {
  const mark = (event.target as HTMLElement).closest<HTMLElement>('[data-time]');
  if (mark && recording?.state !== 'recording' && !liveMode) void audio.seek(Number(mark.dataset.time));
});
function drawWaveform() {
  const canvas = $<HTMLCanvasElement>('#waveform'), rect = canvas.getBoundingClientRect(); if (!rect.width) return;
  const ctx = canvas.getContext('2d')!, ratio = canvas.ownerDocument.defaultView?.devicePixelRatio ?? 1; canvas.width = rect.width * ratio; canvas.height = rect.height * ratio; ctx.scale(ratio, ratio);
  if (!analysis) return;
  const width = rect.width, height = rect.height;
  // Live: the song heard so far, on a timeline that runs on to the planned horizon.
  const heard = liveMode ? Math.min(1, live.analyzer.time / analysis.duration) : 1, wave = liveMode ? live.analyzer.waveform(1000) : analysis.waveform;
  // Measured builds along the top edge, lead-line presence along the bottom.
  ctx.globalAlpha = .75; ctx.fillStyle = '#c3a5ef';
  for (const build of analysis.builds ?? []) ctx.fillRect(build.start / analysis.duration * width, 0, (build.end - build.start) / analysis.duration * width, 2);
  ctx.fillStyle = '#f0a869';
  for (const vocal of analysis.vocals ?? []) ctx.fillRect(vocal.start / analysis.duration * width, height - 2, (vocal.end - vocal.start) / analysis.duration * width, 2);
  const bars = Math.floor(width / 3);
  for (let i = 0; i < bars; i++) {
    const pointTime = i / bars * analysis.duration, section = analysis.sections.find((s: any) => pointTime >= s.start && pointTime < s.end);
    ctx.fillStyle = sectionColors[section?.kind] || '#75859e';
    if (i / bars > heard) break;
    const size = Math.max(2, Math.pow(wave[Math.min(wave.length - 1, Math.floor(i / bars / heard * wave.length))], .7) * (height - 12)); ctx.globalAlpha = .72; ctx.fillRect(i * 3, (height - size) / 2, 1.5, size);
  }
}
settings.onShow = pane => { if (pane === 'music') drawWaveform(); if (pane === 'record') recordFacts(); };
function cancelLoad() { if (!loadingNow) return; loadingId++; worker?.terminate(); worker = undefined; loadingNow = undefined; $('#loading').classList.add('hidden'); lockTransport(!analysis); }
$('#cancel-load').onclick = cancelLoad;
$('#import').onclick = () => { if (recording?.state === 'recording') return toast('Stop recording before changing the song.'); $<HTMLInputElement>('#audio-file').click(); };
$<HTMLInputElement>('#audio-file').onchange = async event => { const input = event.target as HTMLInputElement, file = input.files?.[0]; input.value = ''; if (file) await importAudio(file); };
async function importAudio(file: File) { if (file.size > 250 * 1024 * 1024) return toast('Choose a song under 250 MB.'); if (await loadTrack(await file.arrayBuffer(), file.name.replace(/\.[^.]+$/, ''))) { songs.mark('', false); await audio.play(); syncPlay(); } }
/** Load a song from the list. Picking one there, or stepping to it, plays it straight away. */
async function loadSong(id: string, playNow = false) {
  if (importBusy || recording?.state === 'recording') return; importBusy = true;
  try {
    let loaded = false;
    if (id.startsWith('local:')) {
      if (!window.desktop?.readMusic) throw new Error('The music folder needs the desktop app.');
      const track = await window.desktop.readMusic(id.slice(6)); loaded = await loadTrack(new Uint8Array(track.bytes).buffer, track.name);
    } else {
      const demo = demoTracks.find(track => track.id === id) ?? demoTracks[0], response = await fetch(`./audio/${demo?.id}.m4a`);
      if (!demo || !response.ok) throw new Error('That song is missing. Add one of your own to carry on.');
      loaded = await loadTrack(await response.arrayBuffer(), demo.name);
    }
    if (!loaded) return;
    songs.mark(id, false); savePreference('studio.demo-track', id);
    if (playNow) { await audio.play(); syncPlay(); }
  }
  catch (error) { toast(error instanceof Error ? error.message : 'That song could not be loaded.'); }
  finally { importBusy = false; }
}
const songs = setupMusicLibrary(settings.root, { toast, play: id => { void loadSong(id, true); } });
function stepSong(by: number) {
  if (by < 0 && !liveMode && analysis && audio.time > 3) return void audio.seek(0);
  const last = readPreference('studio.demo-track'), id = songs.step(by, typeof last === 'string' ? last : ''); if (id) void loadSong(id, true);
}

// Live input: dance to whatever is playing now (system audio or an input),
// planned a few bars ahead instead of from the whole song. Loading a track
// leaves live mode; stopping live mode returns to the loaded track.
const live = new LiveInput();
let liveConnecting = false, liveRequest = 0;
let liveMode = false, fileAnalysis: any, liveSources: LiveSource[] = [], livePlanned = -1, lastLivePlan = 0, lastLiveDraw = 0;
async function listLiveSources() {
  liveSources = await LiveInput.sources();
  const select = $<HTMLSelectElement>('#live-source'), previous = select.value || systemSource;
  select.replaceChildren(...(liveSources.length ? liveSources.map(source => new Option(source.label, source.id)) : [new Option('Nothing to listen to', '')]));
  if (liveSources.some(source => source.id === previous)) select.value = previous;
}
function syncLive() {
  const toggle = $<HTMLInputElement>('#live-toggle'); toggle.checked = liveMode || liveConnecting; toggle.disabled = liveConnecting;
  $<HTMLSelectElement>('#live-source').disabled = liveConnecting;
  $('#live-tools').hidden = !liveMode; settings.root.toggleAttribute('data-live', liveMode);
  $<HTMLInputElement>('#volume').disabled = liveMode; recordFacts();
}
/** `stream` is for the automated desktop check: any audio stream, in place of a chosen source. */
async function goLive(stream?: MediaStream) {
  if (recording?.state === 'recording') return toast('Stop recording first.');
  if (liveConnecting) return;
  const request = ++liveRequest;
  if (!liveSources.length && !stream) await listLiveSources();
  if (request !== liveRequest) return;
  const source = stream ? { id: 'stream', label: 'Test signal' } : liveSources.find(s => s.id === $<HTMLSelectElement>('#live-source').value) ?? liveSources[0];
  if (!source) return (syncLive(), toast('Nothing to listen to. Connect a microphone, or use the desktop app to follow this computer.'));
  liveConnecting = true; syncLive();
  try { if (stream) await live.attach(stream, source.label); else await live.start(source); }
  catch (error) {
    if (request !== liveRequest) return;
    liveConnecting = false;
    if (liveMode) stopLive(); else syncLive();
    return toast(error instanceof DOMException && error.name === 'NotAllowedError' ? 'Afterglow was not allowed to listen. Turn it on again to retry.' : error instanceof Error ? error.message : 'Listening could not start.');
  }
  if (request !== liveRequest) return;
  liveConnecting = false;
  audio.pause(); syncPlay();
  if (!liveMode) fileAnalysis = analysis;
  liveMode = true; analysis = live.analyzer.data; livePlanned = -1; lockTransport(true); setTake(0, false);
  if (!stream) savePreference('liveSource', source.id);
  if (source.id !== systemSource && !stream) void listLiveSources().then(() => { $<HTMLSelectElement>('#live-source').value = source.id; });
  $('#timeline-empty').classList.add('hidden'); songs.mark('', false);
  setText('#track-name', liveTitle()); setText('#bpm-confidence', 'Found within a few seconds of music.');
  syncLive();
}
function stopLive(message?: string) {
  liveRequest++; liveConnecting = false; live.stop();
  if (!liveMode) { syncLive(); return; }
  liveMode = false; analysis = fileAnalysis; fileAnalysis = undefined;
  if (analysis) showTrack(tempoNote());
  else {
    stage.planChoreography(undefined); lockTransport(true);
    for (const id of ['#section-strip', '#routine-strip', '#moment-strip', '#drop-markers']) setHtml(id, '');
    countMoments(); syncTake();
    $('#timeline-empty').classList.remove('hidden'); drawWaveform();
    setText('#track-name', 'Nothing playing yet'); setText('#track-subtitle', 'Choose a song below, or start one in any player.'); setText('#plan-status', 'No song yet');
  }
  syncLive(); if (message) toast(message);
}
live.onStop = reason => stopLive(reason);
const toggleLive = () => { if (liveMode) stopLive(); else void goLive(); };
const liveTitle = () => live.label === 'This computer' || !live.label ? 'Listening to this computer' : `Listening to ${live.label}`;
$('#live-toggle').onchange = toggleLive;
$('#live-source').onchange = () => { if (liveMode) void goLive(); };
navigator.mediaDevices?.addEventListener?.('devicechange', () => { void listLiveSources(); });
// Start desktop loopback once, never a saved microphone. Browser use stays opt-in.
void listLiveSources().then(() => {
  if (window.desktop && liveRequest === 0 && !importBusy && loadingId === 0) {
    $<HTMLSelectElement>('#live-source').value = systemSource; void goLive();
  }
});
window.addEventListener('pagehide', () => live.stop());
function markLiveDrop(undo = false) {
  if (!liveMode) return;
  const a = live.analyzer, count = undo ? a.unmarkDrop() : a.markDrop(live.time(sync.delay));
  toast(!a.clock ? 'Still finding the beat. Try again in a moment.' : undo ? 'Last drop removed.' : `Drop ${count} marked.`);
}
function newLiveSong() { if (!liveMode) return; live.analyzer.reset(); toast('New song.'); }
$('#live-mark').onclick = () => markLiveDrop(); $('#live-unmark').onclick = () => markLiveDrop(true); $('#live-song').onclick = newLiveSong;
/** Replan when the live score changes (a drop, a build, a new phrase), at most
 * a few times a second unless something urgent arrived. */
const liveTempo = () => live.analyzer.clock ? `${Math.round(60 / live.analyzer.clock.period)} BPM` : 'Finding the beat';
function liveFrame(time: number) {
  const a = live.analyzer; a.refresh();
  const now = performance.now();
  if (a.version !== livePlanned && (a.urgent || now - lastLivePlan > 400)) {
    a.snapshot(time); livePlanned = a.version; lastLivePlan = now; updatePlan(); drawWaveform(); lastLiveDraw = now;
  } else if (now - lastLiveDraw > 1000) { drawWaveform(); lastLiveDraw = now; }
  if (now - lastUi < 100) return;
  setText('#track-subtitle', a.listening ? `${timeLabel(a.time)} · ${liveTempo()} · ${a.dropCount ? count(a.dropCount, 'drop') : 'no drop yet'}` : 'Waiting for sound. Start a song in any player.');
  setText('#plan-status', !a.clock ? 'Listening' : a.build ? 'Building to a drop' : 'Following along');
  timeRuler(analysis.duration);
}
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
  toast(near ? `Drop at ${timeLabel(near.time)} removed.` : `Drop added at ${timeLabel(time)}.`);
}
$<HTMLInputElement>('#volume').oninput = event => { audio.gain.gain.setTargetAtTime(Number((event.target as HTMLInputElement).value) / 100, audio.context.currentTime, .015); };
$('#loop').onclick = () => { if (recording?.state === 'recording') return; loop = !loop; savePreference('loop', loop); $('#loop').setAttribute('aria-pressed', String(loop)); };
audio.onEnd = () => { if (recording?.state === 'recording') stopRecording(); else if (loop) void audio.play().then(syncPlay); syncPlay(); };
for (const key of ['intensity', 'bloom', 'effects'] as const) $<HTMLInputElement>(`#${key}`).oninput = event => { const value = Number((event.target as HTMLInputElement).value); stage.settings[key] = value / 100; $(`#${key}-value`).textContent = `${value}%`; };
all<HTMLButtonElement>('[data-palette]').forEach(button => button.onclick = () => {
  stage.setPalette(button.dataset.palette as keyof typeof palettes); savePreference('palette', button.dataset.palette);
  all('[data-palette]').forEach(el => { el.setAttribute('aria-pressed', String(el === button)); });
});
for (const key of ['camera', 'quality', 'environment', 'finish'] as const) $<HTMLSelectElement>(`#${key}`).onchange = event => { stage.settings[key] = (event.target as HTMLSelectElement).value; if (key === 'quality') stage.resize(); };
for (const [id, key] of [['finish-strength', 'finishStrength'], ['retro-pulse', 'retroPulse']] as const) $<HTMLInputElement>(`#${id}`).oninput = event => { const value = Number((event.target as HTMLInputElement).value); stage.settings[key] = value / 100; $(`#${id}-value`).textContent = `${value}%`; };
for (const [id, key] of [['finish-scan', 'finishScan'], ['finish-fringe', 'finishFringe'], ['finish-track', 'finishTrack'], ['finish-grain', 'finishGrain']] as const) $<HTMLInputElement>(`#${id}`).onchange = event => { stage.settings[key] = (event.target as HTMLInputElement).checked; };
$<HTMLSelectElement>('#retro-tempo').onchange = event => { stage.settings.retroTempo = (event.target as HTMLSelectElement).value; };
// Visual sync: positive values delay the picture, negative values advance it.
const sync = { delay: 0, compensate: true };
$<HTMLInputElement>('#visual-sync').oninput = event => { const value = Number((event.target as HTMLInputElement).value); sync.delay = value / 1000; $('#visual-sync-value').textContent = `${value > 0 ? '+' : ''}${value} ms`; };
$<HTMLInputElement>('#latency-compensation').onchange = event => { sync.compensate = (event.target as HTMLInputElement).checked; };
$<HTMLSelectElement>('#color-mode').onchange = event => { stage.setColorMode((event.target as HTMLSelectElement).value); };
$<HTMLSelectElement>('#color-pace').onchange = event => { stage.setColorPace(Number((event.target as HTMLSelectElement).value)); };
$<HTMLSelectElement>('#lookahead').onchange = event => { stage.settings.lookahead = Number((event.target as HTMLSelectElement).value); };
$<HTMLSelectElement>('#dance-pace').onchange = event => { stage.settings.dancePace = (event.target as HTMLSelectElement).value; updatePlan(); };
$<HTMLSelectElement>('#frame-rate').onchange = event => { stage.settings.frameRate = (event.target as HTMLSelectElement).value; };
// The cards write to the hidden select, which stays the one stored control.
const styleCards = Array.from(all<HTMLButtonElement>('[data-style]'));
const styleSelect = $<HTMLSelectElement>('#dance-style');
styleSelect.onchange = () => {
  stage.settings.danceStyle = styleSelect.value;
  for (const card of styleCards) card.setAttribute('aria-pressed', String(card.dataset.style === styleSelect.value));
  listMoves(); updatePlan();
};
/** What the chosen style dances: its own moves, then the ones it borrows. Showcase lists every style. */
const moveLabels = new Map(moveCatalog.filter(move => move.mirrorOf === undefined).map(move => [move.id, move.label]));
let moveNames: HTMLElement[] = [], danced = '';
function listMoves() {
  const style = danceStyles[styleSelect.value], names = (ids: string[], borrowed = false) => ids.map(id => `<li${borrowed ? ' class="borrowed"' : ''}>${moveLabels.get(id)}</li>`).join('');
  const others = [...style.moves ?? []].filter(id => moveLabels.has(id) && !style.own!.includes(id));
  $('#style-moves-title').textContent = style.own ? `${style.label} moves` : 'Every move'; $('#style-moves-count').textContent = String(style.own ? style.own.length + others.length : moveLabels.size);
  $('#style-moves-list').innerHTML = style.own ? `<ul>${names(style.own)}${names(others, true)}</ul>` : styleShelves.flatMap(shelf => shelf.styles).map(id => `<h4>${danceStyles[id].label}</h4><ul>${names(danceStyles[id].own!)}</ul>`).join('');
  moveNames = Array.from($('#style-moves-list').querySelectorAll('li')); danced = '';
}
/** Light the move on stage, and the one layered over it. */
function lightMove(label: string) { danced = label; const now = label.split(' + '); for (const name of moveNames) name.toggleAttribute('data-dancing', now.includes(name.textContent!)); }
listMoves();
for (const card of styleCards) card.onclick = () => { styleSelect.value = card.dataset.style!; styleSelect.dispatchEvent(new Event('input')); styleSelect.dispatchEvent(new Event('change')); };
// Another take: the same song and style, choreographed again. Each song keeps the take you left it on.
function syncTake() {
  $('#take-label').textContent = `Take ${stage.settings.danceSeed + 1}`;
  $<HTMLButtonElement>('#take-back').disabled = !analysis || stage.settings.danceSeed === 0; $<HTMLButtonElement>('#take-next').disabled = !analysis;
}
function setTake(seed: number, replan = true) { stage.settings.danceSeed = seed; syncTake(); if (replan) updatePlan(); }
for (const [id, step] of [['take-back', -1], ['take-next', 1]] as const) $(`#${id}`).onclick = () => {
  if (!analysis || recording?.state === 'recording') return;
  setTake(Math.max(0, stage.settings.danceSeed + step));
  if (!liveMode) savePreference(`take.${trackKey}`, stage.settings.danceSeed);
};
// Effects: one switch each, and a preview that plays on stage right away, song or no song.
all<HTMLInputElement>('[data-moment]').forEach(input => input.onchange = () => {
  const { [input.dataset.moment!]: _, ...others } = stage.settings.moments;
  stage.settings.moments = input.checked ? others : { ...others, [input.dataset.moment!]: false }; drawMoments();
});
all<HTMLButtonElement>('[data-preview]').forEach(button => button.onclick = () => {
  if (recording?.state === 'recording') return toast('Stop recording first.');
  if (!stage.settings.effects) return toast('Turn Strength up to see it.');
  if (!stage.settings.layers.foreground) return toast('Turn on Foreground under Layers to see it.');
  stage.moments.preview(button.dataset.preview!);
});
$<HTMLSelectElement>('#backup-dancers').onchange = event => { stage.settings.backupDancers = (event.target as HTMLSelectElement).value; $('#backup-options').hidden = stage.settings.backupDancers === 'off'; };
$<HTMLInputElement>('#backup-stagger').onchange = event => { stage.settings.backupStagger = (event.target as HTMLInputElement).checked; };
$<HTMLSelectElement>('#backup-couples').onchange = event => { stage.settings.backupCouples = (event.target as HTMLSelectElement).value; };
$<HTMLInputElement>('#marshmallow-mode').onchange = event => { stage.settings.marshmallowMode = (event.target as HTMLInputElement).checked; };
const gagLines: Record<string, string> = { domino: 'Domino! They topple one by one and bounce back.', flip: 'Backflips down the line.', inflate: 'Somebody is puffing up… POP.', conga: 'Conga line around the lead.', tower: 'Marshmallow tower. It will not hold.', swap: 'Where did they go? Everyone pops up somewhere else.' };
function marshmallowStatus() {
  const c = stage.crewStatus;
  if (!stage.settings.marshmallowMode) return 'They drift in from the first drop, and misbehave after that.';
  if (c.state === 'loading') return 'The crew is on its way…';
  if (c.state === 'error') return 'The crew could not load. The lead keeps dancing.';
  if (c.state === 'off') return 'Install the marshmallow crew to use this mode.';
  if (!analysis) return `${c.count} marshmallows ready for the first drop.`;
  if (c.gag === 'team') return `Team routine · ${c.label}. Everyone's in, lead included.`;
  if (c.gag === 'workout') return `Group workout · ${c.label}, on the beat.`;
  if (c.gag === 'partners') return `Partner routine · ${c.label}.`;
  if (c.gag) return gagLines[c.gag] ?? 'Marshmallow chaos.';
  if (c.visible) return c.visible >= c.count ? `The whole crew is on stage.` : `${c.visible} of ${c.count} marshmallows on stage · the rest are in the wings.`;
  return c.entrance === undefined ? `${c.count} marshmallows waiting for a drop.` : `${c.count} marshmallows ready · enter at ${timeLabel(c.entrance)}.`;
}
function backupStatus() {
  const b = stage.backupStatus;
  if (b.state === 'off') return 'Two backups join at the third drop.';
  if (b.state === 'loading') return `${b.name} is getting ready…`;
  if (b.state === 'error') return 'Backups could not load. The lead keeps dancing.';
  if (!analysis) return `${b.name} backups ready for the third drop.`;
  if (b.entrance === undefined) return liveMode ? `${b.name} backups ready · ${b.drops} drop${b.drops === 1 ? '' : 's'} so far; they join at the third.` : `${b.name} backups ready · this track has ${b.drops} drop${b.drops === 1 ? '' : 's'}; they join at the third.`;
  if (liveMode && b.visible) return b.together > .5 ? 'Together · the whole crew dances in sync.' : `${b.name} backups · joined at the third drop.`;
  if (b.couple) return `Couples dance · ${b.couple} with the ${b.partner ? 'right' : 'left'} backup.`;
  if (b.finale > 0) return b.finale >= .96 ? 'High-five! The whole crew finishes together.' : 'Finale · coming together for a high-five.';
  if (b.together > .5) return 'Together · the whole crew dances in sync.';
  if (b.visible && stage.settings.backupCouples !== 'off' && b.couples === 'unavailable') return `${b.name} backups · install the group-move library for couples dances.`;
  return b.visible ? `${b.name} backups · group moves and a high-five finale.` : `${b.name} backups ready · enter at ${timeLabel(b.entrance)}.`;
}
for (const key of ['fluidity', 'complexity'] as const) $<HTMLInputElement>(`#${key}`).oninput = event => {
  const value = Number((event.target as HTMLInputElement).value); stage.settings[key] = value / 100; $(`#${key}-value`).textContent = `${value}%`;
};
$<HTMLInputElement>('#complexity').onchange = updatePlan;
$<HTMLInputElement>('#joint-sync').oninput = event => { const value = Number((event.target as HTMLInputElement).value); stage.settings.jointSync = value / 100; $('#joint-sync-value').textContent = `${value}%`; };
$<HTMLInputElement>('#model-lighting').oninput = event => { const value = Number((event.target as HTMLInputElement).value); stage.settings.modelLighting = value / 100; $('#model-lighting-value').textContent = `${value}%`; };
$<HTMLInputElement>('#reduce-motion').onchange = event => { stage.settings.motion = (event.target as HTMLInputElement).checked ? .12 : 1; };
all<HTMLInputElement>('[data-layer]').forEach(input => input.onchange = () => { stage.settings.layers[input.dataset.layer as keyof typeof stage.settings.layers] = input.checked; const on = Object.values(stage.settings.layers).filter(Boolean).length, total = Object.keys(stage.settings.layers).length; $('#layer-count').textContent = on === total ? 'All on' : `${on} of ${total} on`; });
$('#apply-timing').onclick = () => {
  if (!analysis) return; const bpm = Number($<HTMLInputElement>('#bpm').value), offset = Number($<HTMLInputElement>('#offset').value);
  if (!Number.isFinite(bpm) || bpm < 40 || bpm > 240 || !Number.isFinite(offset) || offset < 0 || offset >= 60 / bpm) return toast('Use 40 to 240 BPM, and a first beat within one beat of the start.');
  plan(analysis, bpm, offset); savePreference(`timing.${trackKey}`, { bpm, offset }); updatePlan(); drawWaveform(); $('#bpm-confidence').textContent = 'Your own timing, saved with this song.'; toast('Timing updated.');
};
async function chooseCharacter(id: string) {
  const character = characters.find(character => character.id === id);
  if (!character) throw new Error('That dancer is not installed.');
  if (recording?.state === 'recording') throw new Error('Stop recording before changing the dancer.');
  if (!await stage.loadCharacter(id)) return false;
  savePreference('character', id);
  showPerformer(character.name, thumbnailUrl(`thumbs/${character.thumbnail ?? `${id}.png`}`)); updatePlan(); return true;
}
let performer: { name: string; thumb: string; crop?: string } = { name: initialCharacter.name, thumb: '' };
function showPerformer(name: string, thumb = '') {
  const next = performer = { name, thumb }; $('#performer-name').textContent = name; $('#character-status').textContent = performerNote();
  const image = $<HTMLImageElement>('#character-thumb'); image.hidden = !thumb; if (thumb) image.src = thumb;
  if (thumb) void framing(thumb).then(({ head: crop }) => { if (performer !== next) return; performer = { ...next, crop }; image.style.setProperty('object-view-box', crop ?? 'none'); });
  gallery?.refresh();
}
let gallery: ReturnType<typeof mountCharacterLibrary> | undefined;
gallery = mountCharacterLibrary({
  host: $('#cast'), current: () => stage.characterId, select: character => chooseCharacter(character.id),
  source: async url => { if (window.desktop) await window.desktop.openSource(url); else window.open(url, '_blank', 'noopener,noreferrer'); },
});
showPerformer(initialCharacter.name, thumbnailUrl(`thumbs/${initialCharacter.thumbnail ?? `${initialCharacter.id}.png`}`)); $('#character-status').textContent = 'Getting into costume';

async function importCharacter(file: File, dance = false) {
  if (recording?.state === 'recording') return toast('Stop recording before changing the dancer.');
  if (file.size > 100 * 1024 * 1024) return toast('Choose a GLB or FBX under 100 MB.');
  try { await stage.ready.catch(() => {}); if (dance) toast(`${count(await stage.importDance(file), 'dance')} ready.`); else { if (!await stage.importModel(file)) return; showPerformer(file.name.replace(/\.[^.]+$/, '')); } updatePlan(); }
  catch (error) { toast(error instanceof Error ? error.message : 'That file could not be opened.'); }
}
$('#model-import').onclick = () => $<HTMLInputElement>('#model-file').click(); $('#dance-import').onclick = () => $<HTMLInputElement>('#dance-file').click();
for (const kind of ['model', 'dance']) $<HTMLInputElement>(`#${kind}-file`).onchange = event => { const input = event.target as HTMLInputElement, file = input.files?.[0]; input.value = ''; if (file) void importCharacter(file, kind === 'dance'); };
let dragDepth = 0;
document.addEventListener('dragenter', event => { if (event.dataTransfer?.types.includes('Files')) { event.preventDefault(); dragDepth++; $('#drop-overlay').classList.add('visible'); } });
document.addEventListener('dragover', event => event.preventDefault());
document.addEventListener('dragleave', event => { event.preventDefault(); dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) $('#drop-overlay').classList.remove('visible'); });
document.addEventListener('drop', event => { event.preventDefault(); dragDepth = 0; $('#drop-overlay').classList.remove('visible'); const file = event.dataTransfer?.files[0]; if (file) take(file); });
/** Anything dropped anywhere: a character to dance, or a song to dance to. */
function take(file: File) { if (/\.(glb|fbx)$/i.test(file.name)) void importCharacter(file); else void importAudio(file); }
settings.onDrop = take;
window.desktop?.onImportFile(({ name, bytes }) => take(new File([new Uint8Array(bytes)], name)));
// Where the dancer is, and the few things that depend on it.
let mode: WindowMode | undefined;
async function setView(desktop: boolean) {
  if (!window.desktop) return;
  if (recording?.state === 'recording') return toast('Stop recording first.');
  await window.desktop.setOverlay(desktop);
}
setupDancerWindow(stage, { onMode: next => {
  mode = next;
  for (const [id, on] of [['view-desktop', next.enabled], ['view-stage', !next.enabled]] as const) $(`#${id}`).setAttribute('aria-checked', String(on));
  const lock = $<HTMLInputElement>('#lock-dancer'); lock.checked = next.enabled && !next.controls; lock.disabled = !next.enabled;
  $<HTMLInputElement>('#second-dancer').checked = next.second; $('#second-options').hidden = !next.second; $<HTMLInputElement>('#second-stagger').checked = next.staggerEffects;
  recordFacts();
} });
$('#view-desktop').onclick = () => { void setView(true); }; $('#view-stage').onclick = () => { void setView(false); };
$('#lock-dancer').onchange = event => { void window.desktop?.lockDancer((event.target as HTMLInputElement).checked); };
$('#second-dancer').onchange = event => { const on = (event.target as HTMLInputElement).checked; void (on ? window.desktop?.addDancer() : window.desktop?.removeDancer())?.catch(error => toast(`The second dancer could not join: ${error instanceof Error ? error.message : error}`)); };
$('#second-stagger').onchange = event => { void window.desktop?.staggerEffects((event.target as HTMLInputElement).checked); };
const second: SecondDancer = { character: savedCharacter(characters.map(c => c.id), characters.find(c => c.id === 'arissa')?.id ?? characters[0].id, true), content: 'scene', handTrails: true };
$<HTMLSelectElement>('#second-character').value = second.character;
$('#second-character').onchange = event => { second.character = (event.target as HTMLSelectElement).value; savePreference('secondCharacter', second.character); };
$('#overlay-content').onchange = event => { second.content = (event.target as HTMLSelectElement).value; showContent(stage, second.content); };
$('#overlay-hand-trails').onchange = event => { second.handTrails = stage.overlayHandTrails = (event.target as HTMLInputElement).checked; };
function fullScreen() { if (window.desktop) { if (!stage.overlayMode) void window.desktop.windowAction('fullscreen'); } else if (document.fullscreenElement) void document.exitFullscreen(); else void document.documentElement.requestFullscreen(); }
function keys(event: KeyboardEvent) {
  if (/INPUT|SELECT|TEXTAREA|BUTTON|SUMMARY/.test((event.target as HTMLElement).tagName ?? '') || loadingNow || event.ctrlKey || event.altKey || event.metaKey) return;
  if (event.code === 'Space') { event.preventDefault(); if (recording?.state !== 'recording') void togglePlay(); }
  if (event.code === 'KeyF' && recording?.state !== 'recording') fullScreen();
  if (event.code === 'KeyD') markLiveDrop(event.shiftKey);
  if (event.code === 'KeyN') newLiveSong();
  if (event.code === 'Escape' && mode?.full) fullScreen();
}
document.addEventListener('keydown', keys); settings.onKey = keys;
$('#gpu-details').onclick = async () => {
  const report = $('#gpu-output'); if (!report.hidden) { report.hidden = true; return; }
  const info = window.desktop ? await window.desktop.gpu() : undefined;
  report.textContent = `${stage.rendererName}\n\nCanvas: ${stage.renderer.domElement.width} × ${stage.renderer.domElement.height}\nFrames per second: ${stage.fps}\nMoves loaded: ${stage.actions.length}${info ? `\n\n${JSON.stringify(info, null, 2)}` : ''}`; report.hidden = false;
};

// Recording needs an opaque picture, so the dancer takes the stage for it and goes back to the desktop afterwards.
let backToDesktop = false;
function recordFacts() {
  const button = $<HTMLButtonElement>('#record-start'), on = recording?.state === 'recording', ready = !!analysis && !liveMode;
  button.disabled = !on && !ready; if (!on) button.innerHTML = `${icon('record', 17)} Start recording`; button.classList.toggle('recording', on);
  $('#record-title').textContent = on ? 'Recording' : ready ? split('', loadedName).name : 'Record the whole performance';
  $('#record-note').textContent = on ? 'Leave the stage open and its size alone until the song ends.' : ready ? 'It plays from the top while Afterglow films it, sound and all.' : 'Choose a song first. It plays from the top while Afterglow films it, sound and all.';
  $('#record-length').textContent = ready ? timeLabel(analysis.duration) : '0:00'; $('#record-size').textContent = mode?.enabled ? 'Size of the stage' : stage.recordingSize().join(' × ');
}
async function toggleRecording() {
  if (recording?.state === 'recording') return stopRecording();
  if (liveMode || !analysis) return toast('Choose a song to record. Live music can’t be filmed from the start.');
  if (stage.overlayMode && window.desktop) { await window.desktop.setOverlay(false); backToDesktop = true; await new Promise(done => setTimeout(done, 600)); }
  await startRecording();
}
$('#record-start').onclick = () => { void toggleRecording(); };
async function startRecording() {
  try {
    await stage.ready; if (!audio.buffer) return;
    const mime = ['video/webm;codecs=vp9,opus', 'video/webm;codecs=vp8,opus', 'video/webm'].find(type => MediaRecorder.isTypeSupported(type));
    if (!mime) throw new Error('This computer cannot record WebM video.');
    audio.pause(); await audio.seek(0); recordChunks = [];
    stage.setRecording(true); const stream = stage.renderer.domElement.captureStream(60); for (const track of audio.recording.stream.getAudioTracks()) stream.addTrack(track);
    recording = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 16_000_000, audioBitsPerSecond: 192_000 });
    recording.ondataavailable = event => { if (event.data.size) recordChunks.push(event.data); };
    recording.onerror = () => { toast('Recording stopped. Try the lighter picture quality.'); stopRecording(); };
    recording.onstop = async () => {
      stream.getVideoTracks().forEach(track => track.stop()); stage.setRecording(false); lockTransport(false); recordFacts();
      if (backToDesktop) { backToDesktop = false; void setView(true); }
      const blob = new Blob(recordChunks, { type: mime }); recordChunks = [];
      if (!blob.size) return;
      try { if (window.desktop) { const saved = await window.desktop.saveVideo(new Uint8Array(await blob.arrayBuffer())); if (saved) toast('Your video is saved.'); } else { download(blob, 'Afterglow-performance.webm'); toast('Your video is saved.'); } } catch (error) { toast(`The video could not be saved: ${error instanceof Error ? error.message : error}`); }
    };
    lockTransport(true); recordingStart = performance.now(); recording.start(1000); await audio.play(); syncPlay(); recordFacts();
  } catch (error) { toast(error instanceof Error ? error.message : 'Recording could not start.'); if (recording?.state === 'recording') stopRecording(); else lockTransport(!analysis); }
}
function stopRecording() { if (recording?.state === 'recording') { audio.pause(); syncPlay(); recording.stop(); } }
function download(blob: Blob, name: string) { const url = URL.createObjectURL(blob), a = document.createElement('a'); a.href = url; a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(url), 30000); }

persistControls(['#intensity', '#model-lighting', '#bloom', '#effects', '#environment', '#finish', '#finish-strength', '#finish-scan', '#finish-fringe', '#finish-track', '#finish-grain', '#retro-tempo', '#retro-pulse', '#visual-sync', '#latency-compensation', '#color-mode', '#color-pace', '#camera', '#quality', '#frame-rate', '#lookahead', '#dance-pace', '#dance-style', '#backup-dancers', '#backup-stagger', '#backup-couples', '#marshmallow-mode', '#fluidity', '#complexity', '#joint-sync', '#reduce-motion', '[data-layer]', '[data-moment]', '#volume'], 'studio', settings.root);
persistControls(['#overlay-content', '#overlay-hand-trails'], 'overlay.primary', settings.root);
const savedPalette = readPreference('palette');
if (typeof savedPalette === 'string' && savedPalette in palettes) settings.root.querySelector<HTMLButtonElement>(`[data-palette="${savedPalette}"]`)?.click();
if (readPreference('loop') === true) $('#loop').click();
/** Everything the floating controls can ask for. */
function command({ action, value }: ControllerCommand) {
  stillness.wake(performance.now());
  if (action === 'settings') return void settings.open(value as Pane | undefined).catch(error => toast(String(error)));
  if (action === 'volume') { const volume = $<HTMLInputElement>('#volume'); volume.value = String(Math.max(0, Math.min(100, Number(value) || 0))); volume.dispatchEvent(new Event('input', { bubbles: true })); return; }
  if (action === 'cancel') return cancelLoad();
  if (action === 'record') return void toggleRecording();
  if (recording?.state === 'recording') return;
  if (action === 'live') return toggleLive();
  if (action === 'previous') return stepSong(-1);
  if (action === 'next') return stepSong(1);
  if (action === 'take') return $('#take-next').click();
  if (action === 'view') return void setView(!stage.overlayMode);
  if (!analysis || $<HTMLButtonElement>('#play').disabled) return;
  if (action === 'toggle') void togglePlay();
  if (action === 'seek') void audio.seek(Number(value) || 0);
}
let beatLevel = 0;
/** What the floating controls show: one title, one line under it, and the state of every button. */
function transport(): TransportInfo {
  const dance = stage.danceState, busy = recording?.state === 'recording';
  const step = analysis && dance.move && (liveMode ? live.analyzer.listening : audio.playing) ? dance.flavor ? `${dance.move} · ${dance.flavor}` : dance.move : '';
  return {
    title: liveMode ? liveTitle() : loadedName ? split('', loadedName).name : 'Pick a song', dancer: performer.name, thumb: performer.thumb, crop: performer.crop, notice, loading: loadingNow, recording: busy, songs: songs.songs.length,
    note: busy ? `Recording · ${timeLabel((performance.now() - recordingStart) / 1000)}` : step || (liveMode ? 'Play something anywhere' : analysis ? split('', loadedName).artist || performer.name : 'Or let it follow this computer'),
    tempo: liveMode ? liveTempo() : undefined, beat: liveMode ? Math.round(beatLevel * 100) / 100 : undefined,
    volume: Number($<HTMLInputElement>('#volume').value), loop, locked: busy || $<HTMLButtonElement>('#play').disabled, loaded: !!analysis, live: liveMode,
  };
}
window.desktop?.onControllerCommand(command);
const clock = () => liveMode ? { time: live.time(sync.delay), playing: live.analyzer.listening, duration: analysis.duration } : { time: audio.time, playing: audio.playing, duration: audio.duration };
const publishDuet = duetSource(stage, clock, () => analysis, portable, () => { void togglePlay(); }, transport, () => second);
if (!window.desktop) {
  // In a browser the same controls float over the page itself.
  const host = document.createElement('div'); document.body.append(host);
  const controls = mountControls(host, { command: (action, value) => command({ action, value }), drop: take });
  setInterval(() => controls.receive({ ...transport(), ...clock(), sentAt: performance.timeOrigin + performance.now() }), 100);
}
const bootTime = performance.now(), frameClock = new FrameClock();
let renderVisible = true;
window.desktop?.onRenderVisible(visible => { renderVisible = visible; });
let lastUi = -Infinity, dancing = '', litEffects = '';
const effectNames: Record<string, string> = { burst: 'Starburst', fan: 'Light fan', floor: 'Floor echo', comet: 'Comet cascade', riser: 'Gathering light', ...Object.fromEntries(momentCatalog.map(m => [m.id, m.label])) };
/** What is lighting the stage now, and what comes next. */
function showEffects(show: typeof stage.spectacle.state, time: number) {
  const playing = stage.moments.playing, key = playing.join();
  if (key !== litEffects) { litEffects = key; all('[data-row]').forEach(row => row.toggleAttribute('data-playing', playing.includes(row.dataset.row!))); }
  const now = [...new Set([...playing, ...show.active.map(event => event.type)])].map(type => effectNames[type]).join(' · ');
  const moment = stage.settings.effects ? stage.spectacle.plan.moments.find((m: any) => m.time > time && stage.settings.moments[m.type] !== false) : undefined;
  const next = !show.next || moment && moment.time < show.next.time ? moment : show.next;
  setText('#show-live', !stage.settings.effects ? 'Effects are off.' : now || (next && analysis ? `${effectNames[next.type]} in ${(next.time - time).toFixed(1)} s` : 'Scored to your song, part by part.'));
}
for (const type of ['pointerdown', 'wheel', 'keydown', 'input', 'resize']) addEventListener(type, () => stillness.wake(performance.now()), { capture: true, passive: true });
/** Paused, with nothing left to move: the same picture does not need drawing sixty times a second. */
function resting(now: number) {
  if (!analysis || audio.playing || liveMode || recording?.state === 'recording' || stage.moments.previewing) { stillness.wake(now, 600); return false; }
  const box = stage.overlayFrame; return stillness.rests(now, `${audio.time}|${stage.characterId}|${stage.cast}|${box ? `${box.x},${box.y},${box.width},${box.height}` : ''}|${JSON.stringify(stage.settings)}`);
}
function animate(now = performance.now()) {
  requestAnimationFrame(animate);
  if (!frameClock.due(now, (!renderVisible || document.hidden) && recording?.state !== 'recording' || resting(now) ? 4 : stage.settings.frameRate === 'display' ? Infinity : 60)) return;
  // What the listener hears, not what the audio graph has scheduled. Export
  // records the graph directly, so it uses graph time with no trim.
  const exporting = recording?.state === 'recording';
  const time = liveMode ? live.time(sync.delay) : analysis ? exporting ? audio.time : audio.heardTime(sync.delay, sync.compensate) : (performance.now() - bootTime) / 1000;
  if (liveMode) liveFrame(time);
  const frame = analysis ? sampleAt(analysis, time, stage.settings.lookahead) : undefined;
  if (frame?.phrase) stage.previousMove = analysis.phrases[Math.max(0, frame.phrase.index - 1)].move;
  stage.render(time, frame); beatLevel = frame && live.analyzer.listening ? Math.max(beatLevel * .86, Math.min(1, frame.beat ?? 0)) : 0;
  publishDuet(time);
  // Text and inspector updates do not need to run at the dancer's frame rate.
  if (now - lastUi < 100) return;
  lastUi = now;
  const show = stage.spectacle.state;
  showEffects(show, time);
  setText('#fps', `${stage.fps || '—'} frames a second`); songs.mark(songs.current, audio.playing && !liveMode);
  if (audio.playing) setText('#latency-note', sync.compensate ? `Your speakers run ${Math.round(audio.latency * 1000)} ms behind, and the picture waits for them.` : 'The picture runs ahead of slow speakers and headphones.');
  setText('#backup-status', backupStatus());
  setText('#marshmallow-status', marshmallowStatus());
  if (analysis && frame) {
    const dance = stage.danceState;
    setText('#current-time', timeLabel(time)); $<HTMLInputElement>('#seek').value = String(time); $('#playhead').style.transform = `translateX(${(Math.min(1, time / analysis.duration) * 100).toFixed(3)}cqw)`;
    setText('#dance-live', dance.flavor || (dance.pace <= .5 ? 'Half-time' : 'Full groove'));
    setText('#combo-name', dance.move); setText('#combo-next', dance.next ? `${dance.combo}, then ${dance.next}` : dance.combo);
    if (dance.move !== danced) lightMove(dance.move);
    if (dance.flavor !== dancing) { dancing = dance.flavor; for (const card of styleCards) card.toggleAttribute('data-dancing', danceStyles[card.dataset.style as keyof typeof danceStyles].label === dancing); }
    $('#tension-fill').style.transform = `scaleX(${Math.max(dance.tension, dance.release)})`;
    $('#choreo-live').classList.toggle('release', dance.release > .5); setText('#combo-phase', dance.release > .5 ? 'Release' : dance.gap ? 'Freeze' : dance.role === 'surge' ? 'Surge' : dance.tension > .15 ? 'Building' : dance.vocal > .6 ? 'With the vocal' : dance.blended ? 'In flow' : 'On the beat');
  }
  if (recording?.state === 'recording') $('#record-start').innerHTML = `${icon('stop', 17)} Stop at ${timeLabel((performance.now() - recordingStart) / 1000)}`;
}
animate();
// Local diagnostics used by the automated desktop smoke test.
window.__afterglow = { settings, songs, openSettings: (pane?: Pane) => settings.open(pane), loadSong, command, transport, control: $, stage, audio, live, goLive, stopLive, isLive: () => liveMode, getAnalysis: () => analysis, loadTrack, sampleAt, startRecording, stopRecording, getRecording: () => recording?.state, getTrackName: () => loadedName, worldCount: worlds.length };
