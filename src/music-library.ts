import { demoTracks } from './demos';
import { readPreference } from './preferences';
import type { MusicLibraryState } from './overlay';

export function setupMusicLibrary(toast: (message: string) => void) {
  const bridge = window.desktop;
  const select = document.querySelector<HTMLSelectElement>('#demo-track')!;
  const folder = document.querySelector<HTMLButtonElement>('#music-folder')!;
  const status = document.querySelector<HTMLElement>('#music-library-status')!;
  if (!bridge?.musicLibrary) { folder.hidden = true; status.textContent = 'Import a track or choose a demo.'; return; }
  let initial = true;
  const update = (state: MusicLibraryState) => {
    const saved = initial ? readPreference('studio.demo-track') : null;
    const selected = typeof saved === 'string' ? saved : select.value;
    const demos = document.createElement('optgroup'); demos.label = 'Demo songs';
    for (const track of demoTracks) demos.append(new Option(track.label, track.id));
    const local = document.createElement('optgroup'); local.label = 'MP3s folder';
    for (const track of state.tracks) local.append(new Option(track.name, `local:${track.id}`));
    select.replaceChildren(demos, local);
    if (Array.from(select.options).some(option => option.value === selected)) select.value = selected;
    status.textContent = state.error ?? `${state.tracks.length} folder ${state.tracks.length === 1 ? 'song' : 'songs'} · Add audio to MP3s to see it here`;
    status.title = state.path; folder.title = `Open ${state.path}`; initial = false;
  };
  folder.onclick = () => { void bridge.openMusicFolder().catch(error => toast(error instanceof Error ? error.message : 'Could not open MP3s.')); };
  bridge.onMusicLibrary(update);
  void bridge.musicLibrary().then(update).catch(error => { status.textContent = 'MP3s folder unavailable'; toast(error instanceof Error ? error.message : 'Could not read MP3s.'); });
}
