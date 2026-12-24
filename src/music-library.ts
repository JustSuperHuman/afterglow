import { demoTracks } from './demos';
import { icon } from './icons';
import type { MusicLibraryState } from './overlay';

export type Song = { id: string; name: string; artist: string };
/** "Artist — Title" and "Artist - Title" read as a title and who made it. */
export function split(id: string, text: string): Song {
  const parts = text.replace(/\.(mp3|wav|m4a|flac|ogg|aac|opus)$/i, '').split(/\s+[—–-]\s+/); return parts.length > 1 ? { id, artist: parts[0], name: parts.slice(1).join(' - ') } : { id, name: parts[0], artist: '' };
}
const escape = (text: string) => text.replace(/[&<>"']/g, value => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[value]!);

/** The song list: what is in the music folder, then the demo songs. New files show up on their own. */
export function setupMusicLibrary(root: ParentNode, options: { play: (id: string) => void; toast: (message: string) => void }) {
  const bridge = window.desktop, list = root.querySelector<HTMLElement>('#song-list')!, folder = root.querySelector<HTMLButtonElement>('#music-folder')!, status = root.querySelector<HTMLElement>('#music-library-status')!;
  const demos = demoTracks.map(track => split(track.id, track.name));
  let songs: Song[] = demos, current = '', playing = false;
  function draw() {
    list.innerHTML = songs.length ? songs.map(song => `<button class="song" data-song="${escape(song.id)}" aria-pressed="${song.id === current}"><span class="song-mark">${icon('play', 13)}<span class="bars" aria-hidden="true"><i></i><i></i><i></i></span></span><span class="song-name">${escape(song.name)}</span><span class="song-artist">${escape(song.artist)}</span></button>`).join('') : '<p class="row-note">Add a song to start your list.</p>';
    list.toggleAttribute('data-playing', playing);
  }
  list.addEventListener('click', event => { const song = (event.target as Element).closest<HTMLElement>('[data-song]'); if (song) options.play(song.dataset.song!); });
  const update = (state: MusicLibraryState) => { songs = [...state.tracks.map(track => split(`local:${track.id}`, track.name)), ...demos]; status.textContent = state.error ?? ''; draw(); };
  draw();
  if (!bridge?.musicLibrary) folder.hidden = true;
  else {
    folder.onclick = () => { void bridge.openMusicFolder().catch(error => options.toast(error instanceof Error ? error.message : 'The music folder could not open.')); };
    bridge.onMusicLibrary(update);
    void bridge.musicLibrary().then(update).catch(error => { status.textContent = 'The music folder is unavailable.'; options.toast(error instanceof Error ? error.message : 'The music folder could not be read.'); });
  }
  return {
    get songs() { return songs; }, get current() { return current; },
    /** The song after this one, or before it, round and round. */
    step(by: number, from = '') { const at = songs.findIndex(song => song.id === (current || from)); return songs.length ? songs[at < 0 ? (by > 0 ? 0 : songs.length - 1) : (at + by + songs.length) % songs.length].id : undefined; },
    mark(id: string, on: boolean) {
      if (id !== current) { current = id; list.querySelectorAll<HTMLElement>('[data-song]').forEach(row => row.setAttribute('aria-pressed', String(row.dataset.song === id))); }
      if (on !== playing) { playing = on; list.toggleAttribute('data-playing', on); }
    },
  };
}
