const fs = require('node:fs/promises');
const path = require('node:path');
const extensions = new Set(['.mp3', '.m4a', '.wav', '.flac', '.ogg', '.aac', '.webm']);
const maxBytes = 250 * 1024 * 1024;

function musicLibrary(folder) {
  const root = path.resolve(folder);
  async function ensure() { await fs.mkdir(root, { recursive: true }); return fs.realpath(root); }
  async function resolveFile(id) {
    if (typeof id !== 'string' || !id || id !== path.basename(id) || /[\\/:]/.test(id) || !extensions.has(path.extname(id).toLowerCase())) throw new Error('Choose an audio file from MP3s.');
    const base = await ensure(), file = await fs.realpath(path.join(base, id));
    if (path.dirname(file) !== base) throw new Error('Audio must be inside the MP3s folder.');
    return file;
  }
  async function list() {
    await ensure();
    const entries = await fs.readdir(root, { withFileTypes: true });
    const tracks = [];
    for (const entry of entries) {
      if (!entry.isFile() || !extensions.has(path.extname(entry.name).toLowerCase())) continue;
      try {
        const stat = await fs.stat(path.join(root, entry.name));
        if (!stat.size) continue;
        tracks.push({ id: entry.name, name: path.basename(entry.name, path.extname(entry.name)), bytes: stat.size, modified: stat.mtimeMs });
      } catch (error) { if (error.code !== 'ENOENT') throw error; }
    }
    tracks.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }) || a.id.localeCompare(b.id));
    return { path: root, tracks };
  }
  async function read(id) {
    let file;
    try { file = await resolveFile(id); }
    catch (error) { if (error.code === 'ENOENT') throw new Error('This song was moved or removed. Choose another track.'); throw error; }
    const handle = await fs.open(file, 'r');
    try {
      const before = await handle.stat();
      if (!before.isFile() || !before.size) throw new Error('This audio file is not ready yet. Wait for the copy to finish.');
      if (before.size > maxBytes) throw new Error('Please use an audio file under 250 MB.');
      const bytes = await handle.readFile(), after = await handle.stat();
      if (before.size !== after.size || before.mtimeMs !== after.mtimeMs || bytes.length !== before.size) throw new Error('This song is still being copied. Try again when the copy finishes.');
      return { name: path.basename(id, path.extname(id)), bytes };
    } finally { await handle.close(); }
  }
  return { list, read, folder: root, ensure };
}

function installMusicLibrary({ app, ipcMain, shell, win }) {
  // Portable builds keep music beside the executable, outside app.asar.
  const base = app.isPackaged ? path.dirname(app.getPath('exe')) : path.resolve(__dirname, '..');
  const folder = process.argv.includes('--verify') && process.env.AFTERGLOW_VERIFY_MUSIC_DIR ? process.env.AFTERGLOW_VERIFY_MUSIC_DIR : path.join(base, app.isPackaged ? 'MP3s' : 'assets/MP3s');
  const library = musicLibrary(folder);
  ipcMain.handle('music-library-list', () => library.list());
  ipcMain.handle('music-library-read', (_event, id) => library.read(id));
  ipcMain.handle('music-library-open', async () => { await library.ensure(); const error = await shell.openPath(library.folder); if (error) throw new Error(error); });
  let previous = '', busy = false;
  const refresh = async () => {
    if (busy || win.isDestroyed()) return;
    busy = true;
    try {
      const state = await library.list(), signature = JSON.stringify(state);
      if (signature !== previous) { previous = signature; win.webContents.send('music-library-changed', state); }
    } catch (error) {
      if (!win.isDestroyed()) win.webContents.send('music-library-changed', { path: library.folder, tracks: [], error: `Could not read MP3s: ${error.message}` });
    } finally { busy = false; }
  };
  const timer = setInterval(refresh, 2000); timer.unref();
  win.on('closed', () => clearInterval(timer));
  void refresh();
}
module.exports = { musicLibrary, installMusicLibrary };
