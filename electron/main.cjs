const { app, BrowserWindow, ipcMain, dialog, shell, desktopCapturer } = require('electron');
const path = require('node:path');
const fs = require('node:fs/promises');
app.commandLine.appendSwitch('use-angle', 'd3d11');
app.commandLine.appendSwitch('force_high_performance_gpu');
app.commandLine.appendSwitch('disable-backgrounding-occluded-windows');
app.commandLine.appendSwitch('disable-renderer-backgrounding');
app.setName('Afterglow');
// Verifiers can run beside a live performance without contending for Chromium's
// disk/GPU cache or changing the user's persistent browser profile.
if (process.argv.includes('--verify')) {
  const profile = process.env.AFTERGLOW_VERIFY_PROFILE || require('node:fs').mkdtempSync(path.join(app.getPath('temp'), 'afterglow-verify-'));
  app.setPath('userData', profile);
  app.setPath('sessionData', profile);
}
let win;
app.whenReady().then(() => {
  win = new BrowserWindow({ width: 1280, height: 800, minWidth: 640, minHeight: 400, show: false, frame: false, transparent: true, resizable: false, backgroundColor: '#00000000', title: 'Afterglow', autoHideMenuBar: true, webPreferences: { preload: path.join(__dirname, 'preload.cjs'), contextIsolation: true, nodeIntegration: false, sandbox: true, backgroundThrottling: false } });
  require('./material.cjs')(win, true);
  require('./render-visibility.cjs')(win);
  require('./window-mode.cjs')(win);
  require('./music-library.cjs').installMusicLibrary({ app, ipcMain, shell, win });
  win.webContents.on('will-navigate', event => event.preventDefault());
  // Live input: the studio window may open audio inputs (never cameras), and
  // capture system audio. Screen capture asks for 'media' with no types and is
  // then limited by the display handler below to loopback audio for the
  // studio; the renderer drops the required screen track at once.
  const studio = wc => wc === win.webContents;
  win.webContents.session.setPermissionRequestHandler((wc, permission, callback, details) => callback(studio(wc) && permission === 'media' && (details.mediaTypes ?? []).every(type => type === 'audio')));
  win.webContents.session.setDisplayMediaRequestHandler((request, callback) => {
    if (!studio(request.frame && require('electron').webContents.fromFrame(request.frame)) || !request.audioRequested) return callback({});
    desktopCapturer.getSources({ types: ['screen'], thumbnailSize: { width: 0, height: 0 } }).then(sources => callback(sources[0] ? { video: sources[0], audio: 'loopback' } : {})).catch(() => callback({}));
  });
  ipcMain.handle('gpu-info', async () => ({ features: app.getGPUFeatureStatus(), info: await app.getGPUInfo('complete') }));
  ipcMain.handle('open-source', async (_event, value) => {
    const url = new URL(value);
    if (url.protocol !== 'https:' || !['sketchfab.com', 'three.ws', 'creativecommons.org', 'curiomatic.gumroad.com', 'lowresjpg.gumroad.com', 'ashapiro.gumroad.com', 'krysidian.gumroad.com'].includes(url.hostname) || url.username || url.password) throw new Error('Unsupported source URL.');
    await shell.openExternal(url.href);
  });
  ipcMain.handle('save-video', async (_event, bytes) => {
    if (!(bytes instanceof Uint8Array) || bytes.byteLength > 1_500_000_000) throw new Error('Invalid video data.');
    const result = await dialog.showSaveDialog(win, { title: 'Save performance', defaultPath: 'Afterglow-performance.webm', filters: [{ name: 'WebM video', extensions: ['webm'] }] });
    if (result.canceled || !result.filePath) return false;
    await fs.writeFile(result.filePath, bytes);
    return true;
  });
  if (process.env.AFTERGLOW_DEV_URL === 'http://127.0.0.1:5173') win.loadURL(process.env.AFTERGLOW_DEV_URL);
  else win.loadFile(path.join(__dirname, '../dist/index.html'));
});
app.on('window-all-closed', () => app.quit());
