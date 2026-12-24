const { ipcMain } = require('electron');
const preferences = require('./preferences.cjs');
const setWindowBounds = require('./window-bounds.cjs');

// Settings are drawn by the studio's own page into this window, so every control acts on the live
// dancer with nothing in between. Closing it only puts it away.
const NAME = 'afterglow-settings';
module.exports = function installSettings(owner, { floating }) {
  let child, shuttingDown = false;
  owner.on('close', () => { shuttingDown = true; });
  const alive = () => !!child && !child.isDestroyed();
  // A reloaded studio draws a new set of settings; the old window would be showing a dead page.
  owner.webContents.on('did-navigate', () => { if (alive()) child.destroy(); });
  owner.webContents.setWindowOpenHandler(({ url, frameName }) => {
    if (url !== 'about:blank' || frameName !== NAME || alive()) return { action: 'deny' };
    const saved = preferences.bounds(preferences.read('settings')?.bounds, 720, 480);
    return { action: 'allow', overrideBrowserWindowOptions: { width: 880, height: 680, ...saved, minWidth: 720, minHeight: 480, show: false, title: 'Afterglow Settings', autoHideMenuBar: true, frame: true, transparent: false, resizable: true, maximizable: true,
      titleBarStyle: 'hidden', titleBarOverlay: { color: '#00000000', symbolColor: '#c7c7cc', height: 44 }, backgroundColor: '#1c1c1e', backgroundThrottling: false } };
  });
  owner.webContents.on('did-create-window', (window, { frameName }) => {
    if (frameName !== NAME) return window.destroy();
    child = window; child.removeMenu();
    require('./material.cjs')(child, true);
    child.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
    child.webContents.on('will-navigate', event => event.preventDefault());
    const persist = () => { if (!shuttingDown && alive() && child.isVisible() && !child.isMinimized() && !child.isMaximized()) preferences.write('settings', { bounds: child.getBounds() }); };
    child.on('moved', persist); child.on('resized', persist);
    const tell = () => { if (!owner.isDestroyed()) owner.webContents.send('settings-visible', alive() && child.isVisible() && !child.isMinimized()); };
    for (const name of ['show', 'hide', 'minimize', 'restore']) child.on(name, tell);
    child.on('close', event => { if (!shuttingDown) { event.preventDefault(); persist(); child.hide(); } });
    child.on('closed', () => { child = undefined; });
  });
  ipcMain.handle('settings-show', event => {
    if (event.sender !== owner.webContents || !alive()) return false;
    const saved = preferences.bounds(preferences.read('settings')?.bounds, 720, 480);
    if (child.isMinimized()) child.restore();
    if (!child.isVisible() && saved) setWindowBounds(child, saved);
    child.setAlwaysOnTop(floating(), 'screen-saver'); child.show(); child.focus(); return true;
  });
  ipcMain.handle('settings-hide', event => { if (event.sender === owner.webContents && alive()) child.hide(); });
  return { getWindow: () => child, visible: () => alive() && child.isVisible() && !child.isMinimized(), refloat: () => { if (alive()) child.setAlwaysOnTop(floating(), 'screen-saver'); }, destroy() { shuttingDown = true; if (alive()) child.destroy(); } };
};
