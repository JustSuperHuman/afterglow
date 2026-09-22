const { BrowserWindow, ipcMain, screen } = require('electron');
const path = require('node:path');
const preferences = require('./preferences.cjs');

module.exports = function installController(owner, { trusted, getMode, command }) {
  const saved = preferences.read('controller') || {};
  let panel, bounds = preferences.bounds(saved.bounds, 400, 360), snapshot, shuttingDown = false;
  owner.on('close', () => { shuttingDown = true; });
  owner.webContents.once('did-finish-load', () => { if (saved.open === true) open(); });
  const isSender = event => !!panel && !panel.isDestroyed() && event.sender === panel.webContents;
  const authorize = event => { if (!isSender(event) && !trusted(event)) throw new Error('Unknown window'); };
  function open() {
    if (panel && !panel.isDestroyed()) { if (panel.isMinimized()) panel.restore(); panel.show(); panel.focus(); return; }
    const displays = screen.getAllDisplays(), current = screen.getDisplayMatching(owner.getBounds());
    const area = (displays.find(display => display.id !== current.id) || current).workArea;
    const placement = bounds || { x: area.x + 70, y: area.y + 80, width: 480, height: 390 };
    const visible = screen.getDisplayMatching(placement).workArea;
    panel = new BrowserWindow({ ...placement,
      x: Math.max(visible.x, Math.min(placement.x, visible.x + visible.width - placement.width)),
      y: Math.max(visible.y, Math.min(placement.y, visible.y + visible.height - placement.height)),
      minWidth: 400, minHeight: 360, frame: false, resizable: true, show: false,
      backgroundColor: '#101b1a', title: 'Afterglow — Floating controls', autoHideMenuBar: true,
      webPreferences: { preload: path.join(__dirname, 'preload.cjs'), contextIsolation: true, nodeIntegration: false, sandbox: true } });
    const window = panel;
    window.setAlwaysOnTop(true, 'screen-saver');
    window.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
    window.webContents.on('will-navigate', event => event.preventDefault());
    window.webContents.on('did-finish-load', () => { window.webContents.send('window-mode', getMode()); window.show(); });
    const persist = () => { if (!shuttingDown) { bounds = window.getBounds(); preferences.write('controller', { open: true, bounds }); } };
    window.on('move', persist); window.on('resize', persist); persist();
    window.on('close', () => { bounds = window.getBounds(); if (!shuttingDown) preferences.write('controller', { open: false, bounds }); });
    window.on('closed', () => { panel = undefined; });
    if (process.env.AFTERGLOW_DEV_URL === 'http://127.0.0.1:5173') void window.loadURL(`${process.env.AFTERGLOW_DEV_URL}/?controls=1`);
    else void window.loadFile(path.join(__dirname, '../dist/index.html'), { query: { controls: '1' } });
  }
  ipcMain.handle('controller-open', event => { authorize(event); open(); });
  ipcMain.handle('controller-snapshot', event => { authorize(event); return snapshot; });
  ipcMain.handle('controller-command', (event, request) => {
    if (!isSender(event)) throw new Error('Unknown controller');
    if (!request || !['toggle', 'seek', 'volume', 'loop'].includes(request.action)) throw new Error('Invalid transport command');
    if (['seek', 'volume'].includes(request.action) && !Number.isFinite(request.value)) throw new Error('Invalid transport value');
    command({ action: request.action, value: request.value });
  });
  return {
    open, isSender, getWindow: () => panel,
    publish(packet) {
      if (!packet.transport) return;
      snapshot = { ...packet.transport, time: packet.time, duration: packet.duration, playing: packet.playing, sentAt: packet.sentAt };
      if (panel && !panel.isDestroyed() && !panel.webContents.isLoading()) panel.webContents.send('controller-state', snapshot);
    },
    sendMode: mode => { if (panel && !panel.isDestroyed()) panel.webContents.send('window-mode', mode); },
    destroy: () => { if (panel && !panel.isDestroyed()) panel.destroy(); },
  };
};
