const { BrowserWindow, ipcMain, screen, Menu } = require('electron');
const path = require('node:path');
const preferences = require('./preferences.cjs');

// The floating controls. Their window is clear glass over one display's work area, so the card can
// move, dock and change shape as a drawing; only the card itself takes clicks.
const numeric = ['seek', 'volume'], plain = ['toggle', 'live', 'take', 'previous', 'next', 'cancel', 'record'];
const panes = ['music', 'dancer', 'dance', 'look', 'effects', 'display', 'record', 'help'];
module.exports = function installController(owner, { trusted, getMode, command, view, lock, quit }) {
  const saved = preferences.read('controls') || {};
  let panel, snapshot, hit, dragging = false, ignoring, inside = false, timer, shuttingDown = false;
  let display = saved.display;
  owner.on('close', () => { shuttingDown = true; });
  const alive = () => !!panel && !panel.isDestroyed();
  const isSender = event => alive() && event.sender === panel.webContents;
  const authorize = event => { if (!isSender(event) && !trusted(event)) throw new Error('Unknown window'); };
  const home = () => screen.getAllDisplays().find(d => d.id === display) || screen.getDisplayMatching(owner.getBounds());
  function cover(target) {
    display = target.id; if (!shuttingDown) preferences.write('controls', { display });
    if (alive()) panel.setBounds(target.workArea);
  }
  function setIgnoring(value) { if (alive() && ignoring !== value) { ignoring = value; panel.setIgnoreMouseEvents(value, { forward: true }); } }
  function watch() {
    if (!alive() || !panel.isVisible()) return;
    const cursor = screen.getCursorScreenPoint();
    // Carried onto another display: the glass moves there, and the card stays in hand.
    if (dragging) { const over = screen.getDisplayNearestPoint(cursor); if (over.id !== display) cover(over); }
    const origin = panel.getBounds(), x = cursor.x - origin.x, y = cursor.y - origin.y;
    const over = !!hit && x >= hit.x && y >= hit.y && x < hit.x + hit.width && y < hit.y + hit.height;
    setIgnoring(!(dragging || over));
    if (over !== inside) { inside = over; if (!dragging) panel.webContents.send('controls-pointer', over); }
  }
  function open() {
    if (alive()) { if (panel.isMinimized()) panel.restore(); panel.showInactive(); panel.moveTop(); return; }
    const target = home(); display = target.id;
    panel = new BrowserWindow({ ...target.workArea, frame: false, transparent: true, resizable: false, movable: false, minimizable: false, maximizable: false, fullscreenable: false, skipTaskbar: true, hasShadow: false, show: false,
      backgroundColor: '#00000000', title: 'Afterglow controls', autoHideMenuBar: true,
      webPreferences: { preload: path.join(__dirname, 'preload.cjs'), contextIsolation: true, nodeIntegration: false, sandbox: true, backgroundThrottling: false } });
    const window = panel; ignoring = undefined; setIgnoring(true);
    window.setAlwaysOnTop(true, 'screen-saver');
    window.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
    window.webContents.on('will-navigate', event => event.preventDefault());
    window.webContents.on('did-finish-load', () => { window.setBounds(home().workArea); window.showInactive(); });
    window.on('close', event => { if (!shuttingDown) event.preventDefault(); });
    window.on('closed', () => { clearInterval(timer); panel = undefined; });
    timer = setInterval(watch, 24); timer.unref();
    if (process.env.AFTERGLOW_DEV_URL === 'http://127.0.0.1:5173') void window.loadURL(`${process.env.AFTERGLOW_DEV_URL}/?controls=1`);
    else void window.loadFile(path.join(__dirname, '../dist/index.html'), { query: { controls: '1' } });
  }
  const refit = () => { if (alive()) cover(home()); };
  for (const name of ['display-added', 'display-removed', 'display-metrics-changed']) screen.on(name, refit);
  const finite = value => typeof value === 'number' && Number.isFinite(value);
  ipcMain.on('controls-hit', (event, rect, drag) => {
    if (!isSender(event) || !rect || !['x', 'y', 'width', 'height'].every(key => finite(rect[key]))) return;
    hit = rect; dragging = drag === true; if (dragging) setIgnoring(false);
  });
  const dock = side => { if (alive()) panel.webContents.send('controls-dock', side); };
  /** One menu for the card and the tray icon. */
  function template(held) {
    const mode = getMode(), playing = snapshot?.playing, live = snapshot?.live;
    return [
      { label: live ? 'Stop listening' : playing ? 'Pause' : 'Play', enabled: !!snapshot && (live || snapshot.loaded && !snapshot.locked), click: () => command({ action: live ? 'live' : 'toggle' }) },
      { label: 'New take', enabled: !!snapshot?.loaded, click: () => command({ action: 'take' }) },
      { type: 'separator' },
      { label: 'Dancer on the desktop', type: 'radio', checked: mode.enabled, click: () => view(true) },
      { label: 'Dancer on stage', type: 'radio', checked: !mode.enabled, click: () => view(false) },
      { label: 'Lock dancer in place', type: 'checkbox', checked: mode.enabled && !mode.controls, enabled: mode.enabled, accelerator: 'CommandOrControl+Shift+O', registerAccelerator: false, click: () => lock(getMode().controls) },
      { type: 'separator' },
      { label: 'Keep controls at', submenu: [['Left edge', 'left'], ['Right edge', 'right'], ['Top edge', 'top'], ['Bottom edge', 'bottom'], ['Floating', null]].map(([label, side]) => ({ label, type: held === undefined ? 'normal' : 'radio', checked: held === side, click: () => dock(side) })) },
      { label: 'Settings…', click: () => command({ action: 'settings' }) },
      { type: 'separator' }, { label: 'Quit Afterglow', click: quit },
    ];
  }
  ipcMain.on('controls-menu', (event, held) => { if (isSender(event)) Menu.buildFromTemplate(template(['left', 'right', 'top', 'bottom'].includes(held) ? held : null)).popup({ window: panel }); });
  ipcMain.handle('controller-open', event => { authorize(event); open(); });
  ipcMain.handle('controller-snapshot', event => { authorize(event); return snapshot; });
  ipcMain.handle('controller-command', (event, request) => {
    if (!isSender(event)) throw new Error('Unknown controller');
    const { action, value } = request ?? {};
    if (action === 'view') return void view(!getMode().enabled);
    if (action === 'lock') return void lock(getMode().controls);
    if (action === 'settings' && (value === undefined || panes.includes(value)) || plain.includes(action) || numeric.includes(action) && finite(value)) return command({ action, value });
    throw new Error('Invalid command');
  });
  ipcMain.on('controls-import', (event, file) => { if (isSender(event) && file?.bytes instanceof Uint8Array && typeof file.name === 'string' && file.bytes.byteLength <= 250 * 1024 * 1024) owner.webContents.send('import-file', { name: path.basename(file.name), bytes: file.bytes }); });
  return {
    open, isSender, template, getWindow: () => panel,
    publish(packet) {
      if (!packet.transport) return;
      const mode = getMode();
      snapshot = { ...packet.transport, view: mode.enabled ? 'desktop' : 'stage', fixed: !mode.controls, time: packet.time, duration: packet.duration, playing: packet.playing, sentAt: packet.sentAt };
      if (alive() && !panel.webContents.isLoading()) panel.webContents.send('controller-state', snapshot);
    },
    destroy() { shuttingDown = true; clearInterval(timer); for (const name of ['display-added', 'display-removed', 'display-metrics-changed']) screen.off(name, refit); if (alive()) panel.destroy(); },
  };
};
