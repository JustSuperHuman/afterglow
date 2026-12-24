const { BrowserWindow, ipcMain, screen, globalShortcut, Tray, Menu, nativeImage } = require('electron');
const path = require('node:path');
const preferences = require('./preferences.cjs');
const setWindowBounds = require('./window-bounds.cjs');

// The dancer's window: loose on the desktop by default, or on a stage with the full scene.
// Keep native resizing disabled for Electron's transparent-window compositor.
// The eight renderer handles resize via setBounds instead.
module.exports = function installWindowMode(win) {
  const smallest = [640, 400];
  let enabled = false, controls = true, savedBounds, overlayBounds, maximizedBounds, drag, full = false;
  let tray, shortcut = false;
  let companion, companionBounds, snapshot;
  const saved = preferences.read('windows') || {};
  let restoring = true, shuttingDown = false;
  savedBounds = preferences.bounds(saved.studio, ...smallest);
  overlayBounds = preferences.bounds(saved.overlay);
  companionBounds = preferences.bounds(saved.companion);
  if (savedBounds) setWindowBounds(win, savedBounds);
  let staggerEffects = saved.staggerEffects === true;
  function persist() {
    if (restoring || shuttingDown || win.isDestroyed()) return;
    preferences.write('windows', { view: enabled ? 'desktop' : 'stage', full, controls, second: !!companion, staggerEffects,
      studio: enabled ? savedBounds : maximizedBounds ?? win.getBounds(), overlay: enabled ? frames.get(win) : overlayBounds,
      companion: companion ? frames.get(companion) : companionBounds });
  }
  let topTimer;
  let pointerTimer;
  const frames = new Map(), ignored = new Map();
  const members = () => [win, companion].filter(w => w && !w.isDestroyed());
  const target = event => members().find(w => w.webContents === event.sender);
  const accelerator = 'CommandOrControl+Shift+O';
  const state = (w = win) => {
    const frame = frames.get(w), canvas = w.getBounds();
    return { enabled, controls, full: !enabled && full, clickThrough: enabled && !controls, shortcut, second: !!companion, staggerEffects,
      frame: enabled && frame ? { x: frame.x - canvas.x, y: frame.y - canvas.y, width: frame.width, height: frame.height } : undefined };
  };
  const settings = require('./settings-window.cjs')(win, { floating: () => enabled });
  const controller = require('./controller.cjs')(win, { trusted: event => !!target(event), getMode: () => state(), command: request => win.webContents.send('controller-command', request), view: value => setMode(value), lock: value => setLocked(value), quit: () => win.close() });
  const send = () => { if (!drag) persist(); members().forEach(w => w.webContents.send('window-mode', state(w))); };
  function layout(w, frame) {
    frames.set(w, frame);
    // The native surface covers the display; the smaller frame only defines
    // dancer scale and placement. Effects can cross that frame freely.
    const area = screen.getDisplayMatching(frame).bounds;
    w.setBounds({ x: Math.min(area.x, frame.x), y: Math.min(area.y, frame.y),
      width: Math.max(area.x + area.width, frame.x + frame.width) - Math.min(area.x, frame.x),
      height: Math.max(area.y + area.height, frame.y + frame.height) - Math.min(area.y, frame.y) });
    send();
  }
  function updatePointer() {
    if (!enabled) return;
    const cursor = screen.getCursorScreenPoint();
    for (const w of members()) {
      const frame = frames.get(w); if (!frame) continue;
      const x = cursor.x - frame.x, y = cursor.y - frame.y;
      const inside = x >= 0 && y >= 0 && x <= frame.width && y <= frame.height;
      const ignore = !controls || (drag?.window !== w && !inside);
      if (ignored.get(w) !== ignore) { w.setIgnoreMouseEvents(ignore, { forward: true }); ignored.set(w, ignore); }
    }
  }
  function keepAbove() {
    if (!enabled) return;
    for (const w of members()) if (w.isVisible() && !w.isMinimized()) {
      w.setAlwaysOnTop(true, 'screen-saver');
      // Changing focusability/click-through styles or activating a fullscreen
      // window can reorder native HWNDs while isAlwaysOnTop still returns true.
      // Raise without focus, so the application underneath keeps all input.
      if (!controls && !settings.visible()) w.moveTop();
    }
    const panel = controller.getWindow();
    if (panel?.isVisible() && !panel.isMinimized()) panel.moveTop();
  }
  function watchTopOrder() {
    clearInterval(topTimer);
    clearInterval(pointerTimer); ignored.clear();
    topTimer = enabled ? setInterval(keepAbove, 250) : undefined;
    pointerTimer = enabled ? setInterval(updatePointer, 32) : undefined;
    pointerTimer?.unref(); updatePointer();
    topTimer?.unref(); keepAbove();
  }
  /** Locked, the dancer holds still and every click lands on whatever is behind. */
  function setLocked(value) {
    if (!enabled) value = false;
    controls = !value; drag = undefined; ignored.clear();
    members().forEach(w => { w.setIgnoreMouseEvents(value, { forward: true }); w.setFocusable(!value); if (enabled || w === win) w.showInactive(); });
    updatePointer(); keepAbove(); send(); return state();
  }
  const showControls = () => { controller.open(); return setLocked(false); };
  function makeTray() {
    const pixels = Buffer.alloc(24 * 24 * 4);
    for (let y = 0; y < 24; y++) for (let x = 0; x < 24; x++) {
      const distance = Math.hypot(x - 11.5, y - 11.5), i = (y * 24 + x) * 4;
      if (distance < 10 && distance > 5) { pixels[i] = 217; pixels[i + 1] = 236; pixels[i + 2] = 192; pixels[i + 3] = 255; }
    }
    tray = new Tray(nativeImage.createFromBitmap(pixels, { width: 24, height: 24 }));
    tray.setToolTip('Afterglow');
    tray.on('click', showControls);
    tray.on('right-click', () => tray.popUpContextMenu(Menu.buildFromTemplate(controller.template())));
  }
  function setMode(value) {
    if (value === enabled) return state();
    drag = undefined; controls = true; members().forEach(w => { w.setFocusable(true); w.setIgnoreMouseEvents(false); });
    if (value) {
      savedBounds = maximizedBounds ?? win.getBounds(); maximizedBounds = undefined; full = false;
      require('./material.cjs')(win, false);
      const area = screen.getDisplayMatching(savedBounds).workArea;
      const bounds = overlayBounds ?? { x: area.x + area.width - 540, y: area.y + 60, width: 500, height: 600 };
      enabled = true;
      win.setMinimumSize(220, 220); win.setAlwaysOnTop(true, 'screen-saver'); win.setHasShadow(false);
      layout(win, { ...bounds, x: Math.max(area.x, Math.min(bounds.x, area.x + area.width - bounds.width)), y: Math.max(area.y, Math.min(bounds.y, area.y + area.height - bounds.height)) });
      shortcut = globalShortcut.register(accelerator, () => setLocked(controls));
      companion?.showInactive();
    } else {
      overlayBounds = frames.get(win); enabled = false;
      require('./material.cjs')(win, true);
      if (shortcut) globalShortcut.unregister(accelerator); shortcut = false;
      win.setAlwaysOnTop(false); win.setHasShadow(true); win.setMinimumSize(...smallest);
      if (savedBounds) setWindowBounds(win, savedBounds);
      companion?.hide();
    }
    settings.refloat(); watchTopOrder(); if (value) win.showInactive(); else { win.show(); win.focus(); } send(); return state();
  }
  const trusted = event => { if (!target(event) && !controller.isSender(event)) throw new Error('Unknown window'); };
  ipcMain.handle('window-mode-get', event => { trusted(event); return state(target(event) || win); });
  ipcMain.handle('window-lock', (event, value) => { trusted(event); if (typeof value !== 'boolean') throw new Error('Invalid lock'); setLocked(value); return state(target(event) || win); });
  ipcMain.handle('window-mode-set', (event, value) => { trusted(event); if (typeof value !== 'boolean') throw new Error('Invalid mode'); return setMode(value); });
  ipcMain.handle('window-action', (event, action) => {
    trusted(event);
    const window = target(event) || controller.getWindow();
    if (action === 'close') window.close();
    else if (action === 'minimize') window.minimize();
    else if (action === 'fullscreen' && window === win && !enabled) setFull(!full);
  });
  /** The stage fills its display, edge to edge, and returns to the size it had. */
  function setFull(value) {
    if (enabled || value === full) return;
    if (value) { maximizedBounds = win.getBounds(); full = true; setWindowBounds(win, screen.getDisplayMatching(maximizedBounds).bounds); }
    else { full = false; if (maximizedBounds) setWindowBounds(win, maximizedBounds); maximizedBounds = undefined; }
    send();
  }
  function addDancer() {
    if (!enabled) setMode(true);
    if (companion) return setLocked(false);
    const area = screen.getDisplayMatching(frames.get(win) || win.getBounds()).workArea;
    const bounds = companionBounds ?? { x: area.x + 40, y: area.y + 60, width: 500, height: 600 };
    companion = new BrowserWindow({ ...bounds, minWidth: 220, minHeight: 220, frame: false, transparent: true, resizable: false,
      backgroundColor: '#00000000', show: false, title: 'Afterglow — Dancer 2', autoHideMenuBar: true,
      webPreferences: { preload: path.join(__dirname, 'preload.cjs'), contextIsolation: true, nodeIntegration: false, sandbox: true, backgroundThrottling: false } });
    const child = companion;
    require('./render-visibility.cjs')(child);
    layout(child, bounds);
    child.setAlwaysOnTop(true, 'screen-saver'); child.setHasShadow(false);
    child.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
    child.webContents.on('will-navigate', e => e.preventDefault());
    child.webContents.on('did-finish-load', () => {
      if (snapshot) child.webContents.send('duet-state', snapshot);
      send(); if (enabled) child.showInactive();
    });
    child.on('blur', () => { if (drag?.window === child) drag = undefined; });
    child.on('close', () => { companionBounds = frames.get(child); });
    child.on('closed', () => { if (drag?.window === child) drag = undefined; frames.delete(child); ignored.delete(child); companion = undefined; send(); });
    if (process.env.AFTERGLOW_DEV_URL === 'http://127.0.0.1:5173') void child.loadURL(`${process.env.AFTERGLOW_DEV_URL}/?dancer=2`);
    else void child.loadFile(path.join(__dirname, '../dist/index.html'), { query: { dancer: '2' } });
    return setLocked(false);
  }
  ipcMain.handle('duet-add', event => { trusted(event); return addDancer(); });
  ipcMain.handle('duet-remove', event => { trusted(event); companion?.close(); return state(); });
  ipcMain.handle('duet-snapshot', event => { trusted(event); return snapshot; });
  ipcMain.handle('duet-stagger', (event, value) => { trusted(event); if (typeof value !== 'boolean') throw new Error('Invalid effect timing'); staggerEffects = value; send(); return state(target(event)); });
  ipcMain.on('duet-publish', (event, packet) => {
    if (event.sender !== win.webContents || !packet || !Number.isFinite(packet.time) || !Number.isFinite(packet.sentAt)) return;
    snapshot = { ...snapshot, ...packet };
    controller.publish(packet);
    if (companion && !companion.webContents.isLoading()) companion.webContents.send('duet-state', packet);
  });
  ipcMain.on('duet-toggle-play', event => { if (target(event)) win.webContents.send('duet-toggle-play'); });
  const point = p => p && Number.isFinite(p.x) && Number.isFinite(p.y) && Math.abs(p.x) < 1e6 && Math.abs(p.y) < 1e6;
  ipcMain.on('window-resize-start', (event, edge, cursor) => {
    const window = target(event);
    if (!window || !['move', 'n', 's', 'e', 'w', 'ne', 'nw', 'se', 'sw'].includes(edge) || !point(cursor) || enabled && !controls || full) return;
    drag = { window, edge, cursor, bounds: enabled ? frames.get(window) : window.getBounds() };
  });
  ipcMain.on('window-resize-move', (event, cursor) => {
    if (!drag || event.sender !== drag.window.webContents || !point(cursor)) return;
    const { bounds: b, edge, cursor: origin } = drag, dx = Math.round(cursor.x - origin.x), dy = Math.round(cursor.y - origin.y);
    if (edge === 'move') {
      if (enabled) layout(drag.window, { ...b, x: b.x + dx, y: b.y + dy });
      else drag.window.setPosition(b.x + dx, b.y + dy);
      return;
    }
    const minimum = enabled ? [220, 220] : smallest;
    const width = Math.max(minimum[0], Math.min(6000, b.width + (edge.includes('e') ? dx : edge.includes('w') ? -dx : 0)));
    const height = Math.max(minimum[1], Math.min(4000, b.height + (edge.includes('s') ? dy : edge.includes('n') ? -dy : 0)));
    const bounds = { x: b.x + (edge.includes('w') ? b.width - width : 0), y: b.y + (edge.includes('n') ? b.height - height : 0), width, height };
    if (enabled) layout(drag.window, bounds); else setWindowBounds(drag.window, bounds);
  });
  ipcMain.on('window-resize-end', event => { if (drag && event.sender === drag.window.webContents) { drag = undefined; persist(); } });
  win.on('move', () => { if (!enabled) persist(); });
  win.on('resize', () => { if (!enabled) persist(); });
  win.on('close', () => { persist(); shuttingDown = true; });
  win.webContents.once('did-finish-load', () => {
    restoring = false; makeTray();
    const desktop = saved.view !== 'stage';
    if (desktop) setMode(true);
    if (saved.second === true) { addDancer(); if (!desktop) setMode(false); }
    if (!desktop) { if (saved.full === true) setFull(true); win.show(); }
    if (enabled && saved.controls === false) setLocked(true);
    send(); controller.open();
  });
  win.on('blur', () => { if (drag?.window === win) drag = undefined; });
  win.on('closed', () => { clearInterval(topTimer); clearInterval(pointerTimer); companion?.destroy(); controller.destroy(); settings.destroy(); if (shortcut) globalShortcut.unregister(accelerator); tray?.destroy(); });
};
