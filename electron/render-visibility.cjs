module.exports = function renderVisibility(win) {
  const send = () => { if (!win.isDestroyed()) win.webContents.send('render-visible', win.isVisible() && !win.isMinimized()); };
  for (const event of ['show', 'hide', 'minimize', 'restore']) win.on(event, send);
};
