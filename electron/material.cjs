// Native Windows 11 acrylic for the studio; transparent overlays must have no backdrop.
module.exports = function setStudioMaterial(win, studio) {
  if (process.platform !== 'win32' || Number(require('node:os').release().split('.')[2]) < 22621) return;
  try {
    win.setBackgroundMaterial(studio ? 'acrylic' : 'none');
    // Electron resets the native background to white when changing material.
    // The compositor must retain alpha for both acrylic and dancer overlays.
    win.setBackgroundColor('#00000000');
  }
  catch { /* The CSS surface also works on systems without Windows materials. */ }
};
