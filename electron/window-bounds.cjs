// DWM materials can add a small non-client inset on scaled displays. Restore
// the measured outer rectangle, so reopening never grows a window by that inset.
module.exports = function setWindowBounds(win, target) {
  const request = { ...target };
  for (let attempt = 0; attempt < 3; attempt++) {
    win.setBounds(request);
    const actual = win.getBounds();
    if (['x', 'y', 'width', 'height'].every(key => Math.abs(actual[key] - target[key]) < 1)) break;
    for (const key of ['x', 'y', 'width', 'height']) request[key] += target[key] - actual[key];
  }
};
