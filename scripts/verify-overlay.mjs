import { _electron as electron } from 'playwright';
import { writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [], checks = [];
try {
  const page = await app.firstWindow();
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  await page.evaluate(() => window.__afterglow.stage.ready);
  const studioBounds = await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0].getBounds());
  await page.locator('#window-maximize').click();
  const expanded = await app.evaluate(({ BrowserWindow, screen }) => { const w = BrowserWindow.getAllWindows()[0]; return { actual: w.getBounds(), expected: screen.getDisplayMatching(w.getBounds()).workArea }; });
  assert.deepEqual(expanded.actual, expanded.expected);
  await page.locator('#window-maximize').click();
  assert.deepEqual(await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0].getBounds()), studioBounds);
  await page.locator('#window-minimize').click();
  assert.equal(await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0].isMinimized()), true);
  await app.evaluate(({ BrowserWindow }) => { const w = BrowserWindow.getAllWindows()[0]; w.restore(); w.focus(); });
  checks.push('Frameless studio caption maximizes, restores and minimizes the window');
  await page.locator('#demo-track').selectOption('tNHXDNaNqsU'); await page.locator('#demo').click();
  await page.waitForFunction(() => window.__afterglow.getAnalysis());
  await page.evaluate(() => window.__afterglow.audio.seek(40));
  // Retain the registered callback so the automated test can exercise recovery
  // without sending system-wide keys into an unrelated foreground application.
  await app.evaluate(({ globalShortcut }) => {
    const register = globalShortcut.register.bind(globalShortcut);
    globalShortcut.register = (key, callback) => {
      globalThis.overlayRecovery = callback;
      return register(key, callback);
    };
  });
  const original = await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0].getBounds());
  await page.locator('#play').click();
  await page.locator('#overlay-open').click();
  await page.waitForFunction(() => window.__afterglow.stage.overlayMode);
  const mode = await page.evaluate(() => window.desktop.windowMode()); assert.ok(mode.enabled);
  const native = await app.evaluate(({ BrowserWindow }) => { const w = BrowserWindow.getAllWindows()[0]; return { top: w.isAlwaysOnTop(), background: w.getBackgroundColor(), bounds: w.getBounds(), shadow: w.hasShadow() }; });
  assert.ok(native.top); assert.ok(['#000000', '#00000000'].includes(native.background)); assert.equal(native.shadow, false);
  await page.waitForFunction(() => window.__afterglow.audio.time > 41);
  await page.locator('#overlay-play').click();
  const time = await page.evaluate(() => window.__afterglow.audio.time);
  checks.push('Same song keeps playing when entering transparent always-on-top mode');
  // Exercise the actual corner pointer handlers and native setBounds bridge.
  const handle = await page.locator('.resize-se').boundingBox();
  await page.mouse.move(handle.x + 4, handle.y + 4); await page.mouse.down();
  // Shrink inward so this also works when the overlay begins near a screen edge.
  await page.mouse.move(handle.x - 86, handle.y - 56); await page.mouse.up();
  const resized = (await page.evaluate(() => window.desktop.windowMode())).frame;
  assert.ok(resized.width < mode.frame.width - 50, JSON.stringify({ native, resized }));
  assert.ok(resized.height < mode.frame.height - 25);
  checks.push('Corner dragging resizes the dancer frame within the transparent desktop surface');
  const pixels = await page.evaluate(() => {
    const { stage, audio, getAnalysis, sampleAt } = window.__afterglow;
    stage.render(audio.time, sampleAt(getAnalysis(), audio.time));
    const gl = stage.renderer.getContext(), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
    const data = new Uint8Array(w * h * 4); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, data);
    let clear = 0, solid = 0, soft = 0;
    for (let i = 3; i < data.length; i += 4) { if (data[i] === 0) clear++; else if (data[i] > 240) solid++; else soft++; }
    return { clear, solid, soft, total: w * h, corners: [3, (w - 1) * 4 + 3, (h - 1) * w * 4 + 3, (w * h - 1) * 4 + 3].map(i => data[i]), glError: gl.getError() };
  });
  assert.ok(pixels.clear > pixels.total * .1, JSON.stringify(pixels)); assert.ok(pixels.solid > 100, JSON.stringify(pixels)); assert.ok(pixels.soft > 1000); assert.equal(pixels.glError, 0);
  checks.push('GPU output has transparent empty pixels, solid performer pixels and translucent glow');
  await page.locator('#overlay-content').selectOption('performer');
  await page.waitForFunction(() => !window.__afterglow.stage.portal.visible);
  await page.locator('#overlay-clean').click();
  const clean = await page.evaluate(() => window.desktop.windowMode()); assert.ok(clean.clickThrough); assert.equal(clean.controls, false);
  assert.equal(await page.locator('#overlay-toolbar').isVisible(), false); assert.equal(await page.locator('.topbar').isVisible(), false);
  await page.screenshot({ path: 'artifacts/overlay-clean.png', omitBackground: true });
  // Native capture inspects the final window surface, not just CSS / canvas.
  const surface = await app.evaluate(async ({ BrowserWindow }) => {
    const image = await BrowserWindow.getAllWindows()[0].capturePage(), bytes = image.getBitmap(); let clear = 0, solid = 0;
    for (let i = 3; i < bytes.length; i += 4) { if (bytes[i] === 0) clear++; if (bytes[i] > 240) solid++; }
    return { clear, solid, total: bytes.length / 4, png: image.toPNG().toString('base64') };
  });
  await writeFile('artifacts/overlay-native.png', Buffer.from(surface.png, 'base64')); delete surface.png;
  assert.ok(surface.clear > surface.total * .5, JSON.stringify(surface)); assert.ok(surface.solid > 1000);
  checks.push('Clean capture hides all UI, enables click-through, and the native window retains alpha');
  const desktopComposite = await app.evaluate(async ({ BrowserWindow, desktopCapturer, screen }) => {
    const overlay = BrowserWindow.getAllWindows()[0], bounds = overlay.getBounds(), display = screen.getDisplayMatching(bounds);
    const underlay = new BrowserWindow({ ...bounds, frame: false, backgroundColor: '#208060', show: false, webPreferences: { sandbox: true } });
    try {
      await underlay.loadURL('data:text/html,<html style="background:%23208060"><body></body></html>'); underlay.showInactive(); overlay.showInactive();
      await new Promise(resolve => setTimeout(resolve, 350));
      const sources = await desktopCapturer.getSources({ types: ['screen'], thumbnailSize: { width: display.size.width * display.scaleFactor, height: display.size.height * display.scaleFactor } });
      const source = sources.find(s => s.display_id === String(display.id));
      const ratio = source.thumbnail.getSize().width / display.size.width;
      const image = source.thumbnail.crop({ x: Math.round((bounds.x - display.bounds.x) * ratio), y: Math.round((bounds.y - display.bounds.y) * ratio), width: Math.round(bounds.width * ratio), height: Math.round(bounds.height * ratio) });
      const pixels = image.getBitmap(); let background = 0;
      for (let i = 0; i < pixels.length; i += 4) if (Math.abs(pixels[i] - 96) < 10 && Math.abs(pixels[i + 1] - 128) < 10 && Math.abs(pixels[i + 2] - 32) < 10) background++;
      return { background, total: pixels.length / 4, png: image.toPNG().toString('base64') };
    } finally { underlay.destroy(); }
  });
  await writeFile('artifacts/overlay-desktop-composite.png', Buffer.from(desktopComposite.png, 'base64')); delete desktopComposite.png;
  assert.ok(desktopComposite.background > desktopComposite.total * .5, JSON.stringify(desktopComposite));
  assert.ok(desktopComposite.background < desktopComposite.total - 1000, 'Desktop capture omitted the performer');
  checks.push('Desktop screen capture shows the dancer over a separate application background');
  await app.evaluate(() => globalThis.overlayRecovery());
  await page.waitForFunction(() => !document.documentElement.classList.contains('overlay-clean'));
  assert.equal((await page.evaluate(() => window.desktop.windowMode())).clickThrough, false);
  await page.locator('#overlay-content').selectOption('scene');
  await page.screenshot({ path: 'artifacts/overlay-controls.png', omitBackground: true });
  await page.locator('#overlay-studio').click();
  await page.waitForFunction(() => !window.__afterglow.stage.overlayMode);
  const restored = await app.evaluate(({ BrowserWindow }) => { const w = BrowserWindow.getAllWindows()[0]; return { top: w.isAlwaysOnTop(), bounds: w.getBounds() }; });
  assert.equal(restored.top, false); assert.deepEqual(restored.bounds, original);
  assert.equal(await page.evaluate(() => window.__afterglow.audio.time), time);
  checks.push('Registered recovery callback restores controls; studio restores bounds, playback position and normal stacking');
  await page.locator('#overlay-open').click(); await page.keyboard.press('Escape');
  await page.waitForFunction(() => !window.__afterglow.stage.overlayMode);
  checks.push('Escape returns to the studio'); assert.deepEqual(errors, []);
  await writeFile('artifacts/overlay-verification.json', JSON.stringify({ checks, native, resized, pixels, surface, desktopComposite, restored, errors }, null, 2));
  console.log(JSON.stringify({ checks, native, resized, pixels, surface, desktopComposite, errors }));
} finally { await app.close(); }
