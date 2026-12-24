import { _electron as electron } from 'playwright';
import { addDancer, control, dancerWindow, loadSong, setView } from './app-windows.mjs';
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE; delete env.AFTERGLOW_DEV_URL;
await mkdir('artifacts/smooth', { recursive: true });
const app = await electron.launch({ args: ['.', '--verify'], env });
const checks = [], errors = [];
try {
  const page = await dancerWindow(app);
  page.on('pageerror', e => errors.push(e.message));
  await page.waitForFunction(() => window.__afterglow?.live?.running, null, { timeout: 20000 });
  assert.equal(await control(page, '#live-source').inputValue(), 'system');
  await page.evaluate(() => window.__afterglow.stage.ready);
  assert.equal(await page.evaluate(() => window.__afterglow.stage.settings.quality), 'auto');
  await page.waitForFunction(() => window.__afterglow.live.analyzer.total > 4096);
  checks.push('System audio starts and receives real loopback samples without any user gesture');

  // A saved microphone must not be opened automatically on next launch.
  await page.evaluate(() => localStorage.setItem('afterglow.preferences.v1.liveSource', JSON.stringify('default')));
  await page.reload();
  await page.waitForFunction(() => window.__afterglow?.live.running);
  assert.equal(await control(page, '#live-source').inputValue(), 'system');
  await page.evaluate(() => window.__afterglow.stage.ready);
  checks.push('Reload defaults to system audio even with a saved microphone');

  // Failure remains actionable; canceled async requests cannot revive capture.
  await control(page, '#live-toggle').click();
  await page.evaluate(() => {
    window.__displayMedia = navigator.mediaDevices.getDisplayMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getDisplayMedia = async () => { throw new DOMException('Test denial', 'NotAllowedError'); };
  });
  await control(page, '#live-toggle').click();
  await page.waitForFunction(() => /not allowed to listen/.test(document.querySelector('#toast').textContent));
  assert.equal(await control(page, '#live-toggle').isDisabled(), false); assert.equal(await control(page, '#live-toggle').isChecked(), false);
  assert.equal(await page.evaluate(() => window.__afterglow.live.running), false);
  await page.evaluate(async () => {
    const context = new AudioContext(), destination = context.createMediaStreamDestination();
    navigator.mediaDevices.getDisplayMedia = () => new Promise(resolve => { window.__resolveCapture = () => resolve(destination.stream); });
    const start = window.__afterglow.goLive();
    window.__afterglow.stopLive(); window.__resolveCapture(); await start;
    window.__canceledTracks = destination.stream.getTracks().every(t => t.readyState === 'ended');
    await context.close(); navigator.mediaDevices.getDisplayMedia = window.__displayMedia;
  });
  assert.equal(await page.evaluate(() => !window.__afterglow.isLive() && !window.__afterglow.live.running && window.__canceledTracks), true);
  await control(page, '#live-toggle').click();
  await page.waitForFunction(() => window.__afterglow.isLive());
  checks.push('Capture denial recovers; canceling a pending start releases its tracks');

  // Disconnect the real track through its ended callback, then reconnect.
  await page.evaluate(() => {
    const track = window.__afterglow.live.stream.getAudioTracks()[0];
    track.dispatchEvent(new Event('ended'));
  });
  assert.equal(await page.evaluate(() => window.__afterglow.isLive()), false);
  await control(page, '#live-toggle').click();
  await page.waitForFunction(() => window.__afterglow.isLive());
  checks.push('Audio source disconnection releases capture and allows reconnection');

  await page.waitForTimeout(3000);
  await page.screenshot({ path: 'artifacts/smooth/stage.png' });

  await page.evaluate(() => {
    const s = window.__afterglow.stage; window.__originalRender = s.render; window.__draws = 0;
    s.render = function (...args) { window.__draws++; return window.__originalRender.apply(this, args); };
  });
  const captured = await page.evaluate(() => window.__afterglow.live.analyzer.total);
  await app.evaluate(({ BrowserWindow }) => { globalThis.dancerWindow = BrowserWindow.getAllWindows().find(w => !/controls=1|about:blank/.test(w.webContents.getURL())); dancerWindow.minimize(); });
  await page.waitForTimeout(500);
  await page.evaluate(() => { window.__draws = 0; });
  await page.waitForTimeout(1200);
  assert.ok(await page.evaluate(() => window.__draws <= 7), 'Minimized render work was not reduced');
  assert.ok(await page.evaluate(n => window.__afterglow.live.analyzer.total > n, captured), 'Minimizing stopped audio capture');
  await app.evaluate(() => dancerWindow.restore());
  await page.evaluate(() => { window.__draws = 0; });
  await page.waitForTimeout(1200);
  assert.ok(await page.evaluate(() => window.__draws > 45), 'Visible rendering did not resume');
  await page.evaluate(() => { window.__afterglow.stage.render = window.__originalRender; });
  checks.push('Minimizing reduces drawing to 4 FPS while capture continues; restoring resumes smooth drawing');

  await setView(page, 'desktop');
  await page.waitForFunction(() => window.__afterglow.stage.overlayMode);
  async function dragDancer(target, label) {
    await target.evaluate(() => window.__afterglow.stage.ready);
    await target.bringToFront();
    await target.waitForTimeout(250);
    const before = await target.evaluate(() => window.desktop.windowMode());
    // Stay on the current display: Playwright mouse coordinates are relative
    // to the window, whose origin changes when its surface crosses a display.
    const dx = before.frame.x < 100 ? 65 : -65;
    await target.evaluate(() => {
      window.__allocations = 0;
      const { pipeline } = window.__afterglow.stage, original = pipeline.resize;
      pipeline.resize = function (...args) { window.__allocations++; return original.apply(this, args); };
    });
    const point = await target.evaluate(() => {
      const s = window.__afterglow.stage, bone = [...s.rig.entries()].find(([key]) => /spine/i.test(key))[1].node;
      const p = bone.getWorldPosition(s.camera.position.clone()).project(s.camera), r = s.renderer.domElement.getBoundingClientRect();
      return { x: r.left + (p.x + 1) * r.width / 2, y: r.top + (1 - p.y) * r.height / 2 };
    });
    // CDP mouse input does not move the OS cursor; the overlay's native
    // click-through polling can then cancel synthetic pointer capture. Exercise
    // hit testing, renderer events, and real native placement atomically here.
    // OS pointer capture requires a separate real desktop drag check.
    await target.evaluate(({ point, dx }) => {
      const c = window.__afterglow.stage.renderer.domElement, capture = c.setPointerCapture;
      c.setPointerCapture = () => {};
      try {
        const emit = (type, x, y) => c.dispatchEvent(new PointerEvent(type, { pointerId: 1, button: 0, buttons: type === 'pointerup' ? 0 : 1, clientX: x, clientY: y, screenX: x + screenX, screenY: y + screenY }));
        emit('pointerdown', point.x, point.y);
        for (let i = 1; i <= 8; i++) emit('pointermove', point.x + dx * i / 8, point.y + 45 * i / 8);
        emit('pointerup', point.x + dx, point.y + 45);
      } finally { c.setPointerCapture = capture; }
    }, { point, dx });
    await target.waitForTimeout(300);
    const after = await target.evaluate(() => window.desktop.windowMode());
    assert.ok(Math.abs(after.frame.x - before.frame.x - dx) < 3, `${label} x: ${JSON.stringify({ before, after, point })}`);
    assert.ok(Math.abs(after.frame.y - before.frame.y - 45) < 3, `${label} y`);
    assert.equal(await target.evaluate(() => window.__allocations), 0, 'Moving must not reallocate GPU targets');
    assert.equal(await target.evaluate(() => window.__afterglow.stage.hitPerformer(4, 4)), false);
    return after;
  }
  await dragDancer(page, 'lead');
  const second = await addDancer(app, page, 'leon'); second.on('pageerror', e => errors.push(e.message));
  await second.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  await second.waitForTimeout(500);
  await dragDancer(second, 'second dancer');
  checks.push('Synthetic pointer drags on both posed dancers move native frames exactly without GPU target reallocations');
  await control(page, '#lock-dancer').check();
  const clean = await page.evaluate(() => window.desktop.windowMode());
  assert.equal(clean.clickThrough, true);
  await page.evaluate(() => {
    const c = window.__afterglow.stage.renderer.domElement;
    c.dispatchEvent(new PointerEvent('pointerdown', { button: 0, clientX: innerWidth / 2, clientY: innerHeight / 2 }));
    window.desktop.resizeStart('move', { x: 0, y: 0 }); window.desktop.resizeMove({ x: 100, y: 100 }); window.desktop.resizeEnd();
  });
  assert.deepEqual((await page.evaluate(() => window.desktop.windowMode())).frame, clean.frame);
  assert.equal((await second.evaluate(() => window.desktop.windowMode())).clickThrough, true);
  await page.evaluate(() => window.desktop.lockDancer(false));
  await control(page, '#second-dancer').uncheck();
  await setView(page, 'stage');
  checks.push('Clean capture remains click-through on both dancers and rejects drag commands');

  await loadSong(page);
  await page.waitForFunction(() => window.__afterglow.getAnalysis() && !window.__afterglow.isLive(), null, { timeout: 60000 });
  await control(page, '#play').click();
  await page.waitForFunction(() => window.__afterglow.audio.time > .3);
  await control(page, '#live-toggle').click();
  await page.waitForFunction(() => window.__afterglow.isLive());
  await control(page, '#live-toggle').click();
  assert.equal(await control(page, '#play').isDisabled(), false);
  assert.equal(await page.evaluate(() => window.__afterglow.audio.playing), false);
  checks.push('Import leaves live mode; file playback and returning from live preserve the track');
  assert.deepEqual(errors, []);
  const result = { checks, errors };
  await writeFile('artifacts/smooth/verification.json', JSON.stringify(result, null, 2));
  console.log(JSON.stringify(result));
} finally { await app.close(); }
