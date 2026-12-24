import { _electron as electron } from 'playwright';
import { control, dancerWindow, loadSong, setView } from './app-windows.mjs';
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
await mkdir('artifacts/overlay-spill', { recursive: true });
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [];
try {
  const page = await dancerWindow(app); page.on('pageerror', e => errors.push(e.message));
  await page.waitForFunction(() => window.__afterglow?.stage?.model); await page.evaluate(() => window.__afterglow.stage.ready);
  await loadSong(page); await page.waitForFunction(() => !window.__afterglow.isLive() && window.__afterglow.getAnalysis());
  await setView(page, 'desktop');
  await page.evaluate(async () => {
    const f = (await window.desktop.windowMode()).frame;
    window.desktop.resizeStart('move', {x: 0, y: 0}); window.desktop.resizeMove({x: 700 - f.x, y: 300 - f.y}); window.desktop.resizeEnd();
    window.desktop.resizeStart('se', {x: 0, y: 0}); window.desktop.resizeMove({x: 220 - f.width, y: 600 - f.height}); window.desktop.resizeEnd();
  });
  await page.waitForFunction(() => window.__afterglow.stage.overlayFrame?.width === 220);
  const reports = [];
  for (const mode of ['performer', 'soft', 'scene', 'portal']) {
    await control(page, '#overlay-content').selectOption(mode);
    const report = await page.evaluate(mode => {
      const {stage, sampleAt, getAnalysis, audio} = window.__afterglow;
      const burst = stage.spectacle.plan.events.find(e => e.type === 'burst');
      const t = burst.time + burst.duration * .85; audio.seek(t);
      stage.render(t, sampleAt(getAnalysis(), t));
      const gl = stage.renderer.getContext(), width = gl.drawingBufferWidth, height = gl.drawingBufferHeight, f = stage.overlayFrame;
      const data = new Uint8Array(width * height * 4); gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, data);
      const sx = width / innerWidth, sy = height / innerHeight;
      let outside = 0, inside = 0, farthest = 0;
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
        if (data[(y * width + x) * 4 + 3] < 2) continue;
        const px = x / sx, py = innerHeight - y / sy;
        const distance = Math.max(f.x - px, px - f.x - f.width, f.y - py, py - f.y - f.height);
        if (distance > 4) { outside++; farthest = Math.max(farthest, distance); } else inside++;
      }
      // A patch of the chest, wherever the dance has taken it.
      const chest = stage.rig.get('spine2') ?? stage.rig.get('spine1') ?? stage.rig.get('spine'), point = chest.node.getWorldPosition(stage.camera.position.clone()).project(stage.camera);
      const patch = new Uint8Array(9 * 9 * 4), torso = [0, 0, 0, 0];
      gl.readPixels(Math.floor((point.x+1)*.5*width)-4,Math.floor((point.y+1)*.5*height)-4,9,9,gl.RGBA,gl.UNSIGNED_BYTE,patch);
      for (let i = 0; i < patch.length; i++) torso[i % 4] += patch[i] / 81;
      return {mode, outside, inside, farthest, torso:[...torso], frame:f, canvas:{width:innerWidth,height:innerHeight}, glError:gl.getError()};
    }, mode);
    assert.equal(report.glError, 0); assert.ok(report.inside > 500);
    assert.ok(report.torso[3] > 200 && Math.max(...report.torso.slice(0, 3)) > 30, `Effects must not black out the dancer through invalid bloom values: ${JSON.stringify(report)}`);
    if (mode === 'portal') { assert.ok(report.outside > 1000, JSON.stringify(report)); assert.ok(report.farthest > 100); }
    if (mode === 'soft' || mode === 'scene') assert.ok(report.outside > 0, JSON.stringify(report));
    reports.push(report);
    await page.screenshot({path:`artifacts/overlay-spill/${mode}.png`,omitBackground:true}); await page.screenshot({path:`artifacts/overlay-spill/${mode}-detail.png`,clip:{x:400,y:200,width:900,height:900},omitBackground:true});
  }
  // Observe actual native mouse-ignore calls while moving the sampled cursor
  // across the frame. This verifies that the full-display canvas is passive
  // outside the controls, and all of it is passive in clean capture.
  const native = await app.evaluate(({BrowserWindow,screen}) => {
    const w = BrowserWindow.getAllWindows().find(w => !/controls=1|about:blank/.test(w.webContents.getURL()));
    globalThis.realCursor = screen.getCursorScreenPoint.bind(screen);
    globalThis.testCursor = {x:w.getBounds().x+20,y:w.getBounds().y+20};
    screen.getCursorScreenPoint = () => globalThis.testCursor;
    const setIgnore = w.setIgnoreMouseEvents.bind(w);
    w.setIgnoreMouseEvents = (value, options) => { globalThis.lastIgnore = value; setIgnore(value,options); };
    return w.getBounds();
  });
  // Force a transition even when the real cursor was already outside.
  await app.evaluate(({},b) => { globalThis.testCursor={x:b.x+710,y:b.y+310}; },native);
  await page.waitForTimeout(80);
  assert.equal(await app.evaluate(()=>globalThis.lastIgnore),false);
  await app.evaluate(({},b) => { globalThis.testCursor={x:b.x+20,y:b.y+20}; },native);
  await page.waitForTimeout(80);
  assert.equal(await app.evaluate(()=>globalThis.lastIgnore),true);
  await control(page, '#lock-dancer').check();
  await app.evaluate(({},b) => { globalThis.testCursor={x:b.x+710,y:b.y+310}; },native);
  await page.waitForTimeout(80);
  assert.equal(await app.evaluate(()=>globalThis.lastIgnore),true);
  await app.evaluate(({screen})=>{screen.getCursorScreenPoint=globalThis.realCursor;});
  assert.deepEqual(errors, []);
  await writeFile('artifacts/overlay-spill/results.json',JSON.stringify({reports,nativeClickThrough:true,errors},null,2));
  console.log(JSON.stringify({reports,nativeClickThrough:true,errors}));
} finally { await app.close(); }
