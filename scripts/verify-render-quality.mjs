import { _electron as electron } from 'playwright';
import { dancerWindow, setView } from './app-windows.mjs';
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';

const baseline = process.argv.includes('--baseline');
const label = baseline ? 'before' : 'after';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE; delete env.AFTERGLOW_DEV_URL;
await mkdir('artifacts/render-quality', { recursive: true });
const app = await electron.launch({ args: ['.', '--verify'], env });
const reports = [], errors = [];
try {
  const page = await dancerWindow(app);
  page.on('pageerror', error => errors.push(error.message));
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  await page.evaluate(() => window.__afterglow.stage.ready);
  await page.evaluate(() => {
    const a = window.__afterglow; a.stopLive();
    const s = a.stage; window.__drawQuality = s.render.bind(s); s.render = () => {};
    s.settings.camera = 'locked'; s.settings.finish = 'off'; s.settings.motion = 0;
  });
  for (const mode of ['studio', 'overlay']) {
    if (mode === 'overlay') await setView(page, 'desktop');
    await page.setViewportSize(mode === 'overlay' ? { width: 4096, height: 1152 } : { width: 1600, height: 1000 });
    await page.evaluate(mode => {
      const s = window.__afterglow.stage;
      if (mode === 'overlay') {
        s.overlayFrame = { x: 1700, y: 80, width: 600, height: 850 };
        s.overlayPerformerOnly = true; document.documentElement.classList.add('dancer-locked');
      }
      s.resize();
    }, mode);
    for (const character of ['spider-man-bnd', 'grace']) {
      await page.evaluate(id => window.__afterglow.stage.loadCharacter(id), character);
      // Scenery still compiling in the background would swap in between the two pictures.
      await page.waitForFunction(() => window.__afterglow.stage.scenery.prepared === window.__afterglow.stage.scenery.worlds.length);
      // The first pictures after a character loads round a few channels differently, whatever the quality.
      for (let i = 0; i < 4; i++) { await page.evaluate(() => { window.__drawQuality(3); window.__drawQuality(3); }); await page.waitForTimeout(150); }
      const snapshots = [];
      for (const quality of ['auto', 'ultra']) {
        const report = await page.evaluate(quality => {
          const s = window.__afterglow.stage; s.settings.quality = quality; s.resize();
          window.__drawQuality(3); window.__drawQuality(3);
          const gl = s.renderer.getContext(), width = gl.drawingBufferWidth, height = gl.drawingBufferHeight;
          const pixels = new Uint8Array(width * height * 4); gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
          let changedChannels = null, maxDifference = 0, solid = 0, clear = 0, invalidPremultiplied = 0;
          if (quality === 'auto') window.__qualityPixels = pixels;
          else if (window.__qualityPixels.length === pixels.length) {
            changedChannels = 0;
            for (let i = 0; i < pixels.length; i++) if (pixels[i] !== window.__qualityPixels[i]) {
              changedChannels++; maxDifference = Math.max(maxDifference, Math.abs(pixels[i] - window.__qualityPixels[i]));
            }
          }
          for (let i = 0; i < pixels.length; i += 4) {
            if (pixels[i + 3] === 0) clear++;
            if (pixels[i + 3] > 240) solid++;
            if (s.overlayMode && Math.max(pixels[i], pixels[i + 1], pixels[i + 2]) > pixels[i + 3] + 1) invalidPremultiplied++;
          }
          return { quality, ratio: s.renderer.getPixelRatio(), dancers: s.pipeline.heroRatio, width, height, samples: s.pipeline.hero.samples,
            shadow: s.key.shadow.mapSize.x, changedChannels, maxDifference, solid, clear, invalidPremultiplied, glError: gl.getError() };
        }, quality);
        snapshots.push(report);
        await page.screenshot({ path: `artifacts/render-quality/${label}-${mode}-${character}-${quality}.png`, omitBackground: true,
          ...(mode === 'overlay' ? { clip: { x: 1700, y: 80, width: 600, height: 850 } } : {}) });
        assert.equal(report.glError, 0); assert.ok(report.solid > 1000);
        if (mode === 'overlay') { assert.ok(report.clear > report.width * report.height / 2); assert.equal(report.invalidPremultiplied, 0); }
      }
      if (!baseline) {
        for (const field of ['ratio', 'width', 'height', 'samples', 'shadow']) assert.equal(snapshots[0][field], snapshots[1][field], `Auto lost ${field} quality in ${mode}`);
        // Newly allocated HDR targets can round a handful of channels by 1/255.
        assert.ok(snapshots[1].changedChannels <= snapshots[1].width * snapshots[1].height * .00001, `Auto no longer matches Ultra for ${character} in ${mode}: ${snapshots[1].changedChannels} channels, by up to ${snapshots[1].maxDifference}`);
        assert.ok(snapshots[1].maxDifference <= 1);
      }
      reports.push({ mode, character, snapshots });
    }
  }
  assert.deepEqual(errors, []);
  await writeFile(`artifacts/render-quality/${label}.json`, JSON.stringify({ reports, errors }, null, 2));
  console.log(JSON.stringify({ reports, errors }));
} finally { await app.close(); }
