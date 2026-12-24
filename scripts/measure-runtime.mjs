import { _electron as electron } from 'playwright';
import { control, dancerWindow } from './app-windows.mjs';
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';

const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE; delete env.AFTERGLOW_DEV_URL;
const label = process.argv[2] || 'current';
await mkdir('artifacts/performance', { recursive: true });
const app = await electron.launch({ args: ['.', '--verify'], env });
try {
  const page = await dancerWindow(app);
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  await page.evaluate(() => window.__afterglow.stage.ready);
  if (!await page.evaluate(() => window.__afterglow.isLive())) await control(page, '#live-toggle').click();
  await page.waitForFunction(() => window.__afterglow.isLive());
  await app.evaluate(({ BrowserWindow }) => { const window = BrowserWindow.getAllWindows().find(w => !/controls=1|about:blank/.test(w.webContents.getURL())); window.restore(); window.show(); window.focus(); });
  await page.waitForFunction(() => !document.hidden);
  await page.waitForTimeout(1500);
  await page.screenshot({ path: `artifacts/performance/${label}.png` });
  const report = await page.evaluate(async () => {
    const s = window.__afterglow.stage, original = s.render;
    const gl = s.renderer.getContext(), ext = gl.getExtension('EXT_disjoint_timer_query_webgl2');
    const cpu = [], gpu = [], intervals = [], pending = []; let previous = 0;
    const mutations = { count: 0 };
    const observer = new MutationObserver(records => { mutations.count += records.length; });
    observer.observe(window.__afterglow.control('#app'), { subtree: true, childList: true, characterData: true, attributes: true });
    s.render = function (...args) {
      const now = performance.now(); if (previous) intervals.push(now - previous); previous = now;
      const q = ext && gl.createQuery(); if (q) gl.beginQuery(ext.TIME_ELAPSED_EXT, q);
      const start = performance.now(); original.apply(this, args); cpu.push(performance.now() - start);
      if (q) { gl.endQuery(ext.TIME_ELAPSED_EXT); pending.push(q); }
      while (pending.length && gl.getQueryParameter(pending[0], gl.QUERY_RESULT_AVAILABLE)) {
        const done = pending.shift(); if (!gl.getParameter(ext.GPU_DISJOINT_EXT)) gpu.push(gl.getQueryParameter(done, gl.QUERY_RESULT) / 1e6); gl.deleteQuery(done);
      }
    };
    await new Promise(resolve => setTimeout(resolve, 7000));
    s.render = original; observer.disconnect(); pending.forEach(q => gl.deleteQuery(q));
    const stats = a => { a = a.slice(20).sort((a, b) => a - b); return { mean: a.reduce((a, b) => a + b, 0) / a.length, p95: a[Math.floor(a.length * .95)], samples: a.length }; };
    return { quality: s.settings.quality, dpr: s.renderer.getPixelRatio(), dancers: s.pipeline.heroRatio, renderer: s.rendererName, viewport: [innerWidth, innerHeight], cpu: stats(cpu), gpu: stats(gpu), interval: stats(intervals), mutations: mutations.count, live: window.__afterglow.isLive(), hidden: document.hidden, glError: gl.getError() };
  });
  assert.ok(!report.hidden && report.cpu.samples >= 200 && report.interval.samples >= 200, `Benchmark did not collect enough visible frames: ${JSON.stringify(report)}`);
  assert.equal(report.glError, 0);
  await writeFile(`artifacts/performance/${label}.json`, JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report));
} finally { await app.close(); }
