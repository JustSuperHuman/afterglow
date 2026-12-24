// Frame-cost benchmark: CPU milliseconds per part of a frame, whole-frame GPU
// milliseconds and garbage made, for a few casts. Renders offscreen on the real
// GPU, so no window opens. Scenarios run one after another: side by side they
// would compete for the GPU and spoil the numbers.
//
//   node scripts/benchmark.mjs [--only solo,backups] [--frames 240] [--out file.json]
//        [--bundle folder]   measure an earlier bundle instead of the current source
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { bundleApp, launchBrowser, loadSong, openStudio, serveApp } from './app-harness.mjs';

const arg = (name, fallback) => { const i = process.argv.indexOf(`--${name}`); return i > 0 ? process.argv[i + 1] : fallback; };
const frames = Number(arg('frames', 240)), out = arg('out', 'artifacts/benchmark.json');
const song = arg('song', 'FNbh2mRdyUs.m4a'), only = arg('only', '').split(',').filter(Boolean);
const scenarios = [
  { name: 'solo', character: 'chibi-idle' },
  { name: 'detailed', character: 'claudia' },
  { name: 'backups', character: 'claudia', backups: 'lead' },
  { name: 'crew', character: 'claudia', backups: 'lead', crew: true },
  // Desktop overlay across a 1440p display: the largest surface the app draws.
  { name: 'overlay', character: 'claudia', backups: 'lead', overlay: true, size: [2560, 1440] },
  // Live input: audio arrives as it plays and the dance is replanned on the fly.
  { name: 'live', character: 'claudia', backups: 'lead', live: true },
].filter(s => !only.length || only.includes(s.name));

const server = await serveApp(path.resolve(arg('bundle', '') || await bundleApp()));
const browser = await launchBrowser('--enable-precise-memory-info', '--js-flags=--expose-gc');
const results = {};

/** Stream the song into the live analyzer frame by frame, replanning as the studio does, and time every frame. */
async function live(page, scenario) {
  return page.evaluate(async ({ scenario, song }) => {
    const { stage, live: input, sampleAt } = window.__afterglow;
    if (stage.characterId !== scenario.character) await stage.loadCharacter(scenario.character);
    stage.settings.backupDancers = scenario.backups; stage.settings.marshmallowMode = false;
    const context = new OfflineAudioContext(1, 1, 11025), decoded = await context.decodeAudioData(await (await fetch(`./audio/${song}`)).arrayBuffer()), samples = decoded.getChannelData(0);
    const analyzer = input.analyzer; analyzer.reset?.();
    // Reach a settled tempo and the first drops without drawing.
    const warm = 112; for (let i = 0; i < warm * 11025; i += 1024) analyzer.push(samples.subarray(i, i + 1024));
    let version = -1, planned = -Infinity, replans = 0; const all = [], plans = [];
    for (let i = 0; i < 60 * 14; i++) {
      const at = Math.floor((warm + i / 60) * 11025), t = performance.now();
      analyzer.push(samples.subarray(at, Math.floor((warm + (i + 1) / 60) * 11025))); analyzer.refresh();
      const time = analyzer.time - .06;
      if (analyzer.version !== version && (analyzer.urgent || i / 60 - planned > .4)) {
        const p = performance.now(); analyzer.snapshot(time); version = analyzer.version; planned = i / 60; stage.planChoreography(analyzer.data); plans.push(performance.now() - p); replans++;
      }
      window.__draw(time, sampleAt(analyzer.data, time, 8)); all.push(performance.now() - t);
      if (i % 4 === 3) await new Promise(r => requestAnimationFrame(r));
    }
    const at = (list, p) => +[...list].sort((a, b) => a - b)[Math.min(list.length - 1, Math.floor(list.length * p))]?.toFixed(2);
    return { replans, planMs: { median: at(plans, .5), worst: at(plans, 1) }, frame: { median: at(all, .5), p99: at(all, .99), worst: at(all, 1) }, over8ms: all.filter(v => v > 8.3).length, over16ms: all.filter(v => v > 16.6).length };
  }, { scenario, song });
}
try {
  const { page, errors } = await openStudio(browser, server.url);
  const started = Date.now();
  await loadSong(page, song);
  results.analysisSeconds = (Date.now() - started) / 1000;
  for (const scenario of scenarios) {
    const [width, height] = scenario.size ?? [1600, 1000];
    await page.setViewportSize({ width, height });
    if (scenario.live) { results.live = await live(page, scenario); console.log('live', JSON.stringify(results.live)); continue; }
    results[scenario.name] = await page.evaluate(async ({ scenario, frames }) => {
      const { stage, getAnalysis } = window.__afterglow, data = getAnalysis();
      const started = performance.now();
      if (stage.characterId !== scenario.character) await stage.loadCharacter(scenario.character);
      const planStart = performance.now(); stage.planChoreography(data); const planMs = performance.now() - planStart;
      if (stage.overlayMode !== !!scenario.overlay) {
        document.documentElement.classList.toggle('overlay-mode', !!scenario.overlay);
        stage.overlayFrame = scenario.overlay ? { x: innerWidth - 700, y: innerHeight - 900, width: 640, height: 820 } : undefined;
        stage.setOverlay(!!scenario.overlay);
      }
      stage.settings.backupDancers = scenario.backups ?? 'off'; stage.settings.marshmallowMode = !!scenario.crew;
      const render = t => window.__render(t);
      const settled = () => (!scenario.backups || stage.backupStatus.state === 'ready') && (!scenario.crew || stage.crewStatus.state === 'ready');
      do { render(0); await new Promise(r => setTimeout(r, 50)); } while (!settled());
      const loadMs = performance.now() - started;
      // Busiest stretch: everyone is on stage after the third drop.
      const drops = data.cues.filter(c => c.type === 'impact').map(c => c.time), start = (drops[2] ?? drops.at(-1) ?? data.duration * .5) + 5;
      for (let i = 0; i < 30; i++) render(start - .5 + i / 60);
      const parts = {}, wrap = (owner, method, label) => {
        const own = Object.prototype.hasOwnProperty.call(owner, method), original = owner[method];
        owner[method] = function (...args) { const t = performance.now(); try { return original.apply(this, args); } finally { parts[label] = (parts[label] ?? 0) + performance.now() - t; } };
        return () => { if (own) owner[method] = original; else delete owner[method]; };
      };
      const undo = [wrap(stage, 'updateHair', 'lead'), wrap(stage, 'updateBackups', 'backups'), wrap(stage, 'updateCrew', 'crew'), wrap(stage, 'updateHandTrails', 'trails'), wrap(stage.spectacle, 'update', 'effects'), wrap(stage.pipeline, 'render', 'submit')];
      const gl = stage.renderer.getContext(), timer = gl.getExtension('EXT_disjoint_timer_query_webgl2');
      const cpu = [], queries = [];
      globalThis.gc?.(); const heap = performance.memory?.usedJSHeapSize ?? 0; let grown = 0, last = heap;
      for (let i = 0; i < frames; i++) {
        const query = timer && gl.createQuery(); if (query) gl.beginQuery(timer.TIME_ELAPSED_EXT, query);
        const t = performance.now(); render(start + i / 60); cpu.push(performance.now() - t);
        if (query) { gl.endQuery(timer.TIME_ELAPSED_EXT); queries.push(query); }
        const now = performance.memory?.usedJSHeapSize ?? 0; if (now > last) grown += now - last; last = now;
        // Keep the queue short, as a paced app would.
        if (i % 4 === 3) await new Promise(r => requestAnimationFrame(r));
      }
      undo.forEach(f => f());
      gl.finish(); const gpu = [];
      for (const query of queries) { for (let i = 0; i < 100 && !gl.getQueryParameter(query, gl.QUERY_RESULT_AVAILABLE); i++) await new Promise(r => setTimeout(r, 4)); gpu.push(gl.getQueryParameter(query, gl.QUERY_RESULT) / 1e6); gl.deleteQuery(query); }
      const at = (list, p) => +[...list].sort((a, b) => a - b)[Math.min(list.length - 1, Math.floor(list.length * p))]?.toFixed(3);
      return { canvas: [stage.renderer.domElement.width, stage.renderer.domElement.height], bones: stage.rig.size, triangles: stage.renderer.info.render.triangles, calls: stage.drawCalls, planMs: +planMs.toFixed(1), loadMs: Math.round(loadMs),
        cpu: { median: at(cpu, .5), p95: at(cpu, .95), worst: at(cpu, 1) }, gpu: gpu.length ? { median: at(gpu, .5), p95: at(gpu, .95) } : null, kbPerFrame: Math.round(grown / frames / 1024),
        parts: Object.fromEntries(Object.entries(parts).map(([k, v]) => [k, +(v / frames).toFixed(3)])), renderer: stage.rendererName };
    }, { scenario, frames });
    console.log(scenario.name, JSON.stringify(results[scenario.name]));
  }
  results.errors = errors; if (errors.length) console.log('errors', errors);
  await mkdir(path.dirname(out), { recursive: true }); await writeFile(out, JSON.stringify(results, null, 2));
} finally { await browser.close(); server.close(); }
