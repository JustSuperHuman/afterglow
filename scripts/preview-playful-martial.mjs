import { _electron as electron } from 'playwright';
import { dancerWindow, loadSong } from './app-windows.mjs';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env });
try {
  const page = await dancerWindow(app);
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 });
  await page.evaluate(() => window.__afterglow.stage.ready);
  await loadSong(page);
  await page.waitForFunction(() => window.__afterglow.getAnalysis()?.choreography?.length, null, { timeout: 90000 });
  await page.evaluate(() => { window.__previewRender = window.__afterglow.stage.render.bind(window.__afterglow.stage); });
  for (const id of ['side-kick', 'roundhouse', 'spinning-back-kick', 'capoeira-kicks', 'ymca', 'chicken-dance', 'ballet-flow']) {
    for (const phase of [.2, .45, .7]) {
      await page.evaluate(({ id, phase }) => {
        const { stage, getAnalysis, sampleAt } = window.__afterglow;
        const director = stage.director, motion = director.profiles.findIndex(p => p.id === id), p = director.profiles[motion];
        const data = getAnalysis(), frame = { ...sampleAt(data, 0), beatPosition: p.beats * phase, motionEnergy: 1, energy: .7, bass: .3, treble: .3, anticipation: 0, impact: 0 };
        director.data = { ...data, bpm: 120, cues: [] };
        director.sequence = [{ index: 0, motion, upper: motion, upperPhase: 0, upperWeight: 0, phase: 0, startBeat: 0, endBeat: p.beats, nativeBeats: p.beats, upperBeats: p.beats, rate: 1, groove: 0, hold: 0, facing: 0, role: 'drive', pace: 1, label: p.label, combo: 'Move preview' }];
        stage.render = () => window.__previewRender(p.beats * phase / 2, frame);
      }, { id, phase });
      await page.waitForTimeout(150);
      await page.locator('#stage-shell').screenshot({ path: `artifacts/move-${id}-${phase}.png` });
    }
    console.log(`Rendered ${id}`);
  }
} finally { await app.close(); }
