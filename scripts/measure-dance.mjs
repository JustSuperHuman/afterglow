// Score the dancing itself: how well the performer follows whole songs.
//
//   node scripts/measure-dance.mjs [--songs a.m4a,b.m4a] [--style cinematic,vogue] [--character debbie] [--bundle folder] [--out file.json]
//
// Poses every frame of each song at 60 fps on the real rig, without drawing, and reports:
//   onBeat    share of beats (or half beats, while dancing double time) met by limbs settling within 60 ms (chance is about .4)
//   settle    how much slower the limbs move on the dancer's count than between counts (1 = no relation)
//   land      when moves brake to a stop against the dancer's count, in milliseconds (0 = dead on it, minus = early); hold = how consistently (0 to 1)
//   natural   share of dancing time played within 30% of the speed the steps were danced at
//   slide     foot travel while planted, in centimetres per second for a 1.75 m dancer
//   snap      largest joint turn in one 60 Hz frame, in degrees
//   moves     distinct moves; top = the most used move's share of the dancing time
import { writeFileSync } from 'node:fs';
import { bundleApp, launchBrowser, loadSong, openStudio, serveApp } from './app-harness.mjs';
import { motionRhythm } from '../src/motion-rhythm.mjs';
import { moveCatalog } from '../src/moves.mjs';

const value = name => { const i = process.argv.indexOf(`--${name}`); return i > 0 ? process.argv[i + 1] : undefined; };
const songs = (value('songs') ?? '0ociyIXY5cA.m4a,FNbh2mRdyUs.m4a,tNHXDNaNqsU.m4a').split(','), styles = (value('style') ?? 'cinematic').split(',');
const tempos = moveCatalog.map(m => motionRhythm[m.id]?.tempo ?? m.tempo);
const bundle = value('bundle') ?? await bundleApp(), server = await serveApp(bundle), browser = await launchBrowser(), results = [];
try {
  // Songs are independent: score them side by side, each in its own page.
  await Promise.all(songs.map(async song => {
    const { page } = await openStudio(browser, server.url, { width: 1280, height: 900 });
    await loadSong(page, song);
    for (const style of styles) {
      const report = await page.evaluate(async ({ style, tempos, character }) => {
        const { stage, getAnalysis, sampleAt } = window.__afterglow; await stage.ready;
        if (character && stage.characterId !== character) await stage.loadCharacter(character);
        const data = getAnalysis(), d = stage.director, options = { style, complexity: stage.settings.complexity, fluidity: stage.settings.fluidity, pace: 'auto', jointSync: stage.settings.jointSync, seed: 0 };
        const t0 = performance.now(); d.plan(data, options); const planMs = performance.now() - t0;
        const limbs = ['lefthand', 'righthand', 'leftfoot', 'rightfoot', 'head', 'hips'].map(k => stage.rig.get(k)?.node).filter(Boolean), feet = ['leftfoot', 'rightfoot'].map(k => stage.rig.get(k).node);
        const joints = [...stage.rig.entries()].filter(([k]) => /^(hips|spine[12]?|head|neck|(left|right)(arm|forearm|upleg|leg|foot))$/.test(k)).map(([, b]) => b.node);
        const n = Math.floor(data.duration * 60), speed = new Float32Array(n), beats = new Float32Array(n), energy = new Float32Array(n), last = new Float32Array(limbs.length * 3), quats = new Float32Array(joints.length * 4);
        let snap = 0, snapAt = 0, slide = 0, planted = 0; const height = 2.5;
        for (let i = 0; i < n; i++) {
          const frame = sampleAt(data, i / 60); d.update(i / 60, frame, options); { let k = window.__k ?? 0; if (!i) k = 0; while (k < d.sequence.length - 1 && d.sequence[k + 1].startBeat <= frame.beatPosition) k++; window.__k = k; beats[i] = frame.beatPosition * (d.sequence[k].rate > 1.4 ? 2 : 1); } energy[i] = frame.motionEnergy ?? .5;
          let sum = 0;
          limbs.forEach((o, j) => { const e = o.matrixWorld.elements, v = Math.hypot(e[12] - last[j * 3], e[13] - last[j * 3 + 1], e[14] - last[j * 3 + 2]) * 60; if (i) sum += Math.min(4, v); last[j * 3] = e[12]; last[j * 3 + 1] = e[13]; last[j * 3 + 2] = e[14]; });
          speed[i] = sum;
          joints.forEach((o, j) => { const q = o.quaternion, a = j * 4; if (i) { const angle = 2 * Math.acos(Math.min(1, Math.abs(q.x * quats[a] + q.y * quats[a + 1] + q.z * quats[a + 2] + q.w * quats[a + 3]))) * 57.3; if (angle > snap) { snap = angle; snapAt = i / 60; } } quats[a] = q.x; quats[a + 1] = q.y; quats[a + 2] = q.z; quats[a + 3] = q.w; });
          feet.forEach((o, j) => { const e = o.matrixWorld.elements, f = window.__f ??= [[], []]; const p = f[j]; if (i && e[13] < .17 && p[1] < .17) { slide += Math.hypot(e[12] - p[0], e[14] - p[2]); planted++; } p[0] = e[12]; p[1] = e[13]; p[2] = e[14]; });
        }
        delete window.__f;
        const smooth = speed.map((_, i) => { let s = 0, w = 0; for (let j = -3; j <= 3; j++) if (speed[i + j] !== undefined) { const k = 4 - Math.abs(j); s += speed[i + j] * k; w += k; } return s / w; });
        const minima = []; for (let i = 3; i < n - 3; i++) if (smooth[i] <= smooth[i - 1] && smooth[i] < smooth[i + 1] && smooth[i] < Math.max(...smooth.slice(Math.max(0, i - 9), i + 10)) * .82) minima.push(i / 60);
        let met = 0, total = 0, on = 0, off = 0; let cursor = 0;
        for (let i = 1; i < n; i++) {
          if (energy[i] < .15) continue;
          const phase = beats[i] - Math.floor(beats[i]); if (Math.min(phase, 1 - phase) < .12) { on += smooth[i]; total += 0; } if (Math.abs(phase - .5) < .12) off += smooth[i];
          if (Math.floor(beats[i]) === Math.floor(beats[i - 1]) + 1) { const t = i / 60; while (cursor < minima.length - 1 && minima[cursor + 1] < t) cursor++; const near = Math.min(...[cursor, cursor + 1].map(k => Math.abs((minima[k] ?? 1e9) - t))); total++; if (near < .06) met++; }
        }
        // Every frame of braking votes for its place in the count.
        let cos = 0, sin = 0, braking = 0, pace = 0, frames = 0;
        for (let i = 2; i < n - 2; i++) {
          if (energy[i] < .15) continue;
          const brake = Math.max(0, smooth[i - 1] - smooth[i + 1]), a = beats[i] * 2 * Math.PI, step = beats[i + 1] - beats[i]; if (step <= 0 || step > .2) continue;
          cos += Math.cos(a) * brake; sin += Math.sin(a) * brake; braking += brake; pace += step; frames++;
        }
        const land = Math.atan2(sin, cos) / (2 * Math.PI) / (pace / frames) / 60 * 1000, hold = Math.hypot(cos, sin) / braking;
        const time = new Map(); let natural = 0, dancing = 0;
        for (const s of d.sequence) {
          const length = s.end - s.start; time.set(s.motion, (time.get(s.motion) ?? 0) + length);
          // Counts danced per minute, against the tempo the move was made for.
          const shown = s.rate * data.bpm / tempos[s.motion]; if (['calm', 'release', 'suspense'].includes(s.role)) continue;
          dancing += length; if (shown > .7 && shown < 1.3) natural += length;
        }
        const minutes = data.duration / 60;
        return { bpm: data.bpm, planMs: +planMs.toFixed(1), onBeat: +(met / total).toFixed(3), settle: +(off / on).toFixed(3), land: Math.round(land), hold: +hold.toFixed(2), natural: +(natural / dancing).toFixed(3), slide: +(slide / planted * 60 / height * 175).toFixed(1), snap: +snap.toFixed(1), snapAt: +snapAt.toFixed(2), moves: time.size, top: +(Math.max(...time.values()) / data.duration).toFixed(3), segments: d.sequence.length, perMinute: +(d.sequence.length / minutes).toFixed(1), flavors: [...new Set(d.sequence.map(s => s.flavor).filter(Boolean))], finite: Number.isFinite(speed.reduce((a, b) => a + b, 0)) };
      }, { style, tempos, character: value('character') });
      results.push({ song, style, ...report }); console.log(JSON.stringify({ song, style, ...report }));
    }
    await page.close();
  }));
  if (value('out')) writeFileSync(value('out'), JSON.stringify(results, null, 2));
} finally { await browser.close(); server.close(); }
