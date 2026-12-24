// Film the captured dances in the real studio, cut to a song, one performer per dance.
//   node scripts/mocap/showcase.mjs [--song "assets/MP3s/Kesha - Blow (Cirkut Remix).mp3"] [--out artifacts/captured-dances/showcase.mp4]
// Every frame is rendered at an exact song time (no screen capture), so the
// picture is locked to the audio it is muxed with. Each dance plays at one clip
// count per beat of the song's own grid, as the director plays it.
import { _electron as electron } from 'playwright';
import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { findTool } from './beats.mjs';

const flag = (name, fallback) => { const i = process.argv.indexOf(`--${name}`); return i > 0 ? process.argv[i + 1] : fallback; };
const song = flag('song', 'assets/MP3s/Kesha - Blow (Cirkut Remix).mp3'), out = flag('out', 'artifacts/captured-dances/showcase.mp4');
const width = Number(flag('width', 1920)), height = Number(flag('height', 1080)), fps = 30;
// counts: how long the dance holds the floor; from: which clip count it starts on.
const program = JSON.parse(flag('program', 'null')) ?? [
  { dance: 'cutting-shapes', character: 'spider-man-bnd', counts: 32, credit: 'SOFÍA SOFÍA' },
  { dance: 'shuffle-classics', character: 'claudia', counts: 32, credit: 'Zanouji' },
  { dance: 'block-party', character: 'leon', counts: 32, credit: 'Prosenjit Guy Kundu' },
  { dance: 'loft-house', character: 'vixen', counts: 24, credit: 'Reo · Style Dance Industry' },
  { dance: 'house-footwork', character: 'debbie', counts: 24, credit: 'Hiro Suzuki · Urban Dance Camp' },
  { dance: 'sunset-shuffle', character: 'grace', counts: 32, credit: 'SOFÍA SOFÍA' },
  { dance: 'weekend-shuffle', character: 'ms-color', counts: 32, credit: 'SOFÍA SOFÍA' },
];
const fonts = path.resolve('.cache/mocap/fonts'), work = path.resolve('.cache/mocap/showcase'); mkdirSync(work, { recursive: true }); mkdirSync(path.dirname(out), { recursive: true });
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE; delete env.AFTERGLOW_DEV_URL;
const app = await electron.launch({ args: ['.', '--verify'], env, timeout: 120000 });
try {
  const page = await app.firstWindow();
  page.on('pageerror', error => console.error('page error:', error.message));
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 180000 });
  await page.evaluate(() => window.__afterglow.stage.ready);
  await app.evaluate(({ BrowserWindow }, size) => { const w = BrowserWindow.getAllWindows()[0]; w.setContentSize(size.width, size.height); w.center(); }, { width, height });
  // Set the view through the stage rather than the inspector, so no saved preference changes.
  await page.evaluate(quality => {
    const { stage } = window.__afterglow;
    document.querySelector('#stage-shell').classList.add('immersive');
    stage.settings.quality = quality; stage.resize();
  }, flag('quality', 'high'));
  await page.waitForTimeout(500);
  const bytes = readFileSync(song).toString('base64');
  await page.evaluate(async ({ bytes, name }) => {
    const raw = Uint8Array.from(atob(bytes), c => c.charCodeAt(0));
    await window.__afterglow.loadTrack(raw.buffer, name);
  }, { bytes, name: path.basename(song) });
  await page.waitForFunction(() => window.__afterglow.getAnalysis()?.choreography?.length, null, { timeout: 180000 });
  const track = await page.evaluate(() => { const d = window.__afterglow.getAnalysis(); return { bpm: d.bpm, offset: d.offset, duration: d.duration, drops: d.cues.filter(c => c.type === 'impact').map(c => c.time) }; });
  const period = 60 / track.bpm;
  // Start on the first drop, on the song's own beat grid.
  const startBeat = Math.round(((Number(flag('start', track.drops[0] ?? 0))) - track.offset) / period), startTime = track.offset + startBeat * period;
  let beat = startBeat;
  const segments = program.map(entry => { const segment = { ...entry, startBeat: beat, endBeat: beat + entry.counts, start: track.offset + beat * period - startTime, end: track.offset + (beat + entry.counts) * period - startTime }; beat += entry.counts; return segment; });
  const seconds = segments.at(-1).end, frames = Math.round(seconds * fps);
  console.log(JSON.stringify({ song: path.basename(song), ...track, startBeat, startTime, seconds }));

  // Take the render loop away from the app; frames are drawn only when asked for.
  const canvas = await page.evaluate(() => {
    const { stage } = window.__afterglow;
    stage.setRecording(true); window.__showcaseRender = stage.render.bind(stage); stage.render = () => {};
    return { width: stage.renderer.domElement.width, height: stage.renderer.domElement.height };
  });
  // Lower-third titles, drawn by ffmpeg in Poppins.
  const font = name => path.join(fonts, `Poppins-${name}.ttf`).replace(/\\/g, '/').replace(':', '\\:');
  const filters = [`scale=${width}:${height}:flags=lanczos`];
  segments.forEach((segment, i) => {
    const label = path.join(work, `label-${i}.txt`), credit = path.join(work, `credit-${i}.txt`);
    writeFileSync(label, segment.label ?? segment.dance.replace(/-/g, ' ').replace(/^./, c => c.toUpperCase()));
    writeFileSync(credit, `Captured from ${segment.credit} · ${segment.counts} counts`);
    const fade = `if(lt(t,${segment.start + .4}),(t-${segment.start})/.4,if(gt(t,${segment.end - .4}),(${segment.end}-t)/.4,1))`, on = `between(t,${segment.start},${segment.end})`;
    const file = p => p.replace(/\\/g, '/').replace(':', '\\:');
    filters.push(`drawtext=fontfile='${font('SemiBold')}':textfile='${file(label)}':fontsize=${Math.round(height * .06)}:fontcolor=white:alpha='${fade}':x=${Math.round(width * .045)}:y=${Math.round(height * .8)}:shadowcolor=black@0.55:shadowx=0:shadowy=3:enable='${on}'`);
    filters.push(`drawtext=fontfile='${font('Regular')}':textfile='${file(credit)}':fontsize=${Math.round(height * .026)}:fontcolor=white@0.86:alpha='${fade}':x=${Math.round(width * .047)}:y=${Math.round(height * .88)}:shadowcolor=black@0.55:shadowx=0:shadowy=2:enable='${on}'`);
  });
  // What the viewer is looking at, top left, for the whole film.
  const header = path.join(work, 'header.txt'), sub = path.join(work, 'header-sub.txt');
  writeFileSync(header, `${segments.length} new dances, captured from video`);
  writeFileSync(sub, `Every step on the beat · ${path.basename(song, path.extname(song))} · ${Math.round(track.bpm)} BPM`);
  const asPath = p => p.replace(/\\/g, '/').replace(':', '\\:');
  filters.push(`drawtext=fontfile='${font('Medium')}':textfile='${asPath(header)}':fontsize=${Math.round(height * .03)}:fontcolor=white@0.95:x=${Math.round(width * .045)}:y=${Math.round(height * .06)}:shadowcolor=black@0.55:shadowx=0:shadowy=2`);
  filters.push(`drawtext=fontfile='${font('Regular')}':textfile='${asPath(sub)}':fontsize=${Math.round(height * .021)}:fontcolor=white@0.75:x=${Math.round(width * .045)}:y=${Math.round(height * .103)}:shadowcolor=black@0.55:shadowx=0:shadowy=2`);
  // Eight count dots: the lit one is the beat being heard.
  const dot = Math.round(height * .014), gap = Math.round(height * .03), left = width - Math.round(width * .045) - 8 * gap, top = Math.round(height * .9);
  for (let i = 0; i < 8; i++) {
    filters.push(`drawbox=x=${left + i * gap}:y=${top}:w=${dot}:h=${dot}:color=white@0.28:t=fill`);
    filters.push(`drawbox=x=${left + i * gap}:y=${top}:w=${dot}:h=${dot}:color=white@0.95:t=fill:enable='eq(mod(floor(t/${period}+0.0001),8),${i})'`);
  }
  const ffmpeg = spawn(findTool('ffmpeg'), ['-v', 'error', '-y', '-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'mjpeg', '-i', '-', '-ss', String(startTime), '-t', String(seconds), '-i', path.resolve(song),
    '-vf', filters.join(','), '-map', '0:v', '-map', '1:a', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', flag('crf', '19'), '-preset', 'medium', '-c:a', 'aac', '-b:a', '192k', '-af', `afade=t=in:d=0.05,afade=t=out:st=${seconds - 1.2}:d=1.2`, '-shortest', '-movflags', '+faststart', path.resolve(out)], { stdio: ['pipe', 'inherit', 'inherit'] });
  const done = new Promise((resolve, reject) => ffmpeg.on('exit', code => code ? reject(new Error(`ffmpeg exited ${code}`)) : resolve()));
  let current = -1;
  for (let frame = 0; frame < frames; frame++) {
    const t = frame / fps, index = segments.findIndex(s => t < s.end), segment = segments[Math.max(0, index)];
    if (index !== current) {
      current = index;
      const info = await page.evaluate(async ({ segment }) => {
        const { stage, getAnalysis } = window.__afterglow;
        await stage.loadCharacter(segment.character);
        const director = stage.director, motion = director.profiles.findIndex(p => p.id === segment.dance), p = director.profiles[motion];
        if (!p) throw new Error(`Unknown dance ${segment.dance}`);
        director.data = getAnalysis();
        director.sequence = [{ index: 0, motion, upper: motion, upperPhase: 0, upperWeight: 0, phase: (segment.from ?? 0) / p.beats, startBeat: segment.startBeat, endBeat: segment.endBeat + 4, nativeBeats: p.beats, upperBeats: p.beats, rate: 1, groove: 0, hold: 0, facing: 0, role: 'drive', pace: 1, energy: p.energy, act: 1, drop: 1, actName: 'First drop', label: p.label, combo: `${p.label} / ${segment.counts} counts`, routine: true }];
        return { label: p.label, beats: p.beats, character: stage.characterId };
      }, { segment });
      console.log(`${t.toFixed(1)} s: ${info.label} on ${info.character}`);
    }
    const url = await page.evaluate(time => {
      const { stage, getAnalysis, sampleAt } = window.__afterglow;
      window.__showcaseRender(time, sampleAt(getAnalysis(), time));
      return stage.renderer.domElement.toDataURL('image/jpeg', .93);
    }, startTime + t);
    const image = Buffer.from(url.slice(url.indexOf(',') + 1), 'base64');
    if (!ffmpeg.stdin.write(image)) await new Promise(resolve => ffmpeg.stdin.once('drain', resolve));
  }
  ffmpeg.stdin.end(); await done;
  console.log(JSON.stringify({ out, seconds, frames, canvas }));
} finally { await app.close(); }
