// Exercise demo: a library exercise clip beside a studio character repeating it move for move.
//   node scripts/mocap/exercise-demo.mjs [--out artifacts/exercise-demo/exercise-demo.mp4] [--only slug,slug] [--loops 2] [--program arms]
// Each exercise is captured as filmed (capture.py --threshold 0.01, solve.py --planted --trunk,
// exercise_clip.py): source timing, no beat grid, smoothed round the loop. The character then
// plays it with planted feet, bending toes, hands closed round the equipment and empty hands resting
// on the body where the clip puts them there (exercise.ts).
// The left half is the clip itself, the right half the character, both on the clip's own clock.
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { findTool } from './beats.mjs';
import { prepareReviewApp, serveReview, launchBrowser, renderReview } from './review.mjs';
import { exercises, armExercises } from './exercise-program.mjs';

const flag = (name, fallback) => { const i = process.argv.indexOf(`--${name}`); return i > 0 ? process.argv[i + 1] : fallback; };
const out = flag('out', 'artifacts/exercise-demo/exercise-demo.mp4'), loops = Number(flag('loops', 2)), only = flag('only', '').split(',').filter(Boolean);
const program = (flag('program', '') === 'arms' ? armExercises : exercises).filter(entry => !only.length || only.includes(entry.slug));

const python = path.resolve('.cache/mocap/venv/Scripts/python.exe'), ffmpeg = findTool('ffmpeg');
const videos = 'assets/reference/exercise-videos', motions = 'assets/reference/motions/exercises';
const work = path.resolve('.cache/mocap/exercise-demo'); mkdirSync(work, { recursive: true }); mkdirSync(path.dirname(out), { recursive: true });
for (const folder of ['captured', 'takes', 'clips']) mkdirSync(`${motions}/${folder}`, { recursive: true });
// The same list for exercise_check.py, which measures the finished demo.
writeFileSync(path.join(work, 'program.json'), JSON.stringify(program, null, 1));
const run = (command, args) => { const result = spawnSync(command, args, { encoding: 'utf8', maxBuffer: 1 << 26 }); if (result.status !== 0) throw new Error(`${path.basename(command)} ${args.slice(0, 2).join(' ')}: ${result.stderr || result.stdout}`); return result.stdout; };
const font = name => path.resolve(`.cache/mocap/fonts/Poppins-${name}.ttf`).replace(/\\/g, '/').replace(':', '\\:');
const asPath = p => p.replace(/\\/g, '/').replace(':', '\\:');
const panel = { width: 960, height: 1080 }, fps = 30;

await prepareReviewApp();
const server = await serveReview(), browser = await launchBrowser(), parts = [];
try {
  for (const [index, entry] of program.entries()) {
    const video = `${videos}/${entry.slug}/video.mp4`, capture = `${motions}/captured/${entry.slug}.npz`, take = `${motions}/takes/${entry.slug}.npz`, clip = `${motions}/clips/${entry.slug}.json`;
    if (!existsSync(video)) throw new Error(`${video} is missing`);
    // A lone rendered figure on white is an unusual "person": the detector needs a low threshold to hold it.
    if (!existsSync(capture)) run(python, ['scripts/mocap/capture.py', video, capture, '--threshold', '0.01']);
    // Solving is quick and its rules change more often than the capture: always solve again.
    run(python, ['scripts/mocap/solve.py', capture, take, '--planted', '--trunk']);
    const info = JSON.parse(run(python, ['scripts/mocap/exercise_clip.py', take, clip, '--name', entry.name, ...(entry.symmetric ? ['--symmetric'] : []), ...(entry.supinate ? ['--supinate'] : [])]).trim().split('\n').at(-1));
    const period = info.seconds, seconds = period * loops;
    const raw = path.join(work, `raw-${index}.mp4`), part = path.join(work, `part-${index}.mp4`);
    await renderReview(browser, `http://127.0.0.1:${server.address().port}`, { clip, out: raw, model: entry.model, width: panel.width, height: panel.height, mode: 'raw', planted: 1, theme: 'light', pulse: 0, prop: entry.prop ?? '', top: entry.top ?? 2.8, yaw: entry.yaw ?? '', seconds, fps });
    const texts = { tagLeft: 'JustGains exercise library', titleLeft: entry.name, tagRight: 'Motion captured from the clip', titleRight: entry.performer };
    for (const [key, value] of Object.entries(texts)) writeFileSync(path.join(work, `${key}-${index}.txt`), value);
    const text = (key, x, y, size, weight, colour) => `drawtext=fontfile='${font(weight)}':textfile='${asPath(path.join(work, `${key}-${index}.txt`))}':fontsize=${size}:fontcolor=${colour}:x=${x}:y=${y}`;
    // The left half is the clip's centre, where the figure stands, a little smaller than the panel so the
    // title has clear white above it. The clip's own background is pure white, so the padding is seamless.
    const figure = 900;
    const filter = `[0:v]fps=${fps},scale=-2:${figure}:flags=lanczos,crop=${panel.width}:${figure},pad=${panel.width}:${panel.height}:0:${panel.height - figure - 30}:color=white[l];[l][1:v]hstack=inputs=2,` +
      [text('tagLeft', 64, 52, 28, 'Medium', '0x6b7280'), text('titleLeft', 64, 92, 56, 'SemiBold', '0x111827'), text('tagRight', panel.width + 64, 52, 28, 'Medium', '0x6b7280'), text('titleRight', panel.width + 64, 92, 56, 'SemiBold', '0x111827')].join(',') + '[v]';
    run(ffmpeg, ['-v', 'error', '-y', '-stream_loop', String(loops - 1), '-i', video, '-i', raw, '-filter_complex', filter, '-map', '[v]', '-t', seconds.toFixed(3), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', '-preset', 'medium', '-r', String(fps), part]);
    parts.push(part);
    console.log(`${entry.name}: ${info.frames} frames (${period.toFixed(2)} s) x ${loops} on ${entry.performer}; feet planted L ${info.left_planted} R ${info.right_planted}; largest joint step at the loop ${info.largest_joint_gap_at_loop_deg.before} -> ${info.largest_joint_gap_at_loop_deg.after} deg`);
  }
} finally { await browser.close(); server.close(); }
const list = path.join(work, 'parts.txt');
writeFileSync(list, parts.map(p => `file '${p.replace(/\\/g, '/')}'`).join('\n'));
run(ffmpeg, ['-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', list, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '19', '-preset', 'medium', '-movflags', '+faststart', path.resolve(out)]);
console.log(out);
