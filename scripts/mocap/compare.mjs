// Side-by-side proof: each source video beside the captured take on a studio character.
//   node scripts/mocap/compare.mjs [--model claudia] [--only id,id] [--out artifacts/captured-dances/capture-vs-source.mp4]
// Both halves share the source's own clock, so matching poses line up frame for frame.
import { spawnSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { findTool } from './beats.mjs';
import { prepareReviewApp, serveReview, launchBrowser, renderReview } from './review.mjs';

const flag = (name, fallback) => { const i = process.argv.indexOf(`--${name}`); return i > 0 ? process.argv[i + 1] : fallback; };
const out = flag('out', 'artifacts/captured-dances/capture-vs-source.mp4'), model = flag('model', 'claudia');
const python = path.resolve('.cache/mocap/venv/Scripts/python.exe'), ffmpeg = findTool('ffmpeg');
const videos = new Map(JSON.parse(readFileSync('scripts/mocap/sources.json', 'utf8')).videos.map(v => [v.id, v]));
// One stretch per dance: the opening counts of the block it starts with.
const only = flag('only', '').split(',').filter(Boolean);
const clips = JSON.parse(readFileSync('scripts/mocap/dances.json', 'utf8')).dances.filter(dance => !only.length || only.includes(dance.id)).map(dance => ({ dance: dance.label, src: dance.blocks[0].src, from: dance.blocks[0].from, counts: Number(flag('counts', 16)) > dance.blocks[0].counts ? dance.blocks[0].counts : Number(flag('counts', 16)) }));
const work = path.resolve('.cache/mocap/compare'); mkdirSync(work, { recursive: true }); mkdirSync(path.dirname(out), { recursive: true });
const font = name => path.resolve(`.cache/mocap/fonts/Poppins-${name}.ttf`).replace(/\\/g, '/').replace(':', '\\:');
const asPath = p => p.replace(/\\/g, '/').replace(':', '\\:');
await prepareReviewApp();
const server = await serveReview(), browser = await launchBrowser(), parts = [];
try {
  for (const [index, clip] of clips.entries()) {
    const json = path.join(work, `clip-${index}.json`), raw = path.join(work, `raw-${index}.mp4`), part = path.join(work, `part-${index}.mp4`);
    const composed = spawnSync(python, ['scripts/mocap/compose.py', '--source', clip.src, '--from', String(clip.from), '--counts', String(clip.counts), '--out', json], { encoding: 'utf8' });
    if (composed.status !== 0) throw new Error(composed.stderr);
    const info = JSON.parse(composed.stdout.trim().split('\n').at(-1));
    const video = `assets/reference/dance-videos/${clip.src}/video.mp4`;
    // Stop at the last count: the clip's loop tail is not part of the comparison.
    await renderReview(browser, `http://127.0.0.1:${server.address().port}`, { clip: json, out: raw, video, start: info.video_start, rate: info.review_rate, seconds: clip.counts / 2 / info.review_rate, model, still: 1 });
    const left = path.join(work, `left-${index}.txt`), right = path.join(work, `right-${index}.txt`);
    writeFileSync(left, `Source: ${videos.get(clip.src).channel}`); writeFileSync(right, `Captured: ${clip.dance}`);
    // Uniform layout: the source centred in 960 x 720, the character in 720 x 720.
    const filter = `[0:v]split[a][b];[a]crop=iw-720:720:0:0,scale=-2:720,crop='min(iw,960)':720,pad=960:720:(ow-iw)/2:0:color=0x0d1016[l];[b]crop=720:720:iw-720:0[r];[l][r]hstack,` +
      `drawtext=fontfile='${font('Medium')}':textfile='${asPath(left)}':fontsize=30:fontcolor=white:x=36:y=660:shadowcolor=black@0.7:shadowx=0:shadowy=2,` +
      `drawtext=fontfile='${font('Medium')}':textfile='${asPath(right)}':fontsize=30:fontcolor=white:x=996:y=660:shadowcolor=black@0.7:shadowx=0:shadowy=2[v]`;
    const made = spawnSync(ffmpeg, ['-v', 'error', '-y', '-i', raw, '-filter_complex', filter, '-map', '[v]', '-map', '0:a?', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '21', '-preset', 'medium', '-r', '30', '-c:a', 'aac', '-b:a', '160k', '-ar', '48000', '-ac', '2', part], { encoding: 'utf8' });
    if (made.status !== 0) throw new Error(made.stderr);
    parts.push(part);
    console.log(`${clip.dance}: ${clip.counts} counts from ${clip.src} at ${info.video_start.toFixed(1)} s`);
  }
} finally { await browser.close(); server.close(); }
const list = path.join(work, 'parts.txt');
writeFileSync(list, parts.map(p => `file '${p.replace(/\\/g, '/')}'`).join('\n'));
const joined = spawnSync(ffmpeg, ['-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', list, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', '-preset', 'medium', '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', path.resolve(out)], { encoding: 'utf8' });
if (joined.status !== 0) throw new Error(joined.stderr);
console.log(out);
