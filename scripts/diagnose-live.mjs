// Streams local songs through the live analyzer in 10 ms chunks, as live input
// would arrive, and compares its drops with the offline full-song pass.
// Diagnostic only: `node scripts/diagnose-live.mjs [name filter]`.
import { execFileSync } from 'node:child_process';
import { readdirSync } from 'node:fs';
import { analyze } from '../src/analysis.mjs';
import { LiveAnalyzer, liveRate } from '../src/live.mjs';
const songs = [...readdirSync('assets/public/audio').filter(f => /\.(m4a|mp3)$/i.test(f)).map(f => `assets/public/audio/${f}`), ...readdirSync('assets/MP3s').filter(f => /\.(mp3|m4a|wav|flac|ogg)$/i.test(f)).map(f => `assets/MP3s/${f}`)];
const only = process.argv[2];
for (const file of songs.filter(f => !only || f.includes(only))) {
  const raw = execFileSync('ffmpeg', ['-v', 'quiet', '-i', file, '-ac', '1', '-ar', String(liveRate), '-f', 'f32le', '-'], { maxBuffer: 1 << 30 });
  const samples = new Float32Array(raw.buffer, raw.byteOffset, raw.length / 4);
  const offline = analyze(samples, liveRate);
  const live = new LiveAnalyzer(), detected = [], chunk = Math.round(liveRate / 100), started = performance.now();
  for (let i = 0; i < samples.length; i += chunk) {
    const n = live.drops.length; live.push(samples.subarray(i, i + chunk));
    if (live.drops.length > n) detected.push(`${live.drops.at(-1).time.toFixed(1)} (+${(live.time - live.drops.at(-1).time).toFixed(2)}s)`);
  }
  const ms = performance.now() - started, final = live.snapshot();
  console.log(`${file.split('/').pop()}\n  offline ${offline.bpm} BPM, drops ${offline.drops.map(d => d.time.toFixed(1)).join(', ') || 'none'}\n  live    ${final.bpm.toFixed(1)} BPM, drops ${final.drops.map(d => d.time.toFixed(1)).join(', ') || 'none'} | as heard: ${detected.join(', ') || 'none'} | ${(ms / (samples.length / liveRate) / 10).toFixed(2)}% of real time, songs ${live.session}`);
}
