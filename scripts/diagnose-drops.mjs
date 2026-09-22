// Decodes local songs with FFmpeg, runs the offline analyzer and writes a
// per-song feature dump for scripts/plot-drops.py. Diagnostic only.
import { execFileSync } from 'node:child_process';
import { readdirSync, writeFileSync, mkdirSync } from 'node:fs';
import { analyze } from '../src/analysis.mjs';
const rate = 11025, out = 'artifacts/drops';
mkdirSync(out, { recursive: true });
const songs = [...readdirSync('assets/public/audio').filter(f => /.(m4a|mp3)$/i.test(f)).map(f => `assets/public/audio/${f}`), ...readdirSync('assets/MP3s').filter(f => /\.(mp3|m4a|wav|flac|ogg)$/i.test(f)).map(f => `assets/MP3s/${f}`)];
const only = process.argv[2];
for (const file of songs.filter(f => !only || f.includes(only))) {
  const raw = execFileSync('ffmpeg', ['-v', 'quiet', '-i', file, '-ac', '1', '-ar', String(rate), '-f', 'f32le', '-'], { maxBuffer: 1 << 30 });
  const samples = new Float32Array(raw.buffer, raw.byteOffset, raw.length / 4);
  const started = performance.now();
  const data = analyze(samples, rate);
  const ms = performance.now() - started;
  const pick = (series, step = 4) => series ? Array.from(series.filter((_, i) => i % step === 0)) : [];
  const name = file.split('/').pop().replace(/\.[^.]+$/, '');
  writeFileSync(`${out}/${name}.json`, JSON.stringify({ name, ms, duration: data.duration, dt: data.dt * 4, bpm: data.bpm, offset: data.offset,
    energy: pick(data.energy), bass: pick(data.bass), treble: pick(data.treble), flux: pick(data.flux), vocal: pick(data.vocal), build: pick(data.buildCurve),
    sections: data.sections, cues: data.cues, builds: data.builds ?? [], vocals: data.vocals ?? [], downbeat: data.downbeat, candidates: data.dropCandidates ?? [] }));
  const impacts = data.cues.filter(c => c.type === 'impact').map(c => c.time.toFixed(1));
  console.log(`${name}: ${data.bpm} BPM, ${Math.round(ms)} ms, drops at ${impacts.join(', ')} | ${data.sections.map(s => `${s.kind}@${s.start.toFixed(0)}`).join(' ')}`);
}
