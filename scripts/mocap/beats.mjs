// Beat grid of a reference video's soundtrack, measured with the app's own
// analyzer so captured dances are counted the way the stage counts music.
//   node scripts/mocap/beats.mjs VIDEO [OUT.json]
import { spawnSync } from 'node:child_process';
import { readdirSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { analyze } from '../../src/analysis.mjs';

export function findTool(name) {
  const probe = spawnSync(process.platform === 'win32' ? 'where.exe' : 'which', [name], { encoding: 'utf8' });
  if (probe.status === 0) return probe.stdout.split(/\r?\n/)[0].trim();
  const packages = path.join(os.homedir(), 'AppData/Local/Microsoft/WinGet/Packages');
  for (const entry of readdirSync(packages).filter(n => n.startsWith('Gyan.FFmpeg'))) {
    for (const build of readdirSync(path.join(packages, entry))) return path.join(packages, entry, build, 'bin', `${name}.exe`);
  }
  throw new Error(`${name} not found`);
}

export function beatGrid(video) {
  const rate = 11025;
  const decoded = spawnSync(findTool('ffmpeg'), ['-v', 'error', '-i', video, '-vn', '-ac', '1', '-ar', String(rate), '-f', 'f32le', '-'], { maxBuffer: 1 << 30 });
  if (decoded.status !== 0) throw new Error(decoded.stderr.toString());
  const samples = new Float32Array(decoded.stdout.buffer, decoded.stdout.byteOffset, decoded.stdout.byteLength >> 2);
  const data = analyze(samples, rate);
  return {
    bpm: data.bpm, offset: data.offset, duration: data.duration,
    kicks: Array.from(data.hits?.kick?.times ?? []), snares: Array.from(data.hits?.snare?.times ?? []),
    drops: data.cues.filter(c => c.type === 'impact').map(c => c.time),
    phrases: data.phrases.map(p => ({ start: p.start, end: p.end, kind: p.kind, energy: p.energy })),
  };
}

if (import.meta.url === `file://${process.argv[1].replace(/\\/g, '/')}` || process.argv[1].endsWith('beats.mjs')) {
  const [video, out] = process.argv.slice(2);
  const grid = beatGrid(video);
  if (out) writeFileSync(out, JSON.stringify(grid));
  console.log(JSON.stringify({ bpm: grid.bpm, offset: grid.offset, duration: grid.duration, kicks: grid.kicks.length, drops: grid.drops }));
}
