// Routine windows the original planner chooses for fixed song layouts, so the
// native planner can be checked against it (Afterglow.Checks --counted).
// Covers the captured dances: exact half/single/double rates and phrase resumption.
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { gunzipSync } from 'node:zlib';
import { arrange } from '../src/choreography.mjs';
import { motionCatalog } from '../src/motions.mjs';

const library = JSON.parse(gunzipSync(await readFile(new URL('../assets/public/motions/library.json.gz', import.meta.url))));
const signature = () => ({ rotations: Array(52).fill(0).map((_, i) => i % 4 === 3 ? 1 : 0), velocities: Array(13).fill(0), contacts: [1, 1] });
// The stage's own count of a clip: its cycle (duration minus the loop seam) at 120 BPM.
const profiles = motionCatalog.map((motion, i) => { const duration = Math.max(.05, library[i].clip.duration), cycle = duration - Math.min(.32, duration * .12); return { ...motion, signature, beats: Math.max(4, Math.round(cycle * 2 / 4) * 4) }; });
const songs = {
  'three drops 128': [128, [[0, 32, 'intro', .2, .5], [32, 64, 'groove', .5], [64, 96, 'build', .5], [96, 160, 'drop', .9], [160, 192, 'break', .2, .5], [192, 224, 'groove', .55], [224, 256, 'build', .5], [256, 352, 'drop', .9], [352, 384, 'break', .2, .5], [384, 416, 'build', .5], [416, 512, 'drop', .95], [512, 544, 'outro', .2, .5]], [96, 256, 416]],
  'two drops 140': [140, [[0, 64, 'groove', .45], [64, 96, 'build', .5], [96, 224, 'drop', .85], [224, 288, 'break', .25, .5], [288, 320, 'build', .5], [320, 448, 'drop', .9], [448, 480, 'outro', .2, .5]], [96, 320]],
  'pop 100': [100, [[0, 16, 'intro', .2, .5], [16, 80, 'groove', .5], [80, 144, 'groove', .7], [144, 176, 'break', .3, .5], [176, 304, 'groove', .75], [304, 336, 'outro', .2, .5]], []],
  'drum and bass 174': [174, [[0, 64, 'intro', .3, .5], [64, 128, 'build', .5], [128, 384, 'drop', .9], [384, 448, 'break', .3, .5], [448, 704, 'drop', .95], [704, 768, 'outro', .2, .5]], [128, 448]],
  'half-time bass 75': [75, [[0, 32, 'groove', .5], [32, 160, 'drop', .9], [160, 192, 'break', .3, .5], [192, 320, 'drop', .9]], [32, 192]],
  // Long enough that every routine has had a turn and the captured dances come back, resuming by phrase.
  'forty-count sections 126': [126, Array.from({ length: 72 }, (_, i) => [i * 40, (i + 1) * 40, i % 2 ? 'groove' : 'drop', .8]), []],
};
const layouts = [];
for (const [name, [bpm, parts, drops]] of Object.entries(songs)) for (const style of ['cinematic', 'street', 'club', 'flow']) for (const pace of ['auto', 'half', 'full']) {
  const period = 60 / bpm;
  const data = { bpm, offset: 0, duration: parts.at(-1)[1] * period, cues: drops.map(beat => ({ type: 'impact', time: beat * period })), phrases: parts.map(([a, b, kind, energy, phrasePace = 1]) => ({ start: a * period, end: b * period, kind, energy, pace: phrasePace })) };
  const routines = arrange(data, profiles, { style, pace }).filter(s => s.routine).map(s => ({ id: profiles[s.motion].id, startBeat: s.startBeat, endBeat: s.endBeat, rate: s.rate, phase: s.phase }));
  layouts.push({ name, style, pace, bpm, duration: data.duration, phrases: data.phrases, drops: data.cues.map(c => c.time), routines });
}
await mkdir(new URL('./artifacts/fixtures/', import.meta.url), { recursive: true });
await writeFile(new URL('./artifacts/fixtures/counted.json', import.meta.url), JSON.stringify({ beats: Object.fromEntries(profiles.map(p => [p.id, p.beats])), layouts }));
const counted = layouts.flatMap(l => l.routines).filter(r => profiles.find(p => p.id === r.id).counted);
console.log(`${layouts.length} layouts, ${layouts.reduce((n, l) => n + l.routines.length, 0)} routine windows, ${counted.length} of them counted takes (${counted.filter(r => r.phase > 0).length} resumed, rates ${[...new Set(counted.map(r => r.rate))].sort().join('/')})`);
