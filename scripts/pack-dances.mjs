// Pack the captured dance library (assets/public/motions/library.json.gz) into the small bundle
// the studio loads, assets/public/motions/captured.bin.gz. Run after the library changes:
//   node scripts/pack-dances.mjs
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { gunzipSync, gzipSync } from 'node:zlib';
import { pack, unpack } from '../src/dance-pack.mjs';
import { motionCatalog } from '../src/motions.mjs';

process.chdir(path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'));
const library = JSON.parse(gunzipSync(readFileSync('assets/public/motions/library.json.gz')));
assert.equal(library.length, motionCatalog.length, 'the library does not match src/motions.mjs');
const rigs = [], known = new Map();
const dances = library.map(({ clip, rig }, i) => {
  const key = JSON.stringify(rig); if (!known.has(key)) { known.set(key, rigs.length); rigs.push(rig); }
  // Only turns, and the height of the hips, ever reach a dancer.
  const tracks = clip.tracks.filter(t => /\.quaternion$/.test(t.name) || /hips\.position$/i.test(t.name)).map(({ name, times, values }) => ({ name, times, values }));
  return { id: motionCatalog[i].id, name: clip.name, duration: clip.duration, rig: known.get(key), tracks };
});
const bytes = pack({ rigs, dances }), bundle = gzipSync(bytes, { level: 9 });

// Nothing may be lost on the way: every key back within a hundredth of a degree and a tenth of a millimetre.
let turn = 0, shift = 0, late = 0;
unpack(bytes.buffer).dances.forEach((dance, i) => dance.tracks.forEach((track, j) => {
  const from = dances[i].tracks[j]; assert.equal(track.values.length, from.values.length, `${dance.id} ${track.name}`);
  for (let k = 0; k < from.times.length; k++) late = Math.max(late, Math.abs(track.times[k] - from.times[k]));
  if (track.values.length / track.times.length === 3) { for (let k = 0; k < from.values.length; k++) shift = Math.max(shift, Math.abs(track.values[k] - from.values[k])); return; }
  for (let k = 0; k < from.values.length; k += 4) {
    const gap = sign => Math.hypot(...[0, 1, 2, 3].map(n => track.values[k + n] * sign - from.values[k + n] / Math.hypot(...from.values.slice(k, k + 4))));
    turn = Math.max(turn, 2 * Math.min(gap(1), gap(-1)) * 180 / Math.PI);
  }
}));
assert.ok(turn < .01 && shift < .01 && late < 1e-4, `lossy: ${turn} degrees, ${shift} cm, ${late} s`);
writeFileSync('assets/public/motions/captured.bin.gz', bundle);
console.log(`${dances.length} dances, ${rigs.length} rigs, ${(bundle.length / 1048576).toFixed(1)} MiB (${(bytes.length / 1048576).toFixed(1)} unpacked); off by at most ${turn.toFixed(4)} degrees, ${shift.toFixed(4)} cm, ${(late * 1000).toFixed(3)} ms`);
