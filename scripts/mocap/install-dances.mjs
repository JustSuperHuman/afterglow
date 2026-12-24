// Add the captured dances to the shared motion library and record where each came from.
//   node scripts/mocap/install-dances.mjs
// Reads the composed clips (compose.py --sheet) for every catalog entry in the
// 'captured' collection, replaces any earlier captured entries in
// assets/public/motions/library.json.gz, and updates both sources.json files.
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { gunzipSync, gzipSync } from 'node:zlib';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import { motionCatalog } from '../../src/motions.mjs';

const libraryPath = 'assets/public/motions/library.json.gz';
const library = JSON.parse(gunzipSync(readFileSync(libraryPath)));
const sheet = JSON.parse(readFileSync('scripts/mocap/dances.json', 'utf8'));
const videos = new Map(JSON.parse(readFileSync('scripts/mocap/sources.json', 'utf8')).videos.map(v => [v.id, v]));
const base = motionCatalog.findIndex(m => m.collection === 'captured');
assert.ok(base > 0 && motionCatalog.slice(base).every(m => m.collection === 'captured'), 'captured dances must close the catalog');
assert.ok(library.length >= base, 'library is missing shared motions');
// Every Mixamo take from the first expansion onward shares the canonical rig.
const rig = library[base - 1].rig;
const sha = text => createHash('sha256').update(text).digest('hex');
// A stable id per dance keeps the bundle byte-identical between runs.
const uuid = id => { const h = sha(`afterglow-captured/${id}`); return `${h.slice(0, 8)}-${h.slice(8, 12)}-4${h.slice(13, 16)}-a${h.slice(17, 20)}-${h.slice(20, 32)}`; };

const entries = [], records = [];
for (const meta of motionCatalog.slice(base)) {
  const dance = sheet.dances.find(d => d.id === meta.id);
  assert.ok(dance, `${meta.id}: not in scripts/mocap/dances.json`);
  const file = `assets/reference/motions/captured-dances/${meta.id}.json`;
  assert.ok(existsSync(file), `${file} is missing: run compose.py --sheet scripts/mocap/dances.json`);
  const bytes = readFileSync(file), source = JSON.parse(bytes);
  const counts = dance.blocks.reduce((sum, block) => sum + block.counts, 0);
  // The stage counts a clip as (duration - 0.32 s seam) at 120 BPM: exact here by construction.
  assert.equal(source.duration, counts / 2 + .32, `${meta.id}: duration does not match its counts`);
  assert.ok(source.tracks.every(t => t.times.every(Number.isFinite) && t.values.every(Number.isFinite)), `${meta.id}: invalid keyframes`);
  assert.equal(dance.tempo, meta.tempo, `${meta.id}: tempo differs between the catalog and the dance sheet`);
  const clip = JSON.parse(JSON.stringify({ name: meta.label, duration: source.duration, tracks: source.tracks.map(({ name, times, values, type }) => ({ name, times, values, type })), uuid: uuid(meta.id), blendMode: 2500, userData: '{}' }));
  entries.push({ clip, rig });
  const used = [...new Set(dance.blocks.map(b => b.src))];
  records.push({
    id: meta.id, label: meta.label, energy: meta.energy, family: meta.family, file: `captured-dances/${meta.id}.json`,
    source: used.map(id => `https://www.youtube.com/watch?v=${id}`), credits: used.map(id => `${videos.get(id).channel}: ${videos.get(id).title}`),
    duration: source.duration, sha256: sha(bytes), routine: true, counted: true, tempo: meta.tempo, counts, blocks: dance.blocks,
    method: 'Video motion capture: NLF body pose per frame, floor-aligned and retargeted to the canonical rig, resampled on the soundtrack\'s beat grid (scripts/mocap).',
    license: 'Derived from the listed videos for local, noncommercial use. NLF model weights are released for noncommercial research. Choreography belongs to the dancers.',
    bundledSha256: sha(JSON.stringify(clip)),
  });
  console.log(`${meta.id}: ${counts} counts, ${source.duration.toFixed(2)} s, from ${used.join(' + ')}`);
}
const bundle = gzipSync(JSON.stringify([...library.slice(0, base), ...entries]), { level: 9 });
writeFileSync(libraryPath, bundle);
for (const path of ['assets/public/motions/sources.json', 'assets/reference/motions/sources.json']) {
  if (!existsSync(path)) continue;
  const kept = JSON.parse(readFileSync(path, 'utf8')).filter(s => !records.some(r => r.id === s.id) && !s.counted);
  const next = path.includes('/public/') ? records : records.map(({ bundledSha256, ...rest }) => rest);
  writeFileSync(path, JSON.stringify([...kept, ...next], null, 2) + '\n');
}
console.log(`${base + entries.length} motions, ${(bundle.length / 1048576).toFixed(1)} MiB compressed. Now run node scripts/pack-dances.mjs for the studio.`);
