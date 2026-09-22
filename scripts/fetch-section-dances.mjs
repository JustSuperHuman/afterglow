import { readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import { motionCatalog } from '../src/motions.mjs';

// Pin take identity, not the mutable display label. Keep the source bytes and
// their provenance together so the portable build works entirely offline.
const takes = {
  'house-party': 'mx-house-dance-variation-two-c9c6e5b1b96c',
  'house-shuffle': 'mx-house-dance-variation-3-c9c6f609b96c',
  charleston: 'mx-dance-swing-charleston-c9c6f6d0b96c',
  'shim-sham': 'mx-swing-dance-shim-sham-variation-1-c9c76dd3b96c',
  'thriller-groove': 'mx-thriller-dance-part-2-c9c9678eb96c',
  'thriller-strut': 'mx-thriller-dance-part-3-c9c969f6b96c',
  'thriller-finale': 'mx-thriller-dance-part-4-c9c966b9b96c',
  'k-pop': 'mx-the-popular-k-pop-dance-c9cbeca5b96c',
  'shopping-cart': 'mx-shopping-cart-silly-dance-c9c73276b96c',
  'hiphop-arms': 'mx-hip-hop-dancing-with-arms-c9c7386db96c',
  afoxe: 'mx-afoxe-samba-reggae-dance-c9c6f519b96c',
  'slide-combo': 'mx-slide-hip-hop-dance-variation-one-c9c734bbb96c',
  'capoeira-kicks': 'mx-capoeira-kicks-c9c6f3bdb96c',
  'capoeira-ginga': 'mx-capoeira-idle-c9c6f2d7b96c',
  'side-kick': 'mx-side-kick-c9c7f59ab96c',
  roundhouse: 'mx-a-roundhouse-kick-to-the-side-of-an-opponent-c9c7fc2eb96c',
  'spinning-back-kick': 'mx-mma-spinning-back-kick-c9cd2845b96c',
  'jab-cross': 'mx-boxing-jab-cross-combo-c9c7060bb96c',
  'eight-punch': 'mx-eight-punch-combo-c9caf5b4b96c',
  'boxing-bounce': 'mx-bouncing-boxing-idle-c9cadd1ab96c',
  ymca: 'mx-doing-the-ymca-dance-c9cd47f8b96c',
  'chicken-dance': 'mx-doing-the-chicken-dance-c9cd46a9b96c',
  twist: 'mx-doing-the-twist-dance-c9cd48dfb96c',
  shuffle: 'mx-doing-the-shuffling-dance-c9cd49a6b96c',
  'crazy-legs': 'mx-swing-dance-charleston-crazy-legs-c9c76ac3b96c',
  'african-rainbow': 'mx-female-african-rainbow-dance-c9c651aeb96c',
  'brooklyn-uprock': 'mx-breakdance-brooklyn-style-uprocking-c9cc1b0fb96c',
  'ballet-flow': 'mx-ballet-dance-variation-one-c9c6eb62b96c',
  olodum: 'mx-samba-dance-olodum-variation-two-c9c6e81bb96c',
  'robot-remix': 'mx-hip-hop-robot-dance-variation-two-c9c6ed9eb96c',
};
const libraryURL = 'https://three.ws/api/animations/library';
const response = await fetch(libraryURL);
assert.ok(response.ok, `Library HTTP ${response.status}`);
const library = await response.json();
const sources = JSON.parse(await readFile('assets/reference/motions/sources.json', 'utf8'));
for (const [id, name] of Object.entries(takes)) {
  const meta = motionCatalog.find(m => m.id === id);
  const recorded = sources.find(s => s.id === id);
  if (recorded?.sourceId === name && recorded.routine === !!meta.routine) {
    const local = await readFile(`assets/reference/motions/${id}.json`).catch(() => null);
    if (local && createHash('sha256').update(local).digest('hex') === recorded.sha256) continue;
  }
  const take = library.clips.find(clip => clip.name === name);
  assert.ok(take, `Missing take: ${name}`);
  const response = await fetch(take.url);
  assert.ok(response.ok, `${id}: HTTP ${response.status}`);
  const bytes = Buffer.from(await response.arrayBuffer()), clip = JSON.parse(bytes);
  assert.ok(clip.duration >= (meta.routine ? 6 : 1) && clip.tracks.length >= 20, `${id}: invalid dance clip`);
  assert.ok(clip.tracks.every(t => t.times.every(Number.isFinite) && t.values.every(Number.isFinite)));
  const sha256 = createHash('sha256').update(bytes).digest('hex');
  assert.ok(!sources.some(s => s.id !== id && s.sha256 === sha256), `${id}: duplicate motion`);
  const entry = { id, label: take.label, energy: meta.energy, family: meta.family, file: `${id}.json`, source: take.url, duration: clip.duration, sha256, sourceId: name, library: libraryURL, license: 'Mixamo', routine: !!meta.routine };
  await writeFile(`assets/reference/motions/${id}.json`, bytes);
  const existing = sources.findIndex(s => s.id === id);
  if (existing < 0) sources.push(entry); else sources[existing] = entry;
  console.log(`${id}: ${clip.duration.toFixed(2)}s, ${bytes.length} bytes`);
}
await writeFile('assets/reference/motions/sources.json', JSON.stringify(sources, null, 2) + '\n');
await writeFile('assets/reference/dance-sources.json', JSON.stringify(sources, null, 2) + '\n');
