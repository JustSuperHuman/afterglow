// Write the shared dance rig's rest pose and a relaxed hand pose for the
// capture solver (scripts/mocap/rig.json). Re-run only if the rig changes.
import { readFileSync, writeFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';

const library = JSON.parse(gunzipSync(readFileSync('assets/public/motions/library.json.gz')));
const { nodes } = JSON.parse(readFileSync('assets/reference/motions/canonical-rig.json'));
const parentOf = new Map();
for (const node of nodes) for (const child of node.children) parentOf.set(nodes[child].name, node.name);
// Entries 4+ share the canonical rig; take the bone order of its tracks.
const entry = library.find((e, i) => i >= 4 && e.rig.length === 52);
const byName = new Map(entry.rig.map(b => [b.name, b]));
const order = [];
const visit = name => { if (byName.has(name)) order.push(name); for (const node of nodes) if (parentOf.get(node.name) === name) visit(node.name); };
visit('Armature');

// Relaxed fingers: the mean finger rotation over the long Mixamo dance takes.
const fingers = {};
const takes = library.filter((e, i) => i >= 20 && i <= 31);
for (const name of order.filter(n => /Hand(Thumb|Index|Middle|Ring|Pinky)/.test(n))) {
  const sum = [0, 0, 0, 0];
  for (const { clip } of takes) {
    const track = clip.tracks.find(t => t.name === `${name}.quaternion`);
    if (!track) continue;
    const ref = track.values.slice(0, 4);
    for (let i = 0; i < track.values.length; i += 4) {
      const q = track.values.slice(i, i + 4), sign = q[0] * ref[0] + q[1] * ref[1] + q[2] * ref[2] + q[3] * ref[3] < 0 ? -1 : 1;
      for (let k = 0; k < 4; k++) sum[k] += q[k] * sign;
    }
  }
  const rest = byName.get(name).rotation;
  if (sum[0] * rest[0] + sum[1] * rest[1] + sum[2] * rest[2] + sum[3] * rest[3] < 0) for (let k = 0; k < 4; k++) sum[k] = -sum[k];
  const length = Math.hypot(...sum);
  fingers[name] = sum.map(v => v / length);
}
const bones = order.map(name => ({ name, key: byName.get(name).key, parent: byName.has(parentOf.get(name)) ? parentOf.get(name) : null, ...Object.fromEntries(['world', 'parent', 'position', 'rotation'].map(k => [k === 'parent' ? 'parentWorld' : k, byName.get(name)[k]])) }));
writeFileSync('scripts/mocap/rig.json', JSON.stringify({ bones, fingers, trackOrder: entry.clip.tracks.map(t => t.name) }, null, 1));
console.log(`${bones.length} bones, ${Object.keys(fingers).length} finger joints`);
