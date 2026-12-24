// Compare the temporal smoothness of captured dances with the Mixamo takes.
// roughness = mean frame-to-frame change of angular velocity / mean angular velocity (lower is smoother).
import { readFileSync, readdirSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { motionCatalog } from '../../src/motions.mjs';
const bones = ['Hips', 'Spine2', 'Head', 'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase', 'LeftArm', 'LeftForeArm', 'LeftHand', 'RightUpLeg', 'RightLeg', 'RightFoot', 'RightArm', 'RightForeArm', 'RightHand'];
export function roughness(clip) {
  const out = {};
  for (const bone of bones) {
    const track = clip.tracks.find(t => t.name === `${bone}.quaternion`); if (!track) continue;
    const v = track.values, n = v.length / 4, dt = track.times[1] - track.times[0], speed = [];
    for (let i = 1; i < n; i++) { let dot = 0; for (let k = 0; k < 4; k++) dot += v[i * 4 + k] * v[i * 4 - 4 + k]; speed.push(2 * Math.acos(Math.min(1, Math.abs(dot))) * 180 / Math.PI / dt); }
    let change = 0, total = 0, peak = 0; for (let i = 1; i < speed.length; i++) { change += Math.abs(speed[i] - speed[i - 1]); total += speed[i]; peak = Math.max(peak, speed[i]); }
    out[bone] = { rough: change / Math.max(1e-6, total), mean: total / speed.length, peak };
  }
  return out;
}
const fmt = r => bones.map(b => r[b] ? r[b].rough.toFixed(2) : ' -- ').join(' ');
if (process.argv[1].endsWith('roughness.mjs')) {
  console.log('clip'.padEnd(18), bones.map(b => b.replace('Left', 'L').replace('Right', 'R').slice(0, 4).padEnd(4)).join(' '));
  const library = JSON.parse(gunzipSync(readFileSync('assets/public/motions/library.json.gz')));
  for (const id of ['house-shuffle', 'house-party', 'shuffle', 'k-pop', 'hiphop-arms', 'running-man']) console.log(id.padEnd(18), fmt(roughness(library[motionCatalog.findIndex(m => m.id === id)].clip)));
  console.log('-- captured');
  const dir = process.argv[2] ?? 'assets/reference/motions/captured-dances';
  for (const file of readdirSync(dir).filter(f => f.endsWith('.json') && !f.endsWith('.info.json'))) { const r = roughness(JSON.parse(readFileSync(`${dir}/${file}`))); console.log(file.replace('.json', '').padEnd(18), fmt(r), ' mean speed L leg', r.LeftLeg.mean.toFixed(0), 'peak', r.LeftLeg.peak.toFixed(0)); }
}
