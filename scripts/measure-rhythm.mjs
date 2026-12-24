// Measure the rhythm danced in every shared take and write src/motion-rhythm.mjs.
//
//   node scripts/measure-rhythm.mjs [--check] [--verbose]
//
// Most library clips were recorded to music but carry no tempo. This poses each
// clip's own skeleton, finds how many beats it dances and where the first one
// falls, so the director can put every step on the song's beat:
//   - hands and feet slow down as a hit or a landing arrives, once or twice a beat;
//   - the hips drop once a beat in any bouncing step, lowest just after it.
// The captured dances were resampled on their soundtracks' beat grids, so their
// answer is known. They calibrate the phases below and check the method.
import { readFileSync, writeFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { fileURLToPath } from 'node:url';
import * as THREE from 'three';
import { motionCatalog } from '../src/motions.mjs';

const root = new URL('../', import.meta.url), verbose = process.argv.includes('--verbose');
const library = JSON.parse(gunzipSync(readFileSync(new URL('assets/public/motions/library.json.gz', root))));
const fps = 60, joints = ['hips', 'head', 'lefthand', 'righthand', 'leftfoot', 'rightfoot'];
const parents = { spine: 'hips', spine1: 'spine', spine2: 'spine1', neck: 'spine2', head: 'neck' };
for (const side of ['left', 'right']) Object.assign(parents, { [`${side}shoulder`]: 'spine2', [`${side}arm`]: `${side}shoulder`, [`${side}forearm`]: `${side}arm`, [`${side}hand`]: `${side}forearm`, [`${side}upleg`]: 'hips', [`${side}leg`]: `${side}upleg`, [`${side}foot`]: `${side}leg` });

/** World positions of the tracked joints at 60 fps, with horizontal root travel removed as on stage. */
function pose(entry) {
  const bones = new Map(entry.rig.map(b => [b.key, { ...b, node: Object.assign(new THREE.Object3D(), { name: b.name }) }]));
  const base = new THREE.Object3D(); base.quaternion.fromArray(bones.get('hips').parent);
  for (const [key, bone] of bones) {
    bone.node.position.fromArray(bone.position); bone.node.quaternion.fromArray(bone.rotation);
    if (key === 'hips') base.add(bone.node); else if (parents[key]) bones.get(parents[key]).node.add(bone.node);
  }
  const tracks = entry.clip.tracks.map(t => {
    const split = t.name.lastIndexOf('.'), name = t.name.slice(0, split), bone = [...bones.values()].find(b => b.name === name);
    const quaternion = t.name.endsWith('.quaternion'), Type = quaternion ? THREE.QuaternionKeyframeTrack : THREE.VectorKeyframeTrack;
    return bone && /quaternion|position/.test(t.name) && { bone, quaternion, at: new Type(t.name, t.times, t.values).createInterpolant() };
  }).filter(t => t && (t.quaternion || t.bone.key === 'hips'));
  const count = Math.floor(entry.clip.duration * fps), out = Object.fromEntries(joints.map(j => [j, new Float64Array(count * 3)]));
  const height = bones.get('head').node, v = new THREE.Vector3();
  base.updateMatrixWorld(true); const scale = 1 / (height.getWorldPosition(v).y || 1);
  for (let i = 0; i < count; i++) {
    for (const t of tracks) (t.quaternion ? t.bone.node.quaternion : t.bone.node.position).fromArray(t.at.evaluate(i / fps));
    base.updateMatrixWorld(true);
    const hips = bones.get('hips').node.getWorldPosition(new THREE.Vector3());
    for (const j of joints) { bones.get(j).node.getWorldPosition(v); v.x -= hips.x; v.z -= hips.z; v.multiplyScalar(scale).toArray(out[j], i * 3); }
  }
  const rotations = tracks.filter(t => t.quaternion), a = new THREE.Quaternion(), b = new THREE.Quaternion();
  const gap = rotations.reduce((sum, t) => sum + a.fromArray(t.at.evaluate(0)).angleTo(b.fromArray(t.at.evaluate(entry.clip.duration))), 0) / rotations.length * 180 / Math.PI;
  return { out, count, gap };
}

function signals({ out, count }, loop) {
  const at = i => loop ? ((i % count) + count) % count : Math.min(count - 1, Math.max(0, i));
  const speed = new Float64Array(count), hip = Float64Array.from({ length: count }, (_, i) => out.hips[i * 3 + 1]);
  const kernel = [.04, .11, .2, .3, .2, .11, .04];
  for (const joint of joints) {
    const p = out[joint], raw = Float64Array.from({ length: count }, (_, i) => { const a = at(i - 1) * 3, b = at(i + 1) * 3; return Math.hypot(p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]) * fps / 2; });
    const mean = raw.reduce((s, x) => s + x, 0) / count;
    for (let i = 0; i < count; i++) speed[i] += Math.min(3, kernel.reduce((s, k, j) => s + k * raw[at(i + j - 3)], 0) / (mean + .05));
  }
  return { raw: speed, speed: prepare(speed, loop), hip: prepare(hip, loop) };
}
/** Weighting, average and spread of a signal, shared by every tempo tried on it. */
function prepare(x, loop) {
  const n = x.length, w = Float64Array.from({ length: n }, (_, i) => loop ? 1 : .5 - .5 * Math.cos(2 * Math.PI * (i + 1) / (n + 1)));
  const total = w.reduce((s, v) => s + v, 0), mean = x.reduce((s, v, i) => s + v * w[i], 0) / total;
  const spread = Math.sqrt(x.reduce((s, v, i) => s + (v - mean) ** 2 * w[i], 0) / total) + 1e-9;
  return { weighted: x.map((v, i) => (v - mean) * w[i]), scale: 2 / total / spread };
}
/** Strength (relative to the signal's own variation) and phase of a periodic component, `hz` cycles per second. */
function component({ weighted, scale }, hz) {
  const turn = 2 * Math.PI * hz / fps, tc = Math.cos(turn), ts = Math.sin(turn);
  let re = 0, im = 0, c = 1, s = 0;
  for (let i = 0; i < weighted.length; i++) { re += weighted[i] * c; im += weighted[i] * s; const next = c * tc - s * ts; s = s * tc + c * ts; c = next; }
  // `peak`: where in its cycle, 0 to 1, the component is highest.
  return { size: Math.hypot(re, im) * scale, peak: ((Math.atan2(im, re) / (2 * Math.PI)) % 1 + 1) % 1 };
}
const wrap = x => x - Math.round(x);

function evidence(s, hz) {
  const once = component(s.speed, hz), twice = component(s.speed, hz * 2), bounce = component(s.hip, hz), bar = component(s.hip, hz / 2);
  return { once, twice, bounce, score: (.6 * once.size + twice.size + .8 * bounce.size + .3 * bar.size) * Math.exp(-(((Math.log2(hz * 60 / 116)) / .62) ** 2)) };
}
/**
 * Where the first beat falls, as a fraction of a beat after the clip starts:
 * the offset at which limbs arrive (slow) on the beat and travel (fast) between
 * beats, with the hips' low point just after the beat as a second opinion.
 */
function firstBeat({ bounce }, raw, beat) {
  // On the captured dances the hips are lowest .05 after the beat.
  const low = bounce.peak + .5 - .05; let best = { value: -Infinity, at: 0 };
  for (let step = -20; step < 20; step++) {
    const at = step / 40; let on = 0, off = 0, n = 0, m = 0;
    for (let i = 0; i < raw.length; i++) {
      const phase = Math.abs(wrap(i / fps / beat - at));
      if (phase < .12) { on += raw[i]; n++; } else if (phase > .38) { off += raw[i]; m++; }
    }
    const settle = Math.log((off / m) / (on / n)), value = settle + (bounce.size > .2 ? .35 * bounce.size * Math.cos(2 * Math.PI * (at - low)) : 0) - Math.abs(at) * .02;
    if (value > best.value) best = { value, at, settle };
  }
  return { at: best.at, by: best.settle > .12 ? 'landing' : bounce.size > .4 ? 'bounce' : 'weak' };
}
/** A strike lands on the beat nearest its furthest reach. */
function strike(p, seconds) {
  let best = 0, when = 0;
  for (const joint of ['leftfoot', 'rightfoot', 'lefthand', 'righthand']) for (let i = 0; i < p.count; i++) { const reach = Math.hypot(p.out[joint][i * 3], p.out[joint][i * 3 + 2]) * (joint.endsWith('foot') ? 1 : .9); if (reach > best) { best = reach; when = i / fps; } }
  return { at: wrap(when / seconds), by: 'strike' };
}

const strikes = new Set(['side-kick', 'roundhouse', 'spinning-back-kick', 'jab-cross']);
const table = {}, calibration = [];
for (const [index, meta] of motionCatalog.entries()) {
  const entry = library[index], duration = entry.clip.duration, p = pose(entry), loop = p.gap < .6, s = signals(p, loop);
  // Whole gestures repeat inside four- and eight-count phrases, so they must span whole bars.
  const gesture = meta.fullBody && !meta.routine, candidates = [];
  const low = duration * 74 / 60, high = duration * 168 / 60;
  if (loop) for (let n = Math.max(2, Math.ceil(low)); n <= high; n++) {
    if (gesture && n % 4) continue;
    const e = evidence(s, n / duration);
    candidates.push({ beats: n, cycle: duration, ...e, score: e.score * (n % 4 === 0 ? 1.12 : n % 2 === 0 ? 1 : .9) });
  } else for (let hz = 74 / 60; hz <= 168 / 60; hz += Math.min(.006, .06 / duration)) {
    const n = Math.floor((duration - .18) * hz / 4 + 1e-6) * 4 || Math.floor((duration - .18) * hz / 2) * 2;
    candidates.push({ beats: n, cycle: n / hz, ...evidence(s, hz) });
  }
  candidates.sort((a, b) => b.score - a.score);
  let best = candidates[0];
  const other = candidates.find(c => Math.abs(Math.log2((c.beats / c.cycle) / (best.beats / best.cycle))) > .06);
  if (meta.counted) { calibration.push({ id: meta.id, bpm: 60 * best.beats / best.cycle }); continue; }
  // Weak evidence: keep whole bars nearest the library's usual 120 BPM, on the clip's own loop.
  const sure = best.score > .4 && best.score > (other?.score ?? 0) * 1.08;
  if (!sure && loop) best = candidates.filter(c => c.beats % 4 === 0).sort((a, b) => Math.abs(Math.log2(a.beats / duration / 2)) - Math.abs(Math.log2(b.beats / duration / 2)))[0] ?? best;
  const beat = best.cycle / best.beats, start = strikes.has(meta.id) ? strike(p, beat) : firstBeat(best, s.raw, beat);
  table[meta.id] = { beats: best.beats, cycle: +best.cycle.toFixed(4), start: +(start.at * beat).toFixed(3), tempo: +(60 / beat).toFixed(1), loop, by: start.by };
  if (verbose) console.log(meta.id.padEnd(20), `${duration.toFixed(2)}s`.padEnd(8), loop ? 'loop ' : 'blend', `${String(best.beats).padStart(3)} beats ${(60 / beat).toFixed(1).padStart(6)} BPM  start ${start.at.toFixed(2).padStart(5)} by ${start.by.padEnd(8)}`, sure ? 'sure' : 'weak', candidates.slice(0, 4).map(c => `${c.beats}:${c.score.toFixed(2)}`).join(' '));
}
const good = calibration.filter(c => Math.abs(c.bpm / 120 - 1) < .015);
console.log(`Calibration: ${good.length} of ${calibration.length} beat-gridded dances measured at their true 120 BPM${good.length < calibration.length ? ` (missed: ${calibration.filter(c => !good.includes(c)).map(c => `${c.id} ${c.bpm.toFixed(1)}`).join(', ')})` : ''}`);
if (good.length < calibration.length * .8) throw new Error('The rhythm measurement no longer recovers the known tempos.');
const text = `// Generated by scripts/measure-rhythm.mjs from the shared motion library. Do not edit by hand.
// beats: counts danced in one loop. cycle: seconds per loop. start: seconds from the clip's first frame to a beat.
// tempo: BPM the steps were danced at. loop: the clip ends exactly where it begins, so no crossfade is needed.
// by: what placed the beat: limbs landing, the hips' bounce, a strike's reach, or only a weak preference.
/** @type {Record<string, { beats: number, cycle: number, start: number, tempo: number, loop: boolean, by: string }>} */
export const motionRhythm = {
${Object.entries(table).map(([id, r]) => `  '${id}': { beats: ${r.beats}, cycle: ${r.cycle}, start: ${r.start}, tempo: ${r.tempo}, loop: ${r.loop}, by: '${r.by}' },`).join('\n')}
};
`;
const target = fileURLToPath(new URL('src/motion-rhythm.mjs', root));
if (process.argv.includes('--check')) { if (readFileSync(target, 'utf8').replace(/\r/g, '') !== text) throw new Error('src/motion-rhythm.mjs is out of date: run node scripts/measure-rhythm.mjs'); console.log('src/motion-rhythm.mjs is current.'); }
else { writeFileSync(target, text); console.log(`${Object.keys(table).length} takes written to src/motion-rhythm.mjs`); }
