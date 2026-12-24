// Card pictures for the captured styles: eight counts of one of their dances, on the same body
// and in the same light as the keyed ones.
//   node scripts/dances/captured.mjs && node scripts/dances/install.mjs
// Fits each dance to the studio's dance rig, finds the eight counts that close into a loop best,
// and has Blender (picture.py) photograph them into .cache/dances/strips/<style>.png.
import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { gunzipSync } from 'node:zlib';
import * as THREE from 'three';
import { unpack } from '../../src/dance-pack.mjs';
import { motionRhythm } from '../../src/motion-rhythm.mjs';
import { motionCatalog } from '../../src/motions.mjs';
import { retarget } from '../../src/retarget.ts';

process.chdir(path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..'));
/** The dance that introduces each style, and the picture its card rests on. */
const posters = { popping: ['robot-remix', 30], house: ['cutting-shapes'], battle: ['toprock'], popstar: ['thriller-groove'], afro: ['olodum'], disco: ['charleston', 12], street: ['hiphop'], club: ['ymca'], flow: ['ballet-flow', 6] };
const chosen = process.argv.slice(2).length ? process.argv.slice(2) : Object.keys(posters);
const FRAMES = 48, folder = '.cache/dances/captured'; mkdirSync(folder, { recursive: true }); mkdirSync('.cache/dances/strips', { recursive: true });

const rigFrom = bones => new Map(bones.map(b => { const node = new THREE.Bone(); node.name = b.name; return [b.key, { node, world: new THREE.Quaternion().fromArray(b.world), parent: new THREE.Quaternion().fromArray(b.parent), position: new THREE.Vector3().fromArray(b.position), rotation: new THREE.Quaternion().fromArray(b.rotation) }]; }));
const key = name => name.replace(/^mixamorig\d*[:_]?/i, '').replace(/[^a-z0-9]/gi, '').toLowerCase();
const stage = rigFrom(JSON.parse(readFileSync('scripts/mocap/rig.json', 'utf8')).bones.map(b => ({ key: key(b.name), name: b.name, world: b.world, parent: b.parentWorld, position: b.position, rotation: b.rotation })));
const raw = gunzipSync(readFileSync('assets/public/motions/captured.bin.gz')), library = unpack(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
const smooth = x => x * x * x * (x * (x * 6 - 15) + 10);
const visible = /(Hips|Spine\d?|Head|Arm|Leg)\./;

/** Eight counts of a dance as 48 poses that run back into their own beginning. */
function loop(id, first = 0) {
  const dance = library.dances.find(d => d.id === id), meta = motionCatalog.find(m => m.id === id), rhythm = motionRhythm[id] ?? { start: 0, tempo: 120, cycle: dance.duration, beats: dance.duration * 2 };
  const clip = new THREE.AnimationClip(dance.name, dance.duration, dance.tracks.map(t => t.values.length / t.times.length === 3 ? new THREE.VectorKeyframeTrack(t.name, t.times, t.values) : new THREE.QuaternionKeyframeTrack(t.name, t.times, t.values)));
  const fitted = retarget(clip, rigFrom(library.rigs[dance.rig]), stage), curves = fitted.tracks.map(t => ({ name: t.name, size: t.getValueSize(), at: t.createInterpolant() }));
  const count = 60 / rhythm.tempo, length = 8 * count, whole = Math.abs(rhythm.cycle - length) < .02 && rhythm.loop, blend = whole ? 0 : count * 1.5;
  const time = t => whole ? ((t % rhythm.cycle) + rhythm.cycle) % rhythm.cycle : Math.min(dance.duration, Math.max(0, t));
  const angle = (a, b) => 2 * Math.acos(Math.min(1, Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])));
  const starts = []; for (let n = 0; rhythm.start + n * count + length <= dance.duration + .02; n++) starts.push(rhythm.start + n * count);
  if (!starts.length) starts.push(rhythm.start);
  const looks = curves.filter(c => c.size === 4 && visible.test(c.name));
  const score = start => { let gap = 0, life = 0; for (const c of looks) { gap += angle([...c.at.evaluate(time(start))], [...c.at.evaluate(time(start + length))]); let last; for (let i = 0; i <= 16; i++) { const v = [...c.at.evaluate(time(start + length * i / 16))]; if (last) life += angle(last, v); last = v; } } return gap - life * .06 + (start - blend < 0 && !whole ? .5 : 0); };
  const start = starts.map(s => [score(s), s]).sort((a, b) => a[0] - b[0])[0][1];
  const poses = curves.map(({ name, size, at }) => ({ name, size, values: Array.from({ length: FRAMES + 1 }, (_, i) => {
    const t = start + length * ((i + first) % FRAMES) / FRAMES, here = [...at.evaluate(time(t))], left = (length - (t - start)) / blend;
    if (!blend || left >= 1) return here;
    const early = [...at.evaluate(time(t - length))], w = smooth(1 - left);
    return size === 4 ? new THREE.Quaternion(...here).slerp(new THREE.Quaternion(...early), w).toArray() : here.map((v, k) => v + (early[k] - v) * w);
  }).flat() }));
  return { poses, note: `${meta.label} from count ${((start - rhythm.start) / count).toFixed(0)} of ${starts.length + 7}, ${rhythm.tempo} BPM` };
}

/** The reference body with the poses as its animation, one pose a frame at 24 fps. */
function body(poses) {
  const glb = readFileSync('assets/reference/motion-candidates/canonical-rig.glb'), size = glb.readUInt32LE(12), json = JSON.parse(glb.subarray(20, 20 + size)), bin = glb.subarray(28 + size, 28 + size + glb.readUInt32LE(20 + size));
  const times = Float32Array.from({ length: FRAMES + 1 }, (_, i) => i / 24), parts = [bin, Buffer.alloc((4 - bin.length % 4) % 4)]; let end = bin.length + parts[1].length;
  const add = (values, type, count, extra) => { const data = Buffer.from(Float32Array.from(values).buffer); json.bufferViews.push({ buffer: 0, byteOffset: end, byteLength: data.length }); json.accessors.push({ bufferView: json.bufferViews.length - 1, componentType: 5126, count, type, ...extra }); parts.push(data); end += data.length; return json.accessors.length - 1; };
  const clock = add(times, 'SCALAR', times.length, { min: [0], max: [times.at(-1)] }), channels = [], samplers = [];
  for (const { name, size, values } of poses) {
    const split = name.lastIndexOf('.'), node = json.nodes.findIndex(n => key(n.name ?? '') === key(name.slice(0, split))); if (node < 0) continue;
    samplers.push({ input: clock, output: add(values, size === 4 ? 'VEC4' : 'VEC3', times.length), interpolation: 'LINEAR' }); channels.push({ sampler: samplers.length - 1, target: { node, path: size === 4 ? 'rotation' : 'translation' } });
  }
  json.animations = [{ name: 'Poster', channels, samplers }]; json.buffers[0].byteLength = end;
  let text = Buffer.from(JSON.stringify(json)); text = Buffer.concat([text, Buffer.alloc((4 - text.length % 4) % 4, 32)]);
  const head = (length, type) => { const b = Buffer.alloc(8); b.writeUInt32LE(length, 0); b.write(type, 4, 'latin1'); return b; }, start = Buffer.alloc(12);
  start.write('glTF', 0); start.writeUInt32LE(2, 4); start.writeUInt32LE(28 + text.length + end, 8);
  return Buffer.concat([start, head(text.length, 'JSON'), text, head(end, 'BIN\0'), ...parts]);
}

const blender = process.env.BLENDER_PATH ?? '.cache/blender/blender-5.2.3-windows-x64/blender.exe';
await Promise.all(chosen.map(async style => {
  const [id, first] = posters[style], { poses, note } = loop(id, first), file = `${folder}/${style}.glb`; writeFileSync(file, body(poses));
  const code = await new Promise((resolve, reject) => { const child = spawn(blender, ['--background', '--factory-startup', '--python-exit-code', '1', '--python', 'scripts/dances/captured.py', '--', file, style], { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true }); let log = ''; child.stdout.on('data', d => { log += d; }); child.stderr.on('data', d => { log += d; }); child.on('error', reject); child.on('exit', c => { if (c) console.error(log.slice(-1500)); resolve(c); }); });
  if (code) throw new Error(`${style}: Blender stopped with ${code}`);
  console.log(`${style.padEnd(8)} ${note}`);
}));
