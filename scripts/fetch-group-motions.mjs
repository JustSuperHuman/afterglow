// Group moves for marshmallow mode: team dances and workout moves everyone can
// do in unison, plus genuine two-person captures for partner routines.
//   three.ws animation library (Adobe Mixamo takes, canonical Mixamo rig).
//   CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu), two-subject
//   captures recorded together in one volume. Converted here from ASF/AMC.
// Downloads are kept under assets/reference/motions/group with their hashes;
// the runtime bundle is assets/public/motions/group.json.gz. Re-running skips
// files whose recorded hash still matches.
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { gzipSync, gunzipSync } from 'node:zlib';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import * as THREE from 'three';

const root = 'assets/reference/motions/group';
await mkdir(`${root}/cmu`, { recursive: true });
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const previous = JSON.parse(await readFile(`${root}/sources.json`, 'utf8').catch(() => '[]'));
const sources = [];

async function download(url, file) {
  const known = previous.find(s => s.file === file);
  const local = await readFile(`${root}/${file}`).catch(() => null);
  if (local && known && sha(local) === known.sha256) { sources.push(known); return local; }
  const response = await fetch(url);
  assert.ok(response.ok, `${url}: HTTP ${response.status}`);
  const bytes = Buffer.from(await response.arrayBuffer());
  await writeFile(`${root}/${file}`, bytes);
  sources.push({ file, url, sha256: sha(bytes), bytes: bytes.length, fetched: new Date().toISOString().slice(0, 10) });
  return bytes;
}

// ------------------------------------------------------------------ three.ws takes
// kind: 'team' dances loop at their own tempo; 'workout' moves are beat-synced reps.
const takes = [
  ['team', 'macarena', 'Macarena', 'dancing-the-macarena'],
  ['team', 'cabbage-patch', 'Cabbage patch', 'silly-dancing-the-cabbage-patch'],
  ['team', 'silly-twist', 'The twist', 'silly-dancing-the-twist'],
  ['team', 'jazz-square', 'Jazz square', 'female-jazz-square-dancing'],
  ['team', 'rockette-kick', 'Rockette kick line', 'female-jazz-dancing-rockette-kick'],
  ['team', 'around-the-world', 'Around the world', 'female-jazz-dancing-around-the-world'],
  ['team', 'jazz-arm-push', 'Jazz arm push', 'female-jazz-dancing-arm-push'],
  ['team', 'salsa-side', 'Salsa side to side', 'salsa-dancing-side-to-side'],
  ['team', 'salsa-up-back', 'Salsa up and back', 'salsa-dancing-up-and-back'],
  ['team', 'salsa-twirl-clap', 'Salsa twirl and clap', 'salsa-dancing-twirl-and-clap'],
  ['team', 'salsa-double-twirl', 'Salsa double twirl', 'salsa-dancing-double-twirl'],
  ['team', 'salsa-basic', 'Salsa basic', 'female-salsa-dancing'],
  ['team', 'northern-soul-spin', 'Northern soul spin', 'northern-soul-dance-spin'],
  ['team', 'northern-soul-splits', 'Spin, dip and splits', 'northern-soul-dance-spin-dip-and-splits'],
  ['team', 'northern-soul-floor', 'Northern soul floor work', 'northern-soul-dance-spin-and-floor-work'],
  ['team', 'hiphop-step', 'Hip-hop step', 'step-hip-hop-dance'],
  ['team', 'shimmy', 'Shimmy', 'hip-hop-dancing-shimmy'],
  ['team', 'maraschino', 'Maraschino step', 'dancing-the-maraschino-step'],
  ['team', 'really-twirl', 'Hip-hop twirl', 'hip-hop-dancing-really-twirl'],
  ['team', 'locking-two', 'Locking', 'locking-hip-hop-dance-variation-two'],
  ['team', 'wave-two', 'Wave', 'wave-hip-hop-dance-variation-two'],
  ['team', 'tut-one', 'Tutting', 'tut-hip-hop-dance-variation-one'],
  ['team', 'robot-one', 'Robot', 'robot-hip-hop-dance-variation-one'],
  ['team', 'house-four', 'House', 'house-dance-variation-four'],
  ['team', 'snake-hiphop', 'Snake', 'snake-hip-hop-dance'],
  ['team', 'samba-gandy', 'Samba gandy', 'samba-gandy-variation-1'],
  ['team', 'samba-pocoto', 'Samba pocoto', 'samba-funky-pocoto-variation-1'],
  ['team', 'belly-one', 'Belly dance', 'belly-dancing-variation-one'],
  ['team', 'timid', 'Timid dancing', 'timid-dancing'],
  ['team', 'partner-salsa-one', 'Partner salsa lead', 'male-partner-salsa-variation-one'],
  ['team', 'partner-salsa-two', 'Partner salsa lead II', 'male-partner-salsa-variation-two'],
  ['workout', 'jumping-jacks', 'Jumping jacks', 'standard-jumping-jacks'],
  ['workout', 'air-squats', 'Air squats', 'air-squat-workout'],
  ['workout', 'burpees', 'Burpees', 'burpee-workout'],
  ['workout', 'push-ups', 'Push-ups', 'basic-push-up'],
  ['workout', 'jump-push-ups', 'Jump push-ups', 'jump-push-up'],
  ['workout', 'kettlebell-swings', 'Kettlebell swings', 'russian-kettlebell-swing'],
  ['workout', 'bicep-curls', 'Bicep curls', 'bicep-curl-workout'],
  ['workout', 'front-raises', 'Front raises', 'front-raises-workout'],
  ['workout', 'sumo-high-pulls', 'Sumo high pulls', 'sumo-high-pull-workout'],
  ['workout', 'sit-ups', 'Sit-ups', 'situps'],
  ['workout', 'back-squats', 'Back squats', 'back-squat-workout'],
  ['workout', 'snatch', 'Snatch', 'snatch-workout'],
  ['workout', 'boxing-warm-up', 'Boxing warm-up', 'boxing-warm-up-exercise'],
  ['workout', 'arm-stretch', 'Arm stretch', 'stretching-arms-by-pushing-the-elbows'],
];

const bundle = JSON.parse(gunzipSync(await readFile('assets/public/motions/library.json.gz')));
const canonicalRig = bundle[4].rig; // arm-wave: a three.ws take on the canonical Mixamo rig
const library = await (await fetch('https://three.ws/api/animations/library')).json();
const entries = [];
for (const [kind, id, label, slug] of takes) {
  const take = library.clips.find(c => c.name.replace(/^mx-/, '').replace(/-c9c[0-9a-f]+b96c$/, '') === slug && c.name.startsWith('mx-'));
  assert.ok(take, `three.ws take not found: ${slug}`);
  const bytes = await download(take.url, `${id}.json`), clip = JSON.parse(bytes);
  assert.ok(clip.tracks.length >= 20 && clip.tracks.every(t => t.values.every(Number.isFinite)), `${id}: invalid clip`);
  sources.at(-1).source = { library: 'three.ws animation library', take: take.name, license: 'Adobe Mixamo terms' };
  entries.push({ id, label, kind, duration: clip.duration, clip, rig: canonicalRig });
}

// ------------------------------------------------------------------ CMU two-person captures
// [id, label, subject A trial, subject B trial]
const pairs = [
  ['salsa-couple-1', 'Salsa couple', '60_01', '61_01'],
  ['salsa-couple-2', 'Salsa couple II', '60_03', '61_03'],
  ['salsa-couple-3', 'Salsa couple III', '60_05', '61_05'],
  ['salsa-couple-4', 'Salsa couple IV', '60_08', '61_08'],
  ['sync-jumping-jacks', 'Synchronized jumping jacks', '22_16', '23_16'],
  ['alt-jumping-jacks', 'Alternating jumping jacks', '22_15', '23_15'],
  ['alt-squats', 'Alternating squats', '22_14', '23_14'],
  ['chicken-duet', 'Chicken dance duet', '18_15', '19_15'],
  ['chicken-duet-2', 'Chicken dance duet II', '20_01', '21_01'],
  ['ring-around', 'Ring around the rosey', '20_09', '21_09'],
  ['high-five', 'High-five', '20_11', '21_11'],
  ['low-five', 'Low-five', '20_12', '21_12'],
  ['arm-in-arm', 'Arm in arm', '20_02', '21_02'],
  ['soldier-march', 'Soldiers march', '20_06', '21_06'],
  ['zombie-march', 'Zombie march', '20_08', '21_08'],
  ['sync-walk', 'Synchronized walk', '20_04', '21_04'],
  ['whip', 'Two-person whip', '20_10', '21_10'],
  ['hand-in-hand', 'Hand in hand', '22_08', '23_08'],
];

const toMetres = (1 / .45) * .0254; // ASF length units -> metres
// ASF/AMC "XYZ" axis order = rotate about X, then Y, then Z (static axes): R = Rz * Ry * Rx.
const staticXYZ = ([x, y, z]) => new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), z * Math.PI / 180)
  .multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), y * Math.PI / 180))
  .multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), x * Math.PI / 180));

function parseASF(text) {
  const bones = new Map([['root', { name: 'root', dof: ['tx', 'ty', 'tz', 'rx', 'ry', 'rz'], dir: new THREE.Vector3(), length: 0, axis: new THREE.Quaternion(), children: [] }]]);
  const section = name => text.split(/^:/m).find(s => s.startsWith(name)) ?? '';
  for (const block of section('bonedata').split(/\bbegin\b/).slice(1)) {
    const body = block.split(/\bend\b/)[0], field = key => body.match(new RegExp(`^\\s*${key}\\s+(.*)$`, 'm'))?.[1].trim();
    const [ax, ay, az] = field('axis').split(/\s+/).map(Number);
    bones.set(field('name'), { name: field('name'), dir: new THREE.Vector3(...field('direction').split(/\s+/).map(Number)), length: Number(field('length')) * toMetres, axis: staticXYZ([ax, ay, az]), dof: field('dof')?.split(/\s+/) ?? [], children: [] });
  }
  for (const line of section('hierarchy').split('\n').map(l => l.trim()).filter(l => l && !/^(hierarchy|begin|end)$/.test(l))) {
    const [parent, ...children] = line.split(/\s+/);
    for (const child of children) { bones.get(parent).children.push(child); bones.get(child).parent = parent; }
  }
  return bones;
}
function parseAMC(text) {
  const frames = []; let frame;
  for (const line of text.split('\n')) {
    const t = line.trim();
    if (!t || t.startsWith('#') || t.startsWith(':')) continue;
    if (/^\d+$/.test(t)) { frame = new Map(); frames.push(frame); continue; }
    const [name, ...values] = t.split(/\s+/); frame?.set(name, values.map(Number));
  }
  return frames;
}

// CMU joints -> Mixamo names. Unlisted joints (hip joints, upper neck, fingers)
// fold into the nearest listed ancestor, so their rotation is kept, not lost.
const mixamo = { root: 'Hips', lowerback: 'Spine', upperback: 'Spine1', thorax: 'Spine2', lowerneck: 'Neck', head: 'Head' };
for (const [s, side] of [['l', 'Left'], ['r', 'Right']]) Object.assign(mixamo, { [`${s}clavicle`]: `${side}Shoulder`, [`${s}humerus`]: `${side}Arm`, [`${s}radius`]: `${side}ForeArm`, [`${s}wrist`]: `${side}Hand`, [`${s}femur`]: `${side}UpLeg`, [`${s}tibia`]: `${side}Leg`, [`${s}foot`]: `${side}Foot`, [`${s}toes`]: `${side}ToeBase` });

function convert(asf, amc, fps = 30) {
  const bones = parseASF(asf), frames = parseAMC(amc), step = Math.round(120 / fps), kept = frames.filter((_, i) => i % step === 0);
  const mapped = Object.keys(mixamo).filter(n => bones.has(n)), mappedParent = name => { let p = bones.get(name).parent; while (p && !mixamo[p]) p = bones.get(p).parent; return p; };
  // Rest: every CMU segment's world frame is the global frame (T-pose), so rest rotations are identity.
  const start = new Map([['root', new THREE.Vector3()]]), order = ['root'];
  for (let i = 0; i < order.length; i++) for (const c of bones.get(order[i]).children) { const b = bones.get(order[i]); start.set(c, start.get(order[i]).clone().addScaledVector(b.dir, b.length)); order.push(c); }
  const rig = mapped.map(name => {
    const parent = mappedParent(name), position = name === 'root' ? new THREE.Vector3(0, 1, 0) : start.get(name).clone().sub(start.get(parent));
    return { key: mixamo[name].toLowerCase(), name: mixamo[name], world: [0, 0, 0, 1], parent: [0, 0, 0, 1], position: position.toArray(), rotation: [0, 0, 0, 1] };
  });
  const tracks = new Map(mapped.map(n => [n, []])), hips = [], path = [];
  for (const frame of kept) {
    const world = new Map();
    for (const name of order) {
      const b = bones.get(name), values = frame.get(name) ?? [], rot = [0, 0, 0];
      b.dof.forEach((d, k) => { if (d[0] === 'r') rot['xyz'.indexOf(d[1])] = values[k] ?? 0; });
      const local = b.axis.clone().multiply(staticXYZ(rot)).multiply(b.axis.clone().invert());
      world.set(name, name === 'root' ? local : world.get(b.parent).clone().multiply(local));
    }
    for (const name of mapped) {
      const parent = mappedParent(name), q = parent ? world.get(parent).clone().invert().multiply(world.get(name)) : world.get(name);
      tracks.get(name).push(...q.normalize().toArray());
    }
    const [tx, ty, tz] = (frame.get('root') ?? [0, 0, 0]).map(v => v * toMetres);
    hips.push(0, ty, 0);
    const forward = new THREE.Vector3(0, 0, 1).applyQuaternion(world.get('root'));
    path.push(tx, tz, Math.atan2(forward.x, forward.z));
  }
  const times = kept.map((_, i) => i / fps), standing = Math.min(...hips.filter((_, i) => i % 3 === 1).slice(0, fps)) || 1;
  rig.find(b => b.key === 'hips').position = [0, standing, 0];
  const clip = new THREE.AnimationClip('cmu', times.at(-1), [new THREE.VectorKeyframeTrack('Hips.position', times, hips), ...mapped.map(n => new THREE.QuaternionKeyframeTrack(`${mixamo[n]}.quaternion`, times, tracks.get(n)))]);
  return { clip: THREE.AnimationClip.toJSON(clip), rig, path, fps, height: standing };
}

const asfCache = new Map();
for (const [id, label, a, b] of pairs) {
  const parts = [];
  for (const trial of [a, b]) {
    const subject = trial.split('_')[0];
    if (!asfCache.has(subject)) asfCache.set(subject, String(await download(`http://mocap.cs.cmu.edu/subjects/${subject}/${subject}.asf`, `cmu/${subject}.asf`)));
    const amc = String(await download(`http://mocap.cs.cmu.edu/subjects/${subject}/${trial}.amc`, `cmu/${trial}.amc`));
    sources.at(-1).source = { library: 'CMU Graphics Lab Motion Capture Database', trial, license: 'Free for all uses; credit mocap.cs.cmu.edu (NSF EIA-0196217)' };
    parts.push(convert(asfCache.get(subject), amc));
  }
  // Frame the couple: centre them at the origin at the start and turn them so A stands on the left.
  const n = Math.min(parts[0].path.length, parts[1].path.length) / 3;
  const [ax, az] = parts[0].path, [bx, bz] = parts[1].path, cx = (ax + bx) / 2, cz = (az + bz) / 2;
  let turn = -Math.atan2(bz - az, bx - ax);
  // A couple facing upstage (walking away, say) is turned round to face the audience; B then stands on the left.
  const facing = parts.reduce((sum, part) => sum + Math.cos(part.path[2] - turn), 0) / 2;
  if (facing < -.5) turn += Math.PI;
  const place = (x, z) => [Math.cos(turn) * (x - cx) - Math.sin(turn) * (z - cz), Math.sin(turn) * (x - cx) + Math.cos(turn) * (z - cz)];
  parts.forEach((part, k) => {
    const path = [];
    for (let i = 0; i < n; i++) { const [x, z] = place(part.path[i * 3], part.path[i * 3 + 1]); path.push(+x.toFixed(4), +z.toFixed(4)); }
    entries.push({ id: `${id}/${k ? 'b' : 'a'}`, pair: id, role: k ? 'b' : 'a', label, kind: 'pair', duration: (n - 1) / part.fps, clip: part.clip, rig: part.rig, path, fps: part.fps, turn, height: part.height });
  });
}

const bytes = gzipSync(JSON.stringify(entries), { level: 9 });
await writeFile('assets/public/motions/group.json.gz', bytes);
await writeFile(`${root}/sources.json`, JSON.stringify(sources, null, 2) + '\n');
await writeFile('assets/public/motions/group-sources.json', JSON.stringify(sources.map(({ file, url, sha256, source }) => ({ file, url, sha256, ...source })), null, 2) + '\n');
console.log(`${entries.filter(e => e.kind === 'team').length} team dances, ${entries.filter(e => e.kind === 'workout').length} workout moves, ${pairs.length} partner routines; ${(bytes.length / 1e6).toFixed(1)} MB`);
