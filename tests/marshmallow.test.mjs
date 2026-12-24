import test from 'node:test';
import assert from 'node:assert/strict';
import { crew, gags, crewSchedule, crewPose, crewGag, crewActivity, ensembleCue } from '../src/marshmallow.mjs';

const bpm = 128, period = 60 / bpm;
const track = (extra = {}) => ({ bpm, duration: 420, cues: [30, 70, 110, 150, 190, 250, 310, 370].map(time => ({ type: 'impact', time, strength: 1 })), phrases: Array.from({ length: 110 }, (_, i) => ({ start: i * 16 * period, end: (i + 1) * 16 * period, energy: .3 + .7 * Math.abs(Math.sin(i * 1.7)) })), ...extra });
const backups = [{ x: -1.75, z: -1.05, r: .55, backup: true }, { x: 1.75, z: -1.05, r: .55, backup: true }];
const lead = { x: 0, z: 0, r: .6 };
// Group-move metadata as the stage passes it (the real bundle is a local asset).
const path = (n, f) => Array.from({ length: n }, (_, i) => f(i / 30)).flat();
const moves = [
  { id: 'macarena', label: 'Macarena', kind: 'team', duration: 8.2 }, { id: 'twist', label: 'The twist', kind: 'team', duration: 5.4 },
  { id: 'jumping-jacks', label: 'Jumping jacks', kind: 'workout', duration: 1.1 }, { id: 'air-squats', label: 'Air squats', kind: 'workout', duration: 1.9 },
  // A steady-spaced pair (loops) and a salsa-like pair whose spacing breathes (plays once).
  { id: 'jacks/a', pair: 'jacks', role: 'a', label: 'Synchronized jumping jacks', kind: 'pair', duration: 3.6, fps: 30, turn: .4, path: path(108, t => [-.8, .02 * Math.sin(t * 9)]) },
  { id: 'jacks/b', pair: 'jacks', role: 'b', label: 'Synchronized jumping jacks', kind: 'pair', duration: 3.6, fps: 30, turn: .4, path: path(108, () => [.8, 0]) },
  { id: 'salsa/a', pair: 'salsa', role: 'a', label: 'Salsa couple', kind: 'pair', duration: 9, fps: 30, turn: -1.2, path: path(270, t => [-.2 - .8 * Math.abs(Math.sin(t)), .3 * Math.sin(t * 2)]) },
  { id: 'salsa/b', pair: 'salsa', role: 'b', label: 'Salsa couple', kind: 'pair', duration: 9, fps: 30, turn: -1.2, path: path(270, t => [.2 + .8 * Math.abs(Math.sin(t)), -.3 * Math.sin(t * 2)]) },
];
const all = crew.map((_, i) => i);
const onStage = (t, s, obstacles) => crewPose(t, s, { beat: 0, beatPosition: t / period }, obstacles).filter(p => p.visible).length;

test('the crew opens the first drop with a few marshmallows, not all of them', () => {
  const s = crewSchedule(track(), all, moves);
  assert.equal(s.entrance, 30);
  assert.equal(onStage(29.9, s), 0);
  assert.equal(onStage(30 + 4 * period, s), 3);
});

test('marshmallows leave and come back later, and the count on stage changes', () => {
  const s = crewSchedule(track(), all, moves);
  assert.ok(s.stints.some(list => list.length >= 2), 'somebody returns');
  assert.ok(s.stints.flat().some(st => Number.isFinite(st.end)), 'somebody leaves');
  const counts = new Set(); for (let t = 40; t < s.finale; t += period) counts.add(onStage(t, s));
  assert.ok(counts.size >= 3, `varied line-ups: ${[...counts]}`);
  const exits = new Set(s.stints.flat().filter(st => st.exit).map(st => st.exit)), entries = new Set(s.stints.flat().map(st => st.enter));
  assert.ok(exits.size >= 3 && entries.size >= 3, 'varied entrances and exits');
  // Everyone is out for the finale.
  assert.equal(onStage(s.finale + 6 * period, s), crew.length);
});

test('every gag comes round, without overlapping, and its whole cast is on stage for it', () => {
  const s = crewSchedule(track(), all, moves);
  assert.deepEqual(new Set(s.windows.map(w => w.kind)), new Set(gags.map(g => g.kind)));
  for (const [a, b] of s.windows.slice(1).map((w, i) => [s.windows[i], w])) assert.ok(b.start >= a.end + 8 * period - 1e-9);
  for (const w of s.windows) {
    assert.ok(w.cast.length >= ({ tower: 4, partners: 2 }[w.kind] ?? 3), `${w.kind} cast`);
    for (const i of w.cast) assert.ok(s.stints[i].some(st => st.start + 2 * period <= w.start + period && st.end >= w.end), `${crew[i].id} stays for ${w.kind}`);
  }
  assert.equal(crewGag(s.windows[0].start + .01, s), s.windows[0].kind);
});

test('missing crew members are never scheduled; live input waits for a drop', () => {
  const s = crewSchedule(track(), [1, 2, 3, 4, 5, 6], moves);
  assert.equal(s.stints[0].length, 0);
  assert.equal(crewSchedule(track({ cues: [] })).entrance, 420 * .2);
  const live = crewSchedule(track({ live: true, cues: [] }));
  assert.equal(live.entrance, Infinity); assert.equal(onStage(100, live), 0);
});

test('poses are finite and continuous with backups on stage: no teleports, no collisions', () => {
  const s = crewSchedule(track(), all, moves), dt = 1 / 120, obstacles = [lead, ...backups];
  let previous = crewPose(0, s, undefined, obstacles);
  for (let t = dt; t < 420; t += dt) {
    const poses = crewPose(t, s, { beat: 0, beatPosition: t / period }, obstacles);
    poses.forEach((p, i) => {
      for (const key of ['x', 'y', 'z', 'yaw', 'pitch', 'roll', 'sx', 'sy', 'sz']) assert.ok(Number.isFinite(p[key]), `${crew[i].id} ${key} at ${t}`);
      assert.ok(p.sy > .05 && p.sx < 4, `${crew[i].id} squash at ${t}`);
      const q = previous[i];
      // Only entrances and exits fly on and off; nobody may otherwise jump more than a stride per frame.
      if (p.visible && q.visible) assert.ok(Math.hypot(p.x - q.x, p.z - q.z) < .3, `${crew[i].id} jumped at ${t.toFixed(3)}`);
      if (p.visible && !p.stacked && p.y < .02) for (const o of obstacles) assert.ok(Math.hypot(p.x - o.x, p.z - o.z) >= o.r + p.height * .4 - .05, `${crew[i].id} inside a dancer at ${t.toFixed(3)}`);
    });
    previous = poses;
  }
});

test('backups turn free marshmallows into dance-off partners, and push them aside', () => {
  const s = crewSchedule(track(), all, moves);
  const quiet = s.windows[0].start - 3 * period;
  const plain = crewPose(quiet, s, { beat: 0, beatPosition: 2 }), withBackups = crewPose(quiet, s, { beat: 0, beatPosition: 2 }, backups);
  assert.ok(withBackups.some((p, i) => p.visible && (Math.abs(p.yaw - plain[i].yaw) > .05 || Math.hypot(p.x - plain[i].x, p.z - plain[i].z) > .01)));
});

const during = (s, kind, f = .5) => { const w = s.windows.find(w => w.kind === kind); return [w, w.start + (w.end - w.start) * f]; };

test('team routines put the whole crew in a chorus line doing the same dance in unison, and the lead and backups join', () => {
  const s = crewSchedule(track(), all, moves), [w, t] = during(s, 'team');
  assert.ok(['Macarena', 'The twist'].includes(w.label));
  const cast = crewPose(t, s, { beat: 0, beatPosition: t / period }).filter(p => p.routine);
  assert.equal(cast.length, crew.length);
  assert.ok(cast.every(p => p.routine.id === w.move && p.routine.weight > .99 && Math.abs(p.routine.time - cast[0].routine.time) < 1e-9), 'unison');
  assert.ok(cast.every(p => Math.abs(p.yaw) < 1e-6 && (p.z < -2 || p.z > 1)), 'facing the audience in rows');
  assert.deepEqual(ensembleCue(t, s), cast[0].routine);
  assert.equal(crewActivity(t, s).label, w.label);
  assert.equal(ensembleCue(w.start - period, s), undefined);
});

test('group workouts run two sets whose reps land on the beat', () => {
  const s = crewSchedule(track(), all, moves), [w] = during(s, 'workout');
  assert.equal(w.sets.length, 2);
  const cue = b => ensembleCue(w.start + b * period, s), first = w.sets[0], cycle = first.duration - Math.min(.32, first.duration * .12);
  const reps = Math.max(1, Math.round(cycle / period));
  assert.equal(cue(3.5).id, first.id); assert.equal(cue(w.beats - 3).id, w.sets[1].id);
  assert.ok(Math.abs((cue(3.5 + reps).time - cue(3.5).time) - cycle) < 1e-9, 'one rep per beat group');
});

test('partner routines pair up the crew on stage: A and B halves of one capture, a body-width apart', () => {
  const s = crewSchedule(track(), all, moves);
  for (const w of s.windows.filter(w => w.kind === 'partners')) {
    assert.ok(w.cast.length >= 2 && w.cast.length % 2 === 0, 'even cast');
    assert.equal(w.pair.loop, w.move === 'jacks', 'steady-spaced takes loop; breathing ones play once');
    const t = w.start + (w.end - w.start) * .5, poses = crewPose(t, s, { beat: 0, beatPosition: t / period });
    for (let k = 0; k < w.cast.length; k += 2) {
      const a = poses[w.cast[k]], b = poses[w.cast[k + 1]];
      assert.equal(a.routine.id, `${w.move}/a`); assert.equal(b.routine.id, `${w.move}/b`);
      assert.ok(a.routine.weight > .99 && a.routine.time === b.routine.time);
      assert.ok(Math.hypot(a.x - b.x, a.z - b.z) >= (crew[w.cast[k]].height + crew[w.cast[k + 1]].height) / 2 * .8 - 1e-6, 'no overlapping hold');
      assert.ok(Math.abs(a.yaw + w.pair.turn) < 1e-6, 'turned by the capture heading');
    }
  }
});

test('floor-work takes keep their low hips instead of treating the first frame as standing', async () => {
  const THREE = await import('three');
  const { retarget } = await import('../src/retarget.ts');
  const names = ['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head', 'LeftArm', 'LeftForeArm', 'LeftHand', 'RightArm', 'RightForeArm', 'RightHand', 'LeftUpLeg', 'RightUpLeg'];
  const rig = scale => new Map(names.map(name => [name.toLowerCase(), { node: Object.assign(new THREE.Bone(), { name }), world: new THREE.Quaternion(), parent: new THREE.Quaternion(), position: new THREE.Vector3(0, name === 'Hips' ? scale : .1, 0), rotation: new THREE.Quaternion() }]));
  // A push-up: starts prone (hips 0.15), rises to 0.3. The rig stands with hips at 1.
  const clip = new THREE.AnimationClip('push-ups', 1, [new THREE.VectorKeyframeTrack('Hips.position', [0, 1], [0, .15, 0, 0, .3, 0]), ...names.map(n => new THREE.QuaternionKeyframeTrack(`${n}.quaternion`, [0], [0, 0, 0, 1]))]);
  const hips = (fromRest) => [...retarget(clip, rig(1), rig(2), fromRest).tracks.find(t => t.name === 'Hips.position').values].filter((_, i) => i % 3 === 1);
  assert.deepEqual(hips(true).map(v => +v.toFixed(3)), [.3, .6], 'prone stays on the floor, scaled to the target');
  assert.deepEqual(hips(false).map(v => +v.toFixed(3)), [2, 2.3], 'the old first-frame baseline lifts it to standing height');
});
