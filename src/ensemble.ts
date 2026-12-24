import * as THREE from 'three';
import type { RigRest } from './retarget';
import { partnerOffset } from './marshmallow.mjs';

const ease = (n: number) => { const u = THREE.MathUtils.clamp(n, 0, 1); return u * u * (3 - 2 * u); };

/**
 * The backups' 16-count group phrases, in beats after their entrance drop, and the
 * couples dances held in the gaps that follow (not the short 32-count one): `beat`
 * starts a couple and `room` is the longest it may run. `start` opens the finale.
 */
function phrasePlan(duration: number, drop: number, period: number) {
  const start = Math.max(drop + 8 * period, duration - Math.min(6, 12 * period));
  const phrases: number[] = [], couples: { beat: number; room: number }[] = [];
  for (let beat = 8, phrase = 0; drop + (beat + 16) * period < start; beat += [40, 56, 32][phrase++ % 3]) {
    phrases.push(beat);
    // Two counts to breathe either side of the couple.
    const gap = [40, 56, 32][phrase % 3];
    if (gap >= 40) couples.push({ beat: beat + 18, room: Math.min(32, gap - 20) });
  }
  return { start, phrases, couples };
}

/** Musical, seekable ensemble cues. Leave the entrance and ordinary canon intact. */
export function ensembleCue(time: number, duration: number, drop: number, period: number) {
  const { start, phrases } = phrasePlan(duration, drop, period);
  const finale = duration - start >= 2 ? ease((time - start) / ((duration - start) * .38)) : 0;
  const progress = finale ? THREE.MathUtils.clamp((time - start) / (duration - start), 0, 1) : 0;
  let together = 0;
  for (const beat of phrases) {
    const count = (time - drop) / period - beat;
    // The backups close up over ten counts, from the breath before the phrase, so the
    // one four beats behind never dances faster than 1.6 times. Six counts to fall back bounds its
    // slowdown at 100%: its playback clock can pause but can never reverse.
    together = Math.max(together, ease((count + 2) / 10) * ease((16 - count) / 6));
  }
  return { together: together * (1 - finale), finale, progress };
}

/** Two-person captures the lead can dance with a backup, in rotation order (group-move library). */
export const coupleDances = [
  { id: 'salsa-couple-1', label: 'Salsa couple' },
  { id: 'chicken-duet', label: 'Chicken dance duet' },
  { id: 'salsa-couple-2', label: 'Salsa couple II' },
  { id: 'salsa-couple-3', label: 'Salsa couple III' },
  { id: 'chicken-duet-2', label: 'Chicken dance duet II' },
  { id: 'salsa-couple-4', label: 'Salsa couple IV' },
];
/** Both halves of one capture: floor paths in metres (framed so A starts on the left). */
export type CoupleTake = { pair: string; label: string; duration: number; fps: number; turn: number; a: { path: number[] }; b: { path: number[] } };
type Mark = { x: number; z: number; turn: number };
/** Beats to walk into hold (and back to the marks at the end). */
const COUPLE_IN = 3;
/** Stage units per capture metre: the lead stands 2.5 tall, a person about 1.75 m. */
const STAGE_METRE = 2.5 / 1.75;
const turnTowards = (from: number, to: number, u: number) => from + Math.atan2(Math.sin(to - from), Math.cos(to - from)) * u;

/**
 * The couples dance in play, or undefined. The backups take turns partnering the lead:
 * both walk to a spot between the lead's mark and the partner's, dance the two halves
 * of one capture on its own floor paths, then walk back. The other backup steps wide.
 * `blocked(start, end)` skips a window that would clash with another group routine.
 */
export function coupleCue(time: number, duration: number, drop: number, period: number, takes: CoupleTake[], marks: Mark[], blocked?: (start: number, end: number) => boolean) {
  if (!takes.length || marks.length < 2) return undefined;
  const { start, couples } = phrasePlan(duration, drop, period);
  for (let index = 0; index < couples.length; index++) {
    const take = takes[index % takes.length], beats = THREE.MathUtils.clamp(Math.ceil(take.duration / period) + 2 * COUPLE_IN, 16, couples[index].room);
    const from = drop + couples[index].beat * period, to = from + beats * period;
    if (to > start - 2 * period) break;
    if (time < from || time >= to) continue;
    if (blocked?.(from, to)) return undefined;
    const slot = index % 2, mark = marks[slot], b = (time - from) / period, dance = beats - COUPLE_IN;
    // The capture's A partner starts on the left, so whoever is on the left dances A.
    const partnerRole = mark.x < 0 ? 'a' : 'b', leadRole = partnerRole === 'a' ? 'b' : 'a';
    const clip = (beat: number) => THREE.MathUtils.clamp((beat - COUPLE_IN) * period, 0, take.duration);
    const centre = { x: mark.x * .4, z: mark.z * .4 }, at = Math.min(b, dance);
    // In hold: walk in over three counts, out over the last three.
    const hold = ease(b / COUPLE_IN) * (1 - ease((b - dance) / COUPLE_IN));
    const place = (role: 'a' | 'b', home: Mark) => {
      const o = partnerOffset(take, role, clip(at));
      return { x: THREE.MathUtils.lerp(home.x, centre.x + o.x * STAGE_METRE, hold), z: THREE.MathUtils.lerp(home.z, centre.z + o.z * STAGE_METRE, hold), yaw: turnTowards(home.turn, -take.turn, hold) };
    };
    const other = marks[1 - slot];
    return {
      index, slot, label: take.label, time: clip(b), progress: b / beats,
      // The routine owns the body once both are in hold, and hands back before they walk home.
      weight: ease(b - COUPLE_IN) * (1 - ease(b - (dance - 1))),
      lead: { id: `${take.pair}/${leadRole}`, ...place(leadRole, { x: 0, z: 0, turn: 0 }) },
      partner: { id: `${take.pair}/${partnerRole}`, ...place(partnerRole, mark) },
      aside: { x: other.x * (1 + .3 * hold), z: other.z * (1 + .25 * hold), yaw: other.turn },
    };
  }
  return undefined;
}

function rotate(bone: THREE.Object3D, from: THREE.Vector3, to: THREE.Vector3) {
  const world = bone.getWorldQuaternion(new THREE.Quaternion()).premultiply(new THREE.Quaternion().setFromUnitVectors(from.normalize(), to.normalize()));
  bone.quaternion.copy(bone.parent!.getWorldQuaternion(new THREE.Quaternion()).invert().multiply(world));
  bone.updateWorldMatrix(false, true);
}

function reach(rig: RigRest, side: string, goal: THREE.Vector3) {
  const upper = rig.get(`${side}arm`)?.node, lower = rig.get(`${side}forearm`)?.node, hand = rig.get(`${side}hand`)?.node;
  if (!upper || !lower || !hand) return;
  const a = upper.getWorldPosition(new THREE.Vector3()), b = lower.getWorldPosition(new THREE.Vector3()), c = hand.getWorldPosition(new THREE.Vector3());
  const l1 = a.distanceTo(b), l2 = b.distanceTo(c), direction = goal.clone().sub(a);
  if (Math.min(l1, l2) < .001) return;
  const d = THREE.MathUtils.clamp(direction.length(), Math.abs(l1 - l2) + .001, l1 + l2 - .001);
  direction.normalize();
  // Elbows stay below and slightly forward of the palms.
  const pole = new THREE.Vector3(0, -1, .4); pole.addScaledVector(direction, -pole.dot(direction)).normalize();
  const along = (l1 * l1 - l2 * l2 + d * d) / (2 * d);
  const elbow = a.clone().addScaledVector(direction, along).addScaledVector(pole, Math.sqrt(Math.max(0, l1 * l1 - along * along)));
  rotate(upper, b.sub(a), elbow.sub(a));
  const newB = lower.getWorldPosition(new THREE.Vector3()), newC = hand.getWorldPosition(new THREE.Vector3());
  rotate(lower, newC.sub(newB), goal.clone().sub(newB));
}

type Actor = { rig: RigRest; performer: THREE.Object3D };

/** Settle to the authored standing pose before reaching, blended with the dance. */
export function settle(actor: Actor, weight: number) {
  const { rig, performer } = actor;
  for (const b of rig.values()) { b.node.quaternion.slerp(b.rotation, weight); b.node.position.lerp(b.position, weight); }
  performer.quaternion.slerp(new THREE.Quaternion(), weight); performer.position.multiplyScalar(1 - weight);
  performer.updateMatrixWorld(true);
  // Lower both arms from the bind pose; the participating arm is raised below.
  for (const side of ['left', 'right']) {
    const shoulder = rig.get(`${side}arm`)?.node, hand = rig.get(`${side}hand`)?.node;
    if (!shoulder || !hand) continue;
    const target = shoulder.getWorldPosition(new THREE.Vector3());
    target.y -= .55; target.x += side === 'left' ? .16 : -.16; target.z += .06;
    reach(rig, side, hand.getWorldPosition(new THREE.Vector3()).lerp(target, weight));
  }
}

function palmFrame(rig: RigRest, side: string) {
  const hand = rig.get(`${side}hand`)?.node;
  const middle = rig.get(`${side}handmiddle1`)?.node, index = rig.get(`${side}handindex1`)?.node, pinky = rig.get(`${side}handpinky1`)?.node;
  if (!hand || !middle || !index || !pinky) return;
  const up = hand.worldToLocal(middle.getWorldPosition(new THREE.Vector3()));
  const span = hand.worldToLocal(pinky.getWorldPosition(new THREE.Vector3())).sub(hand.worldToLocal(index.getWorldPosition(new THREE.Vector3())));
  const depth = new THREE.Vector3().crossVectors(span, up).normalize();
  const across = new THREE.Vector3().crossVectors(up, depth).normalize();
  return { hand, offset: up.clone().multiplyScalar(.55), basis: new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(across, up.clone().normalize(), depth)) };
}

/** Open palms face each other, fingers up. Each wrist compensates for hand size. */
function highFive(actor: Actor, side: string, contact: THREE.Vector3, normal: number, weight: number) {
  const frame = palmFrame(actor.rig, side);
  if (!frame) return;
  const targetRotation = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(new THREE.Vector3(0, 0, -normal), new THREE.Vector3(0, 1, 0), new THREE.Vector3(normal, 0, 0))).multiply(frame.basis.invert());
  const scale = frame.hand.getWorldScale(new THREE.Vector3());
  const target = contact.clone().add(new THREE.Vector3(-normal * .012, 0, 0)).sub(frame.offset.clone().multiply(scale).applyQuaternion(targetRotation));
  reach(actor.rig, side, frame.hand.getWorldPosition(new THREE.Vector3()).lerp(target, weight));
  const local = frame.hand.parent!.getWorldQuaternion(new THREE.Quaternion()).invert().multiply(targetRotation);
  frame.hand.quaternion.slerp(local, weight); frame.hand.updateWorldMatrix(false, true);
}

export function finalePair(lead: Actor, backup: Actor, sign: number, progress: number) {
  const leadSide = sign < 0 ? 'right' : 'left';
  let backupSide = sign < 0 ? 'left' : 'right';
  // Samus has one real hand and an arm cannon. Use her available palm.
  if (!backup.rig.has(`${backupSide}handmiddle1`)) backupSide = backupSide === 'left' ? 'right' : 'left';
  const a = lead.rig.get(`${leadSide}arm`)?.node, b = backup.rig.get(`${backupSide}arm`)?.node;
  if (!a || !b) return;
  const shoulderA = a.getWorldPosition(new THREE.Vector3()), shoulderB = b.getWorldPosition(new THREE.Vector3());
  const contact = shoulderA.clone().lerp(shoulderB, .5);
  contact.y += .27; contact.z += .12;
  const reachLength = (actor: Actor, side: string) => {
    const nodes = ['arm', 'forearm', 'hand'].map(name => actor.rig.get(`${side}${name}`)?.node.getWorldPosition(new THREE.Vector3()));
    return nodes.every(Boolean) ? nodes[0]!.distanceTo(nodes[1]!) + nodes[1]!.distanceTo(nodes[2]!) : 0;
  };
  // Short arms and large heads need a lower, asymmetric meeting point. Fit the
  // shared target into both reach spheres rather than stretching either rig.
  const reaches = [[shoulderA, reachLength(lead, leadSide) * .93], [shoulderB, reachLength(backup, backupSide) * .93]] as const;
  for (let i = 0; i < 12; i++) {
    for (const [shoulder, radius] of reaches) {
      contact.copy(contact.clone().sub(shoulder).clampLength(0, radius).add(shoulder));
    }
  }
  // Lift, draw back, then clap together just before the final frame and hold.
  const lift = ease((progress - .3) / .32), clap = ease((progress - .76) / .20);
  highFive(lead, leadSide, contact.clone().add(new THREE.Vector3(-sign * .18 * (1 - clap), 0, 0)), sign, lift);
  highFive(backup, backupSide, contact.clone().add(new THREE.Vector3(sign * .18 * (1 - clap), 0, 0)), -sign, lift);
}
