// Exercise playback on a studio character: feet that stay planted with toes that bend at the ball,
// fingers that bend at their creases, hands that close round a handle, and empty hands that rest on
// the body where the clip would put them inside it. All of it is solved on the
// character's own skeleton and skin, because leg lengths, foot sizes and hands differ from the rig
// the motion was captured on. Nothing here changes a model file: repairs are made to the loaded copy.
import * as THREE from 'three';
import type { RigRest } from '../../src/retarget.ts';

const UP = new THREE.Vector3(0, 1, 0);
const clamp = THREE.MathUtils.clamp, radians = THREE.MathUtils.degToRad;
const smooth = (x: number) => { x = clamp(x, 0, 1); return x * x * (3 - 2 * x); };
const worldQ = (node: THREE.Object3D) => node.getWorldQuaternion(new THREE.Quaternion());
const worldP = (node: THREE.Object3D) => node.getWorldPosition(new THREE.Vector3());
const turnQ = (axis: THREE.Vector3, angle: number) => new THREE.Quaternion().setFromAxisAngle(axis, angle);
const setWorldQ = (node: THREE.Object3D, world: THREE.Quaternion) => { node.quaternion.copy(worldQ(node.parent!).invert().multiply(world)).normalize(); node.updateWorldMatrix(false, true); };
const toRest = (rig: RigRest, performer: THREE.Object3D) => {
  for (const bone of rig.values()) { bone.node.quaternion.copy(bone.rotation); bone.node.position.copy(bone.position); }
  performer.position.set(0, 0, 0); performer.rotation.set(0, 0, 0); performer.updateMatrixWorld(true);
};

/** Where a limb's middle joint hinges, in the world, as the limb is posed now. The rig rests in a T pose facing +z
 *  with y up, where an elbow folds the forearm forward and a knee the shin back: upper bone x lower bone of a bent
 *  limb then points down for the left arm, up for the right and to the character's left for both legs. */
function hingeOf(rig: RigRest, upperKey: string) {
  const bone = rig.get(upperKey); if (!bone) return undefined;
  const rest = /arm$/.test(upperKey) ? new THREE.Vector3(0, upperKey.startsWith('left') ? -1 : 1, 0) : new THREE.Vector3(1, 0, 0);
  return () => rest.clone().applyQuaternion(worldQ(bone.node).multiply(bone.world.clone().invert())).normalize();
}

/** The hinge axis an upper arm has, in the world, when it points along a direction without having turned about its
 *  own length against its collar: the rest pose's hinge carried there by the shortest swing. */
function unrolledArm(rig: RigRest, side: string) {
  const arm = rig.get(`${side}arm`), collar = rig.get(`${side}shoulder`), fore = rig.get(`${side}forearm`); if (!arm || !collar || !fore) return undefined;
  const hinge = new THREE.Vector3(0, side === 'left' ? -1 : 1, 0), rest = fore.position.clone().normalize().applyQuaternion(arm.world);
  return (direction: THREE.Vector3) => {
    const carry = worldQ(collar.node).multiply(collar.world.clone().invert());
    const swing = new THREE.Quaternion().setFromUnitVectors(rest, direction.clone().normalize().applyQuaternion(carry.clone().invert()));
    return hinge.clone().applyQuaternion(swing).applyQuaternion(carry).normalize();
  };
}

/** Two-bone reach: bend `upper` and `lower` so that `end` arrives at `goal`.
 *  An elbow or a knee is a hinge. The clips arrive with their limbs hinged (exercise_clip.py), and a reach must leave
 *  them so. Turning each bone by its own shortest arc points both of them right but lets the lower bone turn about its
 *  own length against the upper one (up to 17 degrees at an elbow, which wrings the skin across it), and on a limb
 *  that is nearly straight it takes the side the joint bends to from wherever the joint happens to lie off the new
 *  line, which can be the side an elbow cannot bend to. So the upper bone is carried by the turn of the whole plane the
 *  limb bends in (its own roll goes with the bend, as a humerus does), and the lower bone follows it and then turns
 *  only as far as it must to point at the goal: about the hinge. `hinge` gives the joint's own axis for a limb too
 *  straight to show its plane; without it such a limb is turned by shortest arcs, as before. */
function reach(upper: THREE.Object3D, lower: THREE.Object3D, end: THREE.Object3D, goal: THREE.Vector3, hinge?: () => THREE.Vector3, neutral?: (direction: THREE.Vector3) => THREE.Vector3) {
  const a = worldP(upper), b = worldP(lower), c = worldP(end);
  const l1 = a.distanceTo(b), l2 = b.distanceTo(c), direction = goal.clone().sub(a);
  const distance = clamp(direction.length(), Math.abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4);
  direction.normalize();
  // the limb as it is: where each bone points, how far the joint is bent, and the normal of the plane it bends in
  // (from the bones where the bend is definite, from the joint's own axis where it is not)
  const u0 = b.clone().sub(a).normalize(), f0 = c.clone().sub(b).normalize(), cross0 = u0.clone().cross(f0), bend0 = Math.atan2(cross0.length(), u0.dot(f0));
  const definite = THREE.MathUtils.smoothstep(bend0, radians(neutral ? 20 : 10), radians(neutral ? 45 : 30)), own = hinge?.();
  const n0 = cross0.lengthSq() > 1e-12 ? cross0.clone().normalize().multiplyScalar(definite) : new THREE.Vector3();
  if (own) n0.addScaledVector(own.addScaledVector(u0, -own.dot(u0)).normalize(), 1 - definite);
  const known = n0.lengthSq() > 1e-6; if (known) n0.addScaledVector(u0, -n0.dot(u0)).normalize();
  // the side the joint goes to: where it lies off the new line, or for a limb with a known hinge the side it can bend to
  const pole = b.clone().sub(a); pole.addScaledVector(direction, -pole.dot(direction));
  if (pole.lengthSq() < 1e-8) pole.set(0, 0, 1).addScaledVector(direction, -direction.z);
  pole.normalize();
  if (known) { const able = direction.clone().cross(n0); if (able.lengthSq() > 1e-8) pole.multiplyScalar(definite).addScaledVector(able.normalize(), 1 - definite).normalize(); }
  // `neutral`: for an arm too straight to show which way it bends (and a capture cannot see a straight arm's roll at
  // all), the roll that leaves the upper arm unturned against its collar. That is where a straight arm on a bar sits:
  // elbow pointing out, the forearm taking the turn of the grip, which a forearm is built to do. Pointing the elbow
  // back instead (hinging about the bar) turned the upper arm 100 degrees in a hip hinge, all of it through the skin
  // of the upper arm. An arm that is clearly bent keeps its own plane: a row's elbows go where they were filmed.
  const unturned = neutral?.(direction);
  if (unturned) { const held = direction.clone().cross(unturned); if (held.lengthSq() > 1e-8) pole.multiplyScalar(definite).addScaledVector(held.normalize(), 1 - definite).normalize(); }
  const along = (l1 * l1 - l2 * l2 + distance * distance) / (2 * distance);
  const joint = a.clone().addScaledVector(direction, along).addScaledVector(pole, Math.sqrt(Math.max(0, l1 * l1 - along * along)));
  const wrist = a.clone().addScaledVector(direction, distance), u1 = joint.clone().sub(a).normalize(), f1 = wrist.clone().sub(joint).normalize();
  const shortest = (from: THREE.Vector3, to: THREE.Vector3) => new THREE.Quaternion().setFromUnitVectors(from, to);
  let carried = shortest(u0, u1);
  if (known) {
    const cross1 = u1.clone().cross(f1), n1 = cross1.length() > Math.sin(radians(2)) ? cross1.normalize() : neutral && definite < .5 ? neutral(u1) : n0.clone().applyQuaternion(carried);
    n1.addScaledVector(u1, -n1.dot(u1)).normalize();
    carried = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(u1, n1, u1.clone().cross(n1)).multiply(new THREE.Matrix4().makeBasis(u0, n0, u0.clone().cross(n0)).transpose()));
  }
  const lowerWas = worldQ(lower);
  setWorldQ(upper, carried.clone().multiply(worldQ(upper)));
  setWorldQ(lower, shortest(f0.clone().applyQuaternion(carried), f1).multiply(carried).multiply(lowerWas));
}

// ---------------------------------------------------------------------------------------------
// Planted feet
// ---------------------------------------------------------------------------------------------
// The studio keeps every dancer on the spot. A squat needs the opposite: the feet stay where they
// are and the hips travel. For every planted foot the ball of the foot is pinned to one place on
// the floor for as long as it stays down, the sole is laid flat (its turn-out held steady), and
// the knee is re-bent to reach it. When the heel lifts, the foot turns about the ball and the toes
// stay flat on the floor, which bends the toe joint by the same angle.
const HEEL_DOWN = radians(6), HEEL_UP = radians(16);  // captured heel lift below 6 degrees is noise; above 16 it is real
const TOE_LIMIT = radians(68);                        // how far the toes bend back before they leave the floor too

export function plantFeet(performer: THREE.Object3D, rig: RigRest, pose: (time: number) => void, contacts: number[][], loop: boolean, fps = 30) {
  const legs = ['left', 'right'].map(side => ({ upper: rig.get(`${side}upleg`)?.node, lower: rig.get(`${side}leg`)?.node, foot: rig.get(`${side}foot`)?.node, toe: rig.get(`${side}toebase`)?.node, hinge: hingeOf(rig, `${side}upleg`) }));
  if (legs.some(leg => !leg.upper || !leg.lower || !leg.foot || !leg.toe)) return null;
  toRest(rig, performer);
  const rest = legs.map(leg => {
    const ankle = worldP(leg.foot!), ball = worldP(leg.toe!), span = ball.clone().sub(ankle), forward = new THREE.Vector3(span.x, 0, span.z).normalize();
    return { footQ: worldQ(leg.foot!), toeQ: worldQ(leg.toe!), span, forward, lateral: UP.clone().cross(forward).normalize(), ballHeight: ball.y, yaw: Math.atan2(forward.x, forward.z),
      length: worldP(leg.upper!).distanceTo(worldP(leg.lower!)) + worldP(leg.lower!).distanceTo(ankle) };
  });
  /** Turn-out and heel lift of a foot from its world rotation. */
  const read = (leg: number, footQ: THREE.Quaternion) => {
    const axis = rest[leg].forward.clone().applyQuaternion(footQ.clone().multiply(rest[leg].footQ.clone().invert()));
    let yaw = Math.atan2(axis.x, axis.z) - rest[leg].yaw; yaw = Math.atan2(Math.sin(yaw), Math.cos(yaw));
    return { yaw, pitch: Math.asin(clamp(-axis.y, -1, 1)) };
  };
  const lift = (pitch: number) => pitch <= 0 ? 0 : pitch * smooth((pitch - HEEL_DOWN) / (HEEL_UP - HEEL_DOWN));
  /** World rotation that turns a rest foot out by `yaw` and lifts its heel by `pitch` about the ball. */
  const placed = (leg: number, yaw: number, pitch: number) => turnQ(UP, yaw).multiply(turnQ(rest[leg].lateral, pitch));

  // Walk one period on this skeleton with the hips at the origin.
  const count = loop ? contacts.length - 1 : contacts.length;
  const frames = Array.from({ length: count }, (_, index) => {
    pose(index / fps); performer.position.set(0, 0, 0); performer.updateMatrixWorld(true);
    return legs.map((leg, side) => ({ ankle: worldP(leg.foot!), ball: worldP(leg.toe!), hip: worldP(leg.upper!), ...read(side, worldQ(leg.foot!)) }));
  });
  const weight = (index: number, leg: number) => contacts[index][leg];
  // Where the hips would be if the planted balls of the feet never moved: undo each frame's shift of them.
  const path = frames.map(() => new THREE.Vector3());
  for (let i = 1; i < count; i++) {
    let x = 0, z = 0, total = 0;
    for (let leg = 0; leg < 2; leg++) {
      const w = (weight(i - 1, leg) + weight(i, leg)) / 2;
      x += w * (frames[i][leg].ball.x - frames[i - 1][leg].ball.x); z += w * (frames[i][leg].ball.z - frames[i - 1][leg].ball.z); total += w;
    }
    path[i].copy(path[i - 1]); if (total > .05) { path[i].x -= x / total; path[i].z -= z / total; }
  }
  if (loop && count > 1) {
    // The loop must close: spread what is left between the last frame and the first evenly.
    let x = 0, z = 0, total = 0;
    for (let leg = 0; leg < 2; leg++) { const w = (weight(count - 1, leg) + weight(0, leg)) / 2; x += w * (frames[0][leg].ball.x - frames[count - 1][leg].ball.x); z += w * (frames[0][leg].ball.z - frames[count - 1][leg].ball.z); total += w; }
    const end = path[count - 1].clone(); if (total > .05) { end.x -= x / total; end.z -= z / total; }
    for (let i = 0; i < count; i++) path[i].addScaledVector(end, -i / count);
  }
  // Each stretch of contact gets one place on the floor and one turn-out.
  type Stand = { anchor: THREE.Vector3; yaw: number };
  const stands: (Stand | null)[][] = frames.map(() => [null, null]);
  for (let leg = 0; leg < 2; leg++) {
    const down = frames.map((_, i) => weight(i, leg) >= .5);
    const starts = down.map((value, i) => value && !(i > 0 ? down[i - 1] : loop && down[count - 1])).flatMap((value, i) => value ? [i] : []);
    if (!starts.length && down[0]) starts.push(0);
    for (const start of starts) {
      const members: number[] = [];
      for (let step = 0; step < count; step++) { const i = loop ? (start + step) % count : start + step; if (i >= count || !down[i]) break; members.push(i); }
      const anchor = new THREE.Vector3(); let sine = 0, cosine = 0, total = 0;
      for (const i of members) { const w = weight(i, leg); anchor.x += w * (path[i].x + frames[i][leg].ball.x); anchor.z += w * (path[i].z + frames[i][leg].ball.z); sine += w * Math.sin(frames[i][leg].yaw); cosine += w * Math.cos(frames[i][leg].yaw); total += w; }
      anchor.divideScalar(total); anchor.y = rest[leg].ballHeight;
      const stand = { anchor, yaw: Math.atan2(sine, cosine) };
      for (const i of members) stands[i][leg] = stand;
    }
  }
  // Stand the feet, not the hips, on the centre of the stage.
  const unique = [...new Set(stands.flat().filter(Boolean) as Stand[])];
  if (unique.length) {
    const centre = unique.reduce((sum, stand) => sum.add(stand.anchor), new THREE.Vector3()).divideScalar(unique.length); centre.y = 0;
    for (const stand of unique) stand.anchor.sub(centre);
    for (const point of path) point.sub(centre);
  }
  const pin = (index: number, leg: number) => stands[index][leg] ? smooth((weight(index, leg) - .2) / .6) : 0;
  const ankleGoal = (leg: number, stand: Stand, pitch: number) => stand.anchor.clone().sub(rest[leg].span.clone().applyQuaternion(placed(leg, stand.yaw, lift(pitch))));
  // The hips sit where the pinned ankles need them, and no lower than a straight leg allows.
  const root = frames.map((frame, i) => {
    const offset = new THREE.Vector3(); let total = 0;
    for (let leg = 0; leg < 2; leg++) { const w = pin(i, leg); if (w > 0) { offset.addScaledVector(ankleGoal(leg, stands[i][leg]!, frame[leg].pitch).sub(frame[leg].ankle), w); total += w; } }
    if (total < .05) return new THREE.Vector3(path[i].x, 0, path[i].z);
    offset.divideScalar(total);
    for (let leg = 0; leg < 2; leg++) {
      if (pin(i, leg) < .5) continue;
      const goal = ankleGoal(leg, stands[i][leg]!, frame[leg].pitch), hip = frame[leg].hip.clone().add(offset), longest = rest[leg].length * .9985;
      const flat = Math.hypot(goal.x - hip.x, goal.z - hip.z), drop = hip.y - goal.y;
      if (flat < longest && Math.hypot(flat, drop) > longest) offset.y -= drop - Math.sqrt(longest * longest - flat * flat);
    }
    return offset;
  });
  for (let pass = 0; pass < 2; pass++) {
    const before = root.map(point => point.clone());
    for (let i = 0; i < count; i++) { const a = before[loop ? (i + count - 1) % count : Math.max(0, i - 1)], b = before[loop ? (i + 1) % count : Math.min(count - 1, i + 1)]; root[i].multiplyScalar(.5).addScaledVector(a, .25).addScaledVector(b, .25); }
  }
  const at = (time: number) => { const frame = time * fps, low = Math.floor(frame), mix = frame - low; const wrap = (i: number) => loop ? ((i % count) + count) % count : clamp(i, 0, count - 1); return { a: wrap(low), b: wrap(low + 1), mix, near: wrap(Math.round(frame)) }; };

  return {
    period: count / fps,
    stands: unique.map(stand => ({ anchor: stand.anchor.toArray(), turnOut: THREE.MathUtils.radToDeg(stand.yaw) })),
    /** Pose the character at `time` with its planted feet pinned. */
    apply(time: number) {
      pose(time);
      const { a, b, mix, near } = at(time);
      performer.position.copy(root[a]).lerp(root[b], mix); performer.rotation.set(0, 0, 0); performer.updateMatrixWorld(true);
      legs.forEach((leg, side) => {
        const stand = stands[near][side], w = stand ? smooth((THREE.MathUtils.lerp(weight(a, side), weight(b, side), mix) - .2) / .6) : 0;
        if (!stand || w < 1e-3) return;
        const footQ = worldQ(leg.foot!), toeQ = worldQ(leg.toe!), { pitch } = read(side, footQ), heel = lift(pitch);
        const goal = worldP(leg.foot!).lerp(ankleGoal(side, stand, pitch), w);
        reach(leg.upper!, leg.lower!, leg.foot!, goal, leg.hinge);
        setWorldQ(leg.foot!, footQ.slerp(placed(side, stand.yaw, heel).multiply(rest[side].footQ), w));
        // Toes flat on the floor; past their limit they follow the foot.
        setWorldQ(leg.toe!, toeQ.slerp(placed(side, stand.yaw, Math.max(0, heel - TOE_LIMIT)).multiply(rest[side].toeQ), w));
      });
    },
  };
}

// ---------------------------------------------------------------------------------------------
// Fingers that bend at the last crease
// ---------------------------------------------------------------------------------------------
// A rig can come with the skin of its last finger bone lying behind that bone's joint instead of ahead of it, so that
// any turn of the bone swings the nail and the back of the finger up and backwards: fingertips that bend the wrong
// way. Both Color dancers did, until 2026-11-10, because their export aimed that bone wrongly and folded each
// fingertip back over its finger (scripts/prepare-color-dancers.py, `fingertip_directions`); their current builds are
// sound and nothing here touches them. `repairFingers` stays for any rig that has the fault: it finds such fingers,
// turns the tip back in line with the finger, moves the joint to where the last crease belongs (26% of the finger
// from the tip) and gives each side of that crease to one bone. Fingers that are rigged normally are left alone.
const FINGERS = ['index', 'middle', 'ring', 'pinky'] as const;
const percentile = (values: number[], share: number) => values.length ? [...values].sort((a, b) => a - b)[Math.min(values.length - 1, Math.floor(values.length * share))] : NaN;

/** Directions of a hand in its rest pose: across the knuckles toward the index finger, toward the fingertips, out of the palm. */
function handFrame(rig: RigRest, side: string) {
  const node = (key: string) => rig.get(side + key)?.node;
  const hand = node('hand'), fingers = FINGERS.map(name => [1, 2, 3].map(i => node(`hand${name}${i}`))), thumb = [1, 2, 3].map(i => node(`handthumb${i}`));
  if (!hand || thumb.some(n => !n) || fingers.flat().some(n => !n)) return null;
  const wrist = worldP(hand), knuckle = fingers.map(nodes => worldP(nodes[0]!));
  const across = knuckle[0].clone().sub(knuckle[3]).normalize();
  const distal = knuckle.reduce((sum, k) => sum.add(k), new THREE.Vector3()).divideScalar(4).sub(wrist); distal.addScaledVector(across, -distal.dot(across)).normalize();
  const palmar = side === 'right' ? across.clone().cross(distal) : distal.clone().cross(across);
  return { hand, fingers: fingers as THREE.Object3D[][], thumb: thumb as THREE.Object3D[], wrist, knuckle, across, distal, palmar };
}

/** The skin of a hand, where it is drawn now: every vertex with the bone that moves it most (0 the hand, 1-12 the finger bones from the index knuckle, 13-15 the thumb). */
function handSkin(performer: THREE.Object3D, frame: NonNullable<ReturnType<typeof handFrame>>) {
  const wanted = new Map<THREE.Object3D, number>([[frame.hand, 0], ...frame.fingers.flat().map((n, i) => [n, i + 1] as [THREE.Object3D, number]), ...frame.thumb.map((n, i) => [n, i + 13] as [THREE.Object3D, number])]);
  const skin: THREE.Vector3[][] = Array.from({ length: 16 }, () => []);
  performer.traverse(object => {
    if (!(object instanceof THREE.SkinnedMesh)) return;
    const position = object.geometry.attributes.position, index = object.geometry.attributes.skinIndex, weights = object.geometry.attributes.skinWeight;
    const slots = object.skeleton.bones.map(bone => wanted.get(bone) ?? -1);
    if (!index || !weights || slots.every(slot => slot < 0)) return;
    for (let v = 0; v < position.count; v++) {
      let best = 0; for (let k = 1; k < 4; k++) if (weights.getComponent(v, k) > weights.getComponent(v, best)) best = k;
      const slot = slots[index.getComponent(v, best)];
      // The skinned position, not the stored one: a mesh may be bound in another space than it is drawn in.
      if (slot >= 0) skin[slot].push(object.getVertexPosition(v, new THREE.Vector3()).applyMatrix4(object.matrixWorld));
    }
  });
  return skin;
}

export function repairFingers(model: THREE.Object3D, rig: RigRest) {
  const report: Record<string, { straightened_deg: number; jointMoved_mm: number }> = {};
  model.updateMatrixWorld(true);
  const meshes: THREE.SkinnedMesh[] = [];
  model.traverse(object => { if (object instanceof THREE.SkinnedMesh && object.geometry.attributes.skinIndex) meshes.push(object); });
  for (const side of ['left', 'right']) {
    const frame = handFrame(rig, side); if (!frame) continue;
    const unit = (frame.knuckle[0].distanceTo(frame.knuckle[3]) * 1.3) / .084;  // stage units per metre, from the breadth of the hand
    frame.fingers.forEach((nodes, f) => {
      const [first, middle, last] = nodes, J1 = worldP(first), J2 = worldP(middle), J3 = worldP(last);
      const along = J3.clone().sub(J2).normalize(), hinge = along.clone().cross(frame.palmar).normalize(), back = hinge.clone().cross(along).normalize();
      // Every vertex the last two bones move, with where it rests.
      type Vertex = { mesh: THREE.SkinnedMesh; v: number; w2: number; w3: number; at: THREE.Vector3 };
      const skin: Vertex[] = [];
      for (const mesh of meshes) {
        const id2 = mesh.skeleton.bones.indexOf(middle as THREE.Bone), id3 = mesh.skeleton.bones.indexOf(last as THREE.Bone);
        if (id2 < 0 || id3 < 0) continue;
        const index = mesh.geometry.attributes.skinIndex, weights = mesh.geometry.attributes.skinWeight;
        for (let v = 0; v < index.count; v++) {
          let w2 = 0, w3 = 0;
          for (let k = 0; k < 4; k++) { const id = index.getComponent(v, k); if (id === id2) w2 += weights.getComponent(v, k); else if (id === id3) w3 += weights.getComponent(v, k); }
          if (w2 + w3 > 1e-4) skin.push({ mesh, v, w2, w3, at: mesh.getVertexPosition(v, new THREE.Vector3()).applyMatrix4(mesh.matrixWorld) });
        }
      }
      const tip = skin.filter(vertex => vertex.w3 > .8);
      if (tip.length < 20 || percentile(tip.map(vertex => vertex.at.clone().sub(J3).dot(along)), .5) >= 0) return;  // rigged normally
      // The turn of the last bone that lays its skin thinnest across the finger: in line with it.
      const spread = (angle: number) => { const heights = tip.map(vertex => vertex.at.clone().sub(J3).applyAxisAngle(hinge, angle).dot(back)); return percentile(heights, .95) - percentile(heights, .05); };
      let straight = 0, least = Infinity;
      for (let degrees = -100; degrees <= 40; degrees += 2) { const value = spread(radians(degrees)); if (value < least) { least = value; straight = radians(degrees); } }
      for (let step = radians(1); step > radians(.05); step /= 2) for (const sign of [-1, 1]) { const value = spread(straight + sign * step); if (value < least) { least = value; straight += sign * step; } }
      const turn = turnQ(hinge, straight);
      for (const vertex of skin) if (vertex.w3 > 0) vertex.at.lerp(vertex.at.clone().sub(J3).applyQuaternion(turn).add(J3), vertex.w3);
      // The last crease: 26% of the finger's length back from its tip.
      const reachOut = Math.max(...skin.filter(vertex => vertex.w2 + vertex.w3 > .5).map(vertex => vertex.at.clone().sub(J2).dot(along)));
      const crease = clamp(reachOut - .26 * (J1.distanceTo(J2) + reachOut), reachOut * .35, reachOut * .75), blend = Math.max(.0025 * unit, crease * .15);
      // Skin: one bone each side of the crease. The mesh keeps its straightened shape as its new rest shape.
      const touched = new Set<THREE.SkinnedMesh>();
      for (const mesh of new Set(skin.map(vertex => vertex.mesh))) {
        const bones = mesh.skeleton.bones, id2 = bones.indexOf(middle as THREE.Bone), id3 = bones.indexOf(last as THREE.Bone), geometry = mesh.geometry;
        const position = geometry.attributes.position, normal = geometry.attributes.normal, index = geometry.attributes.skinIndex, weights = geometry.attributes.skinWeight;
        // World rest position = drawn * bindInverse * (bone * boneInverse) * bind * stored position.
        const held = new THREE.Matrix4().multiplyMatrices(last.matrixWorld, mesh.skeleton.boneInverses[id3]);
        const drawn = new THREE.Matrix4().copy(mesh.matrixWorld).multiply(mesh.bindMatrixInverse).multiply(held).multiply(mesh.bindMatrix), stored = drawn.clone().invert();
        const frameQ = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().extractRotation(drawn)), turnStored = frameQ.clone().invert().multiply(turn).multiply(frameQ);
        for (const vertex of skin) {
          if (vertex.mesh !== mesh) continue;
          if (vertex.w3 > 0) {
            const local = vertex.at.clone().applyMatrix4(stored); position.setXYZ(vertex.v, local.x, local.y, local.z);
            if (normal) { const n = new THREE.Vector3().fromBufferAttribute(normal, vertex.v); n.lerp(n.clone().applyQuaternion(turnStored), vertex.w3).normalize(); normal.setXYZ(vertex.v, n.x, n.y, n.z); }
          }
          const share = smooth((vertex.at.clone().sub(J2).dot(along) - (crease - blend)) / (2 * blend)), total = vertex.w2 + vertex.w3;
          const entries: [number, number][] = [];
          for (let k = 0; k < 4; k++) { const id = index.getComponent(vertex.v, k), weight = weights.getComponent(vertex.v, k); if (id !== id2 && id !== id3 && weight > 0) entries.push([id, weight]); }
          if (total * (1 - share) > 1e-4) entries.push([id2, total * (1 - share)]);
          if (total * share > 1e-4) entries.push([id3, total * share]);
          entries.sort((p, q) => q[1] - p[1]); entries.length = Math.min(entries.length, 4);
          const sum = entries.reduce((value, entry) => value + entry[1], 0);
          for (let k = 0; k < 4; k++) { index.setComponent(vertex.v, k, entries[k]?.[0] ?? 0); weights.setComponent(vertex.v, k, entries[k] ? entries[k][1] / sum : 0); }
        }
        position.needsUpdate = true; index.needsUpdate = true; weights.needsUpdate = true; if (normal) normal.needsUpdate = true;
        touched.add(mesh);
      }
      // The joint: move the last bone back to the crease, keeping the skin where it is.
      const skeletons = new Set([...touched].map(mesh => mesh.skeleton));
      const holds = [...skeletons].map(skeleton => { const id = skeleton.bones.indexOf(last as THREE.Bone); return { skeleton, id, held: new THREE.Matrix4().multiplyMatrices(last.matrixWorld, skeleton.boneInverses[id]) }; });
      const moved = J3.distanceTo(J2) - crease;
      last.position.multiplyScalar(crease / J3.distanceTo(J2)); last.updateWorldMatrix(false, true);
      for (const hold of holds) hold.skeleton.boneInverses[hold.id].copy(last.matrixWorld).invert().multiply(hold.held);
      const entry = [...rig.values()].find(bone => bone.node === last); if (entry) entry.position.copy(last.position);
      report[`${side} ${FINGERS[f]}`] = { straightened_deg: Math.round(THREE.MathUtils.radToDeg(straight)), jointMoved_mm: Math.round(moved / unit * 1000) };
    });
  }
  return report;
}

// ---------------------------------------------------------------------------------------------
// Hands that hold a handle
// ---------------------------------------------------------------------------------------------
// A grip is solved once per hand, on the character's own hand: the bones give the joints, the
// skin gives how thick each finger and the palm are. The handle is laid across the palm under
// the knuckles, each finger joint closes until its segment touches the handle, and the thumb
// closes the other way round until its pad rests on the index finger, clear of the handle and
// of the fingers. The handle keeps that place in the hand for the whole exercise.
const FLEX_LIMIT = [radians(92), radians(112), radians(78)];
const CURL = .6;  // a finger's last joint bends this share of its middle joint when the finger curls freely
// Flesh gives where it presses on a handle: a finger touches at this share of its measured half-thickness.
const PRESS = .7;
type Digit = { nodes: THREE.Object3D[]; joints: THREE.Vector3[]; radius: number[] };
export type Grip = { hand: THREE.Object3D; pose: { node: THREE.Object3D; quaternion: THREE.Quaternion }[]; centre: THREE.Vector3; axis: THREE.Vector3; half: number; unit: number; report: Record<string, number> };

/** Shortest distance between segment pq and the infinite line through c along unit u. */
function toLine(p: THREE.Vector3, q: THREE.Vector3, c: THREE.Vector3, u: THREE.Vector3) {
  const a = p.clone().sub(c), b = q.clone().sub(c);
  a.addScaledVector(u, -a.dot(u)); b.addScaledVector(u, -b.dot(u));
  const d = b.sub(a), length = d.lengthSq();
  return a.addScaledVector(d, length < 1e-12 ? 0 : clamp(-a.dot(d) / length, 0, 1)).length();
}
/** Shortest distance between segments p1q1 and p2q2. */
function toSegment(p1: THREE.Vector3, q1: THREE.Vector3, p2: THREE.Vector3, q2: THREE.Vector3) {
  const d1 = q1.clone().sub(p1), d2 = q2.clone().sub(p2), r = p1.clone().sub(p2);
  const a = d1.lengthSq(), e = d2.lengthSq(), f = d2.dot(r);
  let s = 0, t = 0;
  if (a > 1e-12 && e > 1e-12) {
    const b = d1.dot(d2), c = d1.dot(r), denominator = a * e - b * b;
    s = denominator > 1e-12 ? clamp((b * f - c * e) / denominator, 0, 1) : 0;
    t = (b * s + f) / e;
    if (t < 0) { t = 0; s = clamp(-c / a, 0, 1); } else if (t > 1) { t = 1; s = clamp((b - c) / a, 0, 1); }
  } else if (a > 1e-12) s = clamp(-d1.dot(r) / a, 0, 1); else if (e > 1e-12) t = clamp(f / e, 0, 1);
  return p1.clone().addScaledVector(d1, s).distanceTo(p2.clone().addScaledVector(d2, t));
}

function solveGrip(performer: THREE.Object3D, rig: RigRest, side: 'left' | 'right', handle: (unit: number) => number): Grip | null {
  const frame = handFrame(rig, side); if (!frame) return null;
  const { hand, wrist: W, knuckle, across, distal, palmar, fingers: fingerNodes, thumb: thumbNodes } = frame;
  const handLength = knuckle.reduce((sum, k) => sum.add(k), new THREE.Vector3()).divideScalar(4).distanceTo(W);

  // Skin: every vertex belongs to the bone that moves it most.
  const skin = handSkin(performer, frame);
  const digit = (nodes: THREE.Object3D[], slot: number): Digit => {
    const joints = nodes.map(n => worldP(n)), fallback = handLength * .085;
    const radius = [0, 1, 2].map(j => {
      const from = joints[j], to = j < 2 ? joints[j + 1] : null, points = skin[slot + j];
      if (!to) return NaN;
      const r = percentile(points.map(p => { const d = to.clone().sub(from), t = clamp(p.clone().sub(from).dot(d) / d.lengthSq(), .15, .85); return p.distanceTo(from.clone().addScaledVector(d, t)); }), .5);
      return (Number.isFinite(r) ? r : fallback) * PRESS;
    });
    // The last bone has no child: its tip is as far as its skin reaches along the finger, less the rounding of the
    // fingertip. (Some rigs put that bone a centimetre from the tip, so the skin it moves lies mostly behind it.)
    const direction = joints[2].clone().sub(joints[1]).normalize();
    const ahead = skin[slot + 2].map(p => p.clone().sub(joints[2])).filter(r => r.dot(direction) > 0);
    const reachOut = ahead.length ? Math.max(...ahead.map(r => r.dot(direction))) : joints[2].distanceTo(joints[1]) * .6;
    const thick = percentile(ahead.map(r => r.clone().addScaledVector(direction, -r.dot(direction)).length()), .5);
    radius[2] = Number.isFinite(thick) ? thick * PRESS : radius[1] * .9;
    joints.push(joints[2].clone().addScaledVector(direction, Math.max(reachOut - radius[2], reachOut * .5)));
    return { nodes, joints, radius };
  };
  const fingers = fingerNodes.map((nodes, i) => digit(nodes, 1 + i * 3)), thumb = digit(thumbNodes, 13);
  const breadth = knuckle[0].distanceTo(knuckle[3]) + (fingers[0].radius[0] + fingers[3].radius[0]) / PRESS, unit = breadth / .084;
  const radius = handle(unit);
  // Palm thickness under the knuckles: how far the palm's skin stands out from the line through the outer knuckles.
  const centreAcross = (knuckle[0].clone().add(knuckle[3])).multiplyScalar(.5), knuckleReach = centreAcross.clone().sub(W).dot(distal);
  const flesh = percentile(skin[0].filter(p => { const along = p.clone().sub(W).dot(distal) / knuckleReach; return along > .55 && along < .98; }).map(p => p.clone().sub(centreAcross).dot(palmar)).filter(v => v > 0), .8);
  const palm = Number.isFinite(flesh) ? flesh * .85 : fingers[1].radius[0] * 1.8;

  // The handle: parallel to the knuckle line, resting on the palm, as far behind the knuckles as lets
  // the index finger's first segment wrap it at 76 degrees.
  const depth = palm + radius, wrap = radians(76), around = radius + fingers[0].radius[0];
  const behind = (depth * Math.cos(wrap) - around) / Math.sin(wrap);
  const centre = centreAcross.clone().addScaledVector(distal, behind).addScaledVector(palmar, depth);
  const axis = across.clone();

  // Fingers. The first joint closes until its segment touches the handle. The second and third then curl together
  // (a finger's last joint follows its middle one) until one of their segments touches, and the last joint closes
  // the rest of the way on its own. A fingertip may press into the palm, not sink through it.
  const pose: Grip['pose'] = [], closed: THREE.Vector3[][] = [], report: Record<string, number> = {};
  fingers.forEach((finger, f) => {
    const first = finger.joints[1].clone().sub(finger.joints[0]).normalize(), hinge = first.clone().cross(palmar).normalize();
    const flexed = (angles: number[]) => {
      const points = [finger.joints[0].clone()]; let turned = 0;
      for (let j = 0; j < 3; j++) { turned += angles[j]; points.push(finger.joints[j + 1].clone().sub(finger.joints[j]).applyAxisAngle(hinge, turned).add(points[j])); }
      return points;
    };
    const gap = (points: THREE.Vector3[], j: number) => toLine(points[j], points[j + 1], centre, axis) - (radius + finger.radius[j]);
    const sunk = (points: THREE.Vector3[]) => { const tip = points[3].clone().sub(centreAcross); return tip.dot(distal) < 0 && tip.dot(palmar) < palm + finger.radius[2] * .3; };
    /** The smallest angle up to `limit` at which `stop` holds, or `otherwise`. */
    const close = (stop: (angle: number) => boolean, limit: number, otherwise: number) => {
      for (let step = 0; step <= limit; step += radians(1)) if (stop(step)) { let low = Math.max(0, step - radians(1)), high = step; for (let k = 0; k < 12; k++) { const mid = (low + high) / 2; if (stop(mid)) high = mid; else low = mid; } return low; }
      return otherwise;
    };
    const angles = [0, 0, 0], follow = (angle: number) => Math.min(FLEX_LIMIT[2], angle * CURL);
    angles[0] = close(angle => gap(flexed([angle, 0, 0]), 0) <= 0, FLEX_LIMIT[0], FLEX_LIMIT[0] * .9);
    angles[1] = close(angle => { const points = flexed([angles[0], angle, follow(angle)]); return gap(points, 1) <= 0 || gap(points, 2) <= 0 || sunk(points); }, FLEX_LIMIT[1], FLEX_LIMIT[1] * .9);
    angles[2] = follow(angles[1]) + close(angle => { const points = flexed([angles[0], angles[1], follow(angles[1]) + angle]); return gap(points, 2) <= 0 || sunk(points); }, FLEX_LIMIT[2] - follow(angles[1]), 0);
    finger.nodes.forEach((bone, j) => {
      const own = worldQ(bone);
      pose.push({ node: bone, quaternion: bone.quaternion.clone().multiply(own.clone().invert().multiply(turnQ(hinge, angles[j])).multiply(own)) });
      report[`${FINGERS[f]}${j + 1}`] = Math.round(THREE.MathUtils.radToDeg(angles[j]));
    });
    closed.push(flexed(angles));
  });

  // Thumb: search its joint rotations for the pose whose pad rests on the index finger, with nothing inside anything else.
  const T = thumb.joints, lengthScale = handLength;  // distances in the search are judged against the size of the hand
  const d2 = T[2].clone().sub(T[1]).normalize(), d3 = T[3].clone().sub(T[2]).normalize();
  const basis = (d: THREE.Vector3) => { const a = d.clone().cross(palmar).normalize(); return [a, d.clone().cross(a).normalize()]; };
  const [e2a, e2b] = basis(d2), [e3a, e3b] = basis(d3);
  const index = closed[0], onIndex = index[1].clone().lerp(index[2], .75);
  const foot = centre.clone().addScaledVector(axis, onIndex.clone().sub(centre).dot(axis));
  const target = onIndex.clone().add(onIndex.clone().sub(foot).normalize().multiplyScalar(fingers[0].radius[1] + thumb.radius[2]));
  const thumbSide = Math.sign(T[1].clone().sub(centre).dot(axis)) || 1;
  const half = Math.max(breadth / 2 + .02 * unit, .0625 * unit);
  const fromVector = (x: number, y: number, z: number) => { const angle = Math.hypot(x, y, z); return angle < 1e-9 ? new THREE.Quaternion() : turnQ(new THREE.Vector3(x / angle, y / angle, z / angle), angle); };
  const place = (w: number[]) => {
    const r1 = fromVector(w[0], w[1], w[2]);
    const r2 = r1.clone().multiply(fromVector(e2a.x * w[3] + e2b.x * w[4], e2a.y * w[3] + e2b.y * w[4], e2a.z * w[3] + e2b.z * w[4]));
    const r3 = r2.clone().multiply(fromVector(e3a.x * w[5] + e3b.x * w[6], e3a.y * w[5] + e3b.y * w[6], e3a.z * w[5] + e3b.z * w[6]));
    const t2 = T[0].clone().add(T[1].clone().sub(T[0]).applyQuaternion(r1)), t3 = t2.clone().add(T[2].clone().sub(T[1]).applyQuaternion(r2)), t4 = t3.clone().add(T[3].clone().sub(T[2]).applyQuaternion(r3));
    return [T[0], t2, t3, t4];
  };
  const measure = (w: number[]) => {
    const [, t2, t3, t4] = place(w), pad = t3.clone().lerp(t4, .55);
    let inside = 0;
    for (const [a, b, r] of [[t2, t3, thumb.radius[1]], [t3, t4, thumb.radius[2]]] as [THREE.Vector3, THREE.Vector3, number][]) {
      inside = Math.max(inside, radius + r - toLine(a, b, centre, axis));
      for (const points of closed.slice(0, 3)) for (let j = 0; j < 3; j++) inside = Math.max(inside, (fingers[closed.indexOf(points)].radius[j] + r) * .92 - toSegment(a, b, points[j], points[j + 1]));
    }
    return { pad, t2, t3, t4, miss: pad.distanceTo(target), inside, loose: Math.max(0, toLine(t2, t3, centre, axis) - radius - thumb.radius[1]) };
  };
  const cost = (w: number[]) => {
    const { t2, t3, t4, miss, inside, loose } = measure(w);
    let total = 6 * (miss / lengthScale) ** 2 + 90 * (Math.max(0, inside) / lengthScale) ** 2 + 1.5 * (loose / lengthScale) ** 2;
    for (const point of [t3, t4]) total += 90 * (Math.max(0, point.clone().sub(centre).dot(axis) * thumbSide - (half - thumb.radius[2])) / lengthScale) ** 2;
    const bend1 = Math.hypot(w[0], w[1], w[2]), bend2 = Math.hypot(w[3], w[4]), bend3 = Math.hypot(w[5], w[6]);
    total += 12 * (Math.max(0, bend1 - radians(70)) ** 2 + Math.max(0, bend2 - radians(62)) ** 2 + Math.max(0, bend3 - radians(80)) ** 2);
    // A thumb curls one way: its two bends must turn in the same sense.
    const curl1 = t2.clone().sub(T[0]).cross(t3.clone().sub(t2)), curl2 = t3.clone().sub(t2).cross(t4.clone().sub(t3));
    if (curl1.lengthSq() > 1e-12 && curl2.lengthSq() > 1e-12) total += 3 * Math.max(0, -curl1.normalize().dot(curl2.normalize())) * bend2 * bend3;
    return total + .04 * (bend1 * bend1 + bend2 * bend2 + bend3 * bend3);
  };
  let best: number[] = [], bestCost = Infinity;
  for (const lean of [.2, .5, .8, 1.1]) for (const roll of [-.4, 0, .4]) {
    // Start by swinging the thumb toward the palm about the finger direction, then search each angle in shrinking steps.
    const startAxis = distal.clone().multiplyScalar(side === 'right' ? -lean : lean).addScaledVector(across, roll * .5);
    const w = [startAxis.x, startAxis.y, startAxis.z, 0, 0, 0, 0];
    let current = cost(w);
    for (let step = .25; step > .002; step *= .6) for (let pass = 0; pass < 6; pass++) {
      let improved = false;
      for (let k = 0; k < 7; k++) for (const sign of [1, -1]) { w[k] += sign * step; const next = cost(w); if (next < current - 1e-9) { current = next; improved = true; } else w[k] -= sign * step; }
      if (!improved) break;
    }
    if (current < bestCost) { bestCost = current; best = [...w]; }
  }
  const rotations = [fromVector(best[0], best[1], best[2]), fromVector(e2a.x * best[3] + e2b.x * best[4], e2a.y * best[3] + e2b.y * best[4], e2a.z * best[3] + e2b.z * best[4]), fromVector(e3a.x * best[5] + e3b.x * best[6], e3a.y * best[5] + e3b.y * best[6], e3a.z * best[5] + e3b.z * best[6])];
  thumb.nodes.forEach((bone, j) => { const own = worldQ(bone); pose.push({ node: bone, quaternion: bone.quaternion.clone().multiply(own.clone().invert().multiply(rotations[j]).multiply(own)) }); });
  const result = measure(best);
  Object.assign(report, { thumbPadOffTarget_mm: Math.round(result.miss / unit * 1000), thumbInside_mm: Math.round(Math.max(0, result.inside) / unit * 1000), thumbOffHandle_mm: Math.round(result.loose / unit * 1000),
    handle_mm: Math.round(radius * 2 / unit * 1000), palm_mm: Math.round(palm / unit * 1000), finger_mm: Math.round(fingers[1].radius[0] * 2 / PRESS / unit * 1000), thumb_mm: Math.round(thumb.radius[1] * 2 / PRESS / unit * 1000), behindKnuckles_mm: Math.round(-behind / unit * 1000) });
  hand.updateWorldMatrix(true, false);
  return { hand, pose, centre: hand.worldToLocal(centre.clone()), axis: axis.clone().applyQuaternion(worldQ(hand).invert()).normalize(), half, unit, report };
}

/** Equipment in the character's hands: `dumbbells` (one a hand) or a `barbell` (both hands on one bar). Call `update()` once the body is posed. */
export function holdEquipment(scene: THREE.Object3D, performer: THREE.Object3D, rig: RigRest, kind: string, metre = 2.5 / 1.75) {
  if (kind !== 'dumbbells' && kind !== 'barbell' && kind !== 'handles') return null;
  toRest(rig, performer);
  const grips = (['left', 'right'] as const).map(side => solveGrip(performer, rig, side, unit => (kind === 'barbell' ? .014 : .0155) * unit));
  if (grips.some(grip => !grip)) return null;
  const [left, right] = grips as Grip[];
  const steel = new THREE.MeshStandardMaterial({ color: 0x1d2026, roughness: .5, metalness: .65 }), chrome = new THREE.MeshStandardMaterial({ color: 0xb9bec6, roughness: .3, metalness: .9 });
  const part = (radius: number, length: number, material: THREE.Material, offset = 0) => {
    const mesh = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, length, 48), material);
    mesh.position.y = offset; mesh.castShadow = true; return mesh;
  };
  const centre = (grip: Grip) => grip.hand.localToWorld(grip.centre.clone());
  const along = (grip: Grip) => grip.axis.clone().applyQuaternion(worldQ(grip.hand));
  const close = () => { for (const grip of [left, right]) for (const bone of grip.pose) bone.node.quaternion.copy(bone.quaternion); performer.updateMatrixWorld(true); };
  if (kind === 'barbell') {
    // A short bar with one bumper plate a side, as in the library clips. The handle is as thick as the hands
    // were closed for; everything else is life size for a performer 1.75 m tall.
    const bar = new THREE.Group(), handle = .014 * (left.unit + right.unit) / 2, full = .225 * metre;
    bar.add(part(handle, 1.56 * metre, chrome));
    const plates = [-1, 1].map(side => part(full, .05 * metre, steel, side * .6 * metre));
    bar.add(...plates); for (const side of [-1, 1]) bar.add(part(.028 * metre, .09 * metre, chrome, side * .68 * metre));
    scene.add(bar);
    // What a bar cannot pass through: the legs, as one capsule per thigh and shin, as thick as their skin.
    const hips = rig.get('hips'), arms = [left, right].map((_, i) => { const side = i ? 'right' : 'left'; return { upper: rig.get(`${side}arm`)?.node, lower: rig.get(`${side}forearm`)?.node, hinge: hingeOf(rig, `${side}arm`), neutral: unrolledArm(rig, side) }; });
    const legs = ['left', 'right'].flatMap(side => [['upleg', 'leg'], ['leg', 'foot']].flatMap(([from, to]) => {
      const a = rig.get(side + from)?.node, b = rig.get(side + to)?.node; if (!a || !b) return [];
      const start = worldP(a), end = worldP(b), span = end.clone().sub(start), reaches: number[] = [];
      performer.traverse(object => {
        if (!(object instanceof THREE.SkinnedMesh)) return;
        const id = object.skeleton.bones.indexOf(a as THREE.Bone), index = object.geometry.attributes.skinIndex, weights = object.geometry.attributes.skinWeight;
        if (id < 0 || !index) return;
        for (let v = 0; v < index.count; v += 3) for (let k = 0; k < 4; k++) if (index.getComponent(v, k) === id && weights.getComponent(v, k) > .6) {
          const at = object.getVertexPosition(v, new THREE.Vector3()).applyMatrix4(object.matrixWorld), t = at.clone().sub(start).dot(span) / span.lengthSq();
          if (t > .15 && t < .85) reaches.push(at.distanceTo(start.clone().addScaledVector(span, t)));
        }
      });
      return [{ a, b, radius: Number.isFinite(percentile(reaches, .7)) ? percentile(reaches, .7) : .08 * metre }];
    }));
    let rests = 0;  // height the bar cannot go below: its plates' radius, once `settle` has sized them
    // The grip. Hands do not slide along a loaded bar, and the bar hangs over the middle of the stance. A clip filmed
    // from the side cannot say how far apart the hands are (that distance runs along the camera's line of sight): in
    // the deadlift the captured wrists drifted from 26 to 54 cm apart and the left hand slid 19 cm along the bar.
    // So the distance between the hands is one number for the whole clip, found while `settle` is being prepared
    // (every `update()` before it is a measurement): the captured distance in the middle of its range, or the width
    // that puts the hands just outside the shins, whichever is wider; never narrower than the shoulders (arms hang
    // plumb or a little out, not in) and at most a third wider than them. The bar lies square to the stance when the
    // feet stand side by side (the captured pelvis turned ten degrees through the lift, and the bar with it).
    let grip = 0, hangs = false; const captured: number[] = [], outside: number[] = [], broad: number[] = [], straight: number[] = [];
    const feet = (['left', 'right'] as const).map(side => rig.get(`${side}foot`)?.node), shoulders = (['left', 'right'] as const).map(side => rig.get(`${side}arm`)?.node);
    const line = new THREE.Vector3(), middle = new THREE.Vector3(), stance = new THREE.Vector3();
    const spine = ['spine', 'spine1', 'spine2'].flatMap(key => { const node = rig.get(key)?.node; return node ? [node] : []; });
    return {
      grips: [left, right],
      /** Height of the bar above the floor, after `update()`. */
      lowest: () => bar.position.y,
      /** Distance between the middles of the two hands along the bar, in metres on a performer 1.75 m tall (0 until `settle`). */
      width: () => grip / metre,
      /** A lift from the floor sets its plates down there: they are as large as the bar's lowest height allows, up to full size. Fixes the grip from the updates so far. */
      settle(height: number) {
        rests = clamp(height, .15 * metre, full); for (const plate of plates) plate.scale.set(rests / full, 1, rests / full);
        if (captured.length) { const across = percentile(broad, .5); grip = clamp(Math.max(percentile(captured, .5), 2 * percentile(outside, .5)), across, 1.35 * across); }
        hangs = straight.length > 0 && percentile(straight, .5) < radians(15);   // arms straight for most of the clip: the bar hangs from them throughout
        return rests * 2 / metre;
      },
      update() {
        close();
        if (arms.some(arm => !arm.upper || !arm.lower)) return;
        const forward = new THREE.Vector3(0, 0, 1);
        if (hips) { forward.applyQuaternion(worldQ(hips.node).multiply(hips.world.clone().invert())); forward.y = 0; forward.normalize(); }
        // How straight the capture has the arms (the straighter of the two: one of them is usually behind the body
        // and guessed). A bar held on straight arms hangs from them; see below.
        const bent = Math.min(...[left, right].map((hold, i) => { const elbow = worldP(arms[i].lower!); return elbow.clone().sub(worldP(arms[i].upper!)).angleTo(worldP(hold.hand).sub(elbow)); }));
        if (!grip) straight.push(bent);
        const hang = hangs ? 1 : 1 - THREE.MathUtils.smoothstep(bent, radians(10), radians(30));
        for (let pass = 0; pass < 4; pass++) {
          // One rigid bar through two hands: level, square to the way the body faces, over the middle of the stance,
          // resting on its plates, in front of the legs.
          const span = centre(right).sub(centre(left));
          middle.copy(centre(left)).add(centre(right)).multiplyScalar(.5); middle.y = Math.max(middle.y, rests);
          line.crossVectors(forward, UP).normalize();
          if (feet[0] && feet[1]) { stance.copy(worldP(feet[1])).sub(worldP(feet[0])); stance.y = 0; if (stance.lengthSq() > 1e-6 && Math.abs(stance.normalize().dot(forward)) < .5) line.copy(stance); }
          if (line.dot(span) < 0) line.negate();
          if (feet[0] && feet[1]) { stance.copy(worldP(feet[0])).add(worldP(feet[1])).multiplyScalar(.5); middle.addScaledVector(line, stance.sub(middle).dot(line)); }
          const half = (grip || Math.abs(span.dot(line))) / 2;
          // Two straight arms on a level bar that lies square to the stance leave the chest no choice: the shoulders
          // lie along the bar. A clip filmed from the side cannot see how far back the far shoulder is; the capture
          // had it 8 cm behind the near one, and no bar position then lets both arms be straight (4 cm short on a
          // 55 cm arm is a 44 degree elbow). So as far as the arms hang straight, the spine is turned, a third at each
          // of its three joints, until the line of the shoulders is the bar's.
          if (hang > 0 && shoulders[0] && shoulders[1] && spine.length) {
            const across = worldP(shoulders[1]).sub(worldP(shoulders[0])).normalize(); if (across.dot(line) < 0) across.negate();
            const share = new THREE.Quaternion().slerp(new THREE.Quaternion().setFromUnitVectors(across, line), hang / spine.length);
            for (const bone of spine) setWorldQ(bone, share.clone().multiply(worldQ(bone)));
          }
          // Where the bar's middle must be for each arm to be exactly straight: a circle about each shoulder, in the
          // plane the bar's middle moves in. Arms that carry a hanging weight are ropes: the capture bent the hidden
          // arm by up to 46 degrees in a deadlift, where both hang straight. The bar goes where both circles agree
          // best, as far as the arms are straight in the capture (or all the way, where they are for most of the clip).
          const ropes = [left, right].map((hold, i) => {
            const shoulder = worldP(arms[i].upper!), elbow = worldP(arms[i].lower!), wrist = worldP(hold.hand), length = (shoulder.distanceTo(elbow) + elbow.distanceTo(wrist)) * .997;
            const from = shoulder.add(centre(hold).sub(wrist)).addScaledVector(line, (i ? -1 : 1) * half), aside = from.clone().sub(middle).dot(line);
            return { from, length, flat: from.clone().addScaledVector(line, -aside), radius: Math.sqrt(Math.max(1e-6, length * length - aside * aside)) };
          });
          if (hang > 0) {
            // The point nearest both circles, starting from where the captured hands are. (With the shoulders square
            // to the bar the circles all but coincide and this is the point on them straight out from the shoulders
            // toward the captured hands; where they cross is not sought: for near-equal circles that point is
            // anywhere.)
            const hung = middle.clone(), step = new THREE.Vector3();
            for (let round = 0; round < 24; round++) {
              step.set(0, 0, 0);
              for (const rope of ropes) { const out = hung.clone().sub(rope.flat); if (out.lengthSq() < 1e-10) out.set(0, -1, 0); step.add(rope.flat).addScaledVector(out.normalize(), rope.radius); }
              hung.copy(step).multiplyScalar(.5);
            }
            middle.lerp(hung, hang); middle.y = Math.max(middle.y, rests);
          }
          let push = 0;
          for (const leg of legs) {
            const gap = toSegment(middle.clone().addScaledVector(line, -.6 * metre), middle.clone().addScaledVector(line, .6 * metre), worldP(leg.a), worldP(leg.b));
            push = Math.max(push, handle + leg.radius * .92 - gap);
          }
          middle.addScaledVector(forward, push);
          // and never further than an arm reaches: a hand stays on the bar
          for (const rope of ropes) { const away = middle.clone().sub(rope.from), far = away.length(); if (far > rope.length) middle.addScaledVector(away.addScaledVector(line, -away.dot(line)).normalize(), rope.length - far); }
          middle.y = Math.max(middle.y, rests);
          if (!grip && pass === 3) {
            // Measuring: how far apart the capture has the hands, how broad the shoulders are, and where the outer
            // side of each shin is at the ankle (the hand's middle goes there: just outside the leg).
            captured.push(Math.abs(span.dot(line)));
            if (shoulders[0] && shoulders[1]) broad.push(worldP(shoulders[0]).distanceTo(worldP(shoulders[1])));
            if (feet[0] && feet[1]) outside.push(Math.abs(worldP(feet[1]).sub(worldP(feet[0])).dot(line)) / 2 + Math.max(0, ...legs.map(leg => leg.radius)) * .7);
          }
          [left, right].forEach((hold, i) => {
            const own = along(hold); if (own.dot(line) < 0) own.negate();
            const angle = own.angleTo(line), limit = radians(40), wanted = angle > limit ? own.clone().lerp(line, limit / angle).normalize() : line;
            const turned = new THREE.Quaternion().setFromUnitVectors(own, wanted).multiply(worldQ(hold.hand));
            setWorldQ(hold.hand, turned);
            // Re-reach the arm so the closed hand sits on the bar, then give the hand its turn back.
            const goal = worldP(hold.hand).add(middle.clone().addScaledVector(line, (i ? 1 : -1) * half).sub(centre(hold)));
            reach(arms[i].upper!, arms[i].lower!, hold.hand, goal, arms[i].hinge, arms[i].neutral);
            setWorldQ(hold.hand, turned);
          });
        }
        bar.position.copy(middle); bar.quaternion.setFromUnitVectors(UP, line);
      },
    };
  }
  const pair = [left, right].map(grip => {
    // `handles` draws the bare handle, to inspect a grip with nothing in the way.
    const dumbbell = new THREE.Group(), head = .055 * metre;
    dumbbell.add(part(.0155 * grip.unit, grip.half * 2 + head, chrome));
    if (kind === 'dumbbells') dumbbell.add(part(.072 * metre, head, steel, -(grip.half + head / 2)), part(.072 * metre, head, steel, grip.half + head / 2));
    scene.add(dumbbell); return dumbbell;
  });
  return {
    grips: [left, right],
    update() {
      close();
      [left, right].forEach((grip, i) => { pair[i].position.copy(centre(grip)); pair[i].quaternion.setFromUnitVectors(UP, along(grip)); });
    },
  };
}

// ---------------------------------------------------------------------------------------------
// Hands that rest on the body
// ---------------------------------------------------------------------------------------------
// A captured hand on a hip is where the filmed athlete's hip was. On a character with wider hips, a
// narrower waist or other arms it lands inside the body, or short of it. `restHands` keeps a hand that
// comes to the body on its skin. The body is the character's own skin, as points that move with their
// bones, so a thigh that rises under a hand is met where it is drawn. The hand is brought out of the
// body, laid along the skin as far as a wrist bends and set down on it; each finger then closes until
// it touches, or opens if it is under the skin. A finger only ever bends toward the palm: its knuckle
// opens no further than straight, its other joints are not touched, and what a straight finger cannot
// clear moves the whole hand. The nearer a hand comes to the body the more of this it gets, so a hand
// that only passes by is left as captured and nothing snaps. Every frame is solved from the captured
// pose alone, and every step varies smoothly with it, so a steady capture gives a steady hand.
const REST_NEAR = .025, REST_FAR = .06;  // metres above the skin: within NEAR a hand is resting there; beyond FAR it is left alone
const DEEP = .03;                         // metres under the skin from which "out" is where the arm went in, not where the nearest skin is
const WRIST_LIMIT = radians(62);          // how far a wrist bends from the line of the forearm
const LAY = .75;                          // share of the turn that lays a resting palm flat on the skin
const FINGER_LIFT = radians(26), FINGER_CLOSE = radians(42), FINGER_APART = radians(9);
const THUMB_LIFT = radians(40), THUMB_BACK = radians(9);  // a thumb lifts off the skin, but no further behind the palm than this
const GIVE = .85;                         // flesh gives where a hand rests: it touches at this share of its measured thickness

/** The smallest angle from 0 to `limit` at which `stop` holds, or NaN if it never does. */
function turnUntil(stop: (angle: number) => boolean, limit: number) {
  const step = radians(3);
  for (let high = step; ; high += step) {
    const angle = Math.min(high, limit);
    if (stop(angle)) { let low = Math.max(0, angle - step), top = angle; for (let k = 0; k < 6; k++) { const mid = (low + top) / 2; if (stop(mid)) top = mid; else low = mid; } return top; }
    if (angle >= limit) return NaN;
  }
}

/** The body's skin as points that move with their bones (the head, both arms and jewellery left out), to tell how far above or under the skin a point is. */
function bodySkin(performer: THREE.Object3D, rig: RigRest, spacing: number) {
  const under = (key: string) => { const set = new Set<THREE.Object3D>(); rig.get(key)?.node.traverse(node => { set.add(node); }); return set; };
  const body = under('hips'), head = under('head'), collar = [under('leftshoulder'), under('rightshoulder')], arm = [under('leftarm'), under('rightarm')];
  // 0: skin either hand can rest on; 1 and 2: the left and the right collar, which only the other hand reaches; -1: not the body
  const owner = (bone: THREE.Object3D) => !body.has(bone) || head.has(bone) || arm[0].has(bone) || arm[1].has(bone) || /^chain/i.test(bone.name) ? -1 : collar[0].has(bone) ? 1 : collar[1].has(bone) ? 2 : 0;
  type Part = { mesh: THREE.SkinnedMesh; rest: Float32Array; joints: Uint16Array; weights: Float32Array; used: number[]; palette: Float32Array; count: number };
  const parts: Part[] = [], tags: number[] = [], taken = new Set<string>(), point = new THREE.Vector3(), direction = new THREE.Vector3();
  performer.updateMatrixWorld(true);
  performer.traverse(object => {
    if (!(object instanceof THREE.SkinnedMesh)) return;
    const { position, normal, skinIndex, skinWeight } = object.geometry.attributes;
    if (!skinIndex || !skinWeight || !normal) return;
    const owners = object.skeleton.bones.map(owner);
    if (owners.every(tag => tag < 0)) return;
    const rest: number[] = [], joints: number[] = [], weights: number[] = [];
    for (let v = 0; v < position.count; v++) {
      let best = 0; for (let k = 1; k < 4; k++) if (skinWeight.getComponent(v, k) > skinWeight.getComponent(v, best)) best = k;
      const tag = owners[skinIndex.getComponent(v, best)]; if (tag < 0) continue;
      // One point for every `spacing` of skin is enough to tell where the surface is.
      object.getVertexPosition(v, point).applyMatrix4(object.matrixWorld);
      const cell = `${Math.floor(point.x / spacing)},${Math.floor(point.y / spacing)},${Math.floor(point.z / spacing)}`;
      if (taken.has(cell)) continue; taken.add(cell);
      point.fromBufferAttribute(position, v).applyMatrix4(object.bindMatrix); direction.fromBufferAttribute(normal, v).transformDirection(object.bindMatrix);
      rest.push(point.x, point.y, point.z, direction.x, direction.y, direction.z); tags.push(tag);
      for (let k = 0; k < 4; k++) { joints.push(skinIndex.getComponent(v, k)); weights.push(skinWeight.getComponent(v, k)); }
    }
    if (rest.length) parts.push({ mesh: object, rest: Float32Array.from(rest), joints: Uint16Array.from(joints), weights: Float32Array.from(weights), used: [...new Set(joints)], palette: new Float32Array(object.skeleton.bones.length * 16), count: rest.length / 6 });
  });
  if (!tags.length) return null;
  const at = new Float32Array(tags.length * 3), out = new Float32Array(tags.length * 3), apart = new Float32Array(tags.length), kernel = (1.5 * spacing) ** 2;
  const outer = new THREE.Matrix4(), matrix = new THREE.Matrix4();
  return {
    points: tags.length,
    /** Carry every point to where its bones have it now. */
    refresh() {
      let i = 0;
      for (const { mesh, rest, joints, weights, used, palette, count } of parts) {
        outer.multiplyMatrices(mesh.matrixWorld, mesh.bindMatrixInverse);
        for (const bone of used) matrix.multiplyMatrices(mesh.skeleton.bones[bone].matrixWorld, mesh.skeleton.boneInverses[bone]).premultiply(outer).toArray(palette, bone * 16);
        for (let v = 0; v < count; v++, i += 3) {
          const x = rest[v * 6], y = rest[v * 6 + 1], z = rest[v * 6 + 2], nx = rest[v * 6 + 3], ny = rest[v * 6 + 4], nz = rest[v * 6 + 5];
          let px = 0, py = 0, pz = 0, qx = 0, qy = 0, qz = 0;
          for (let k = 0; k < 4; k++) {
            const w = weights[v * 4 + k]; if (!w) continue;
            const m = joints[v * 4 + k] * 16;
            px += w * (palette[m] * x + palette[m + 4] * y + palette[m + 8] * z + palette[m + 12]); py += w * (palette[m + 1] * x + palette[m + 5] * y + palette[m + 9] * z + palette[m + 13]); pz += w * (palette[m + 2] * x + palette[m + 6] * y + palette[m + 10] * z + palette[m + 14]);
            qx += w * (palette[m] * nx + palette[m + 4] * ny + palette[m + 8] * nz); qy += w * (palette[m + 1] * nx + palette[m + 5] * ny + palette[m + 9] * nz); qz += w * (palette[m + 2] * nx + palette[m + 6] * ny + palette[m + 10] * nz);
          }
          const length = Math.hypot(qx, qy, qz) || 1;
          at[i] = px; at[i + 1] = py; at[i + 2] = pz; out[i] = qx / length; out[i + 1] = qy / length; out[i + 2] = qz / length;
        }
      }
    },
    /** The points within `reach` of `centre` that the hand of `side` (0 left, 1 right) can rest on. */
    around(centre: THREE.Vector3, reach: number, side: number) {
      const list: number[] = [];
      for (let i = 0; i < tags.length; i++) if (tags[i] !== side + 1 && (at[i * 3] - centre.x) ** 2 + (at[i * 3 + 1] - centre.y) ** 2 + (at[i * 3 + 2] - centre.z) ** 2 < reach * reach) list.push(i);
      return list;
    },
    /** How far `p` is above the skin (negative: under it), and which way the skin faces there. Each point of `list` near the
     *  closest one says how far `p` is above its own patch of skin; nearer points count for more, so the answer has no steps in it.
     *  `broad` widens the patch the facing is taken over (the height is not affected): the lie of a hip, not of one muscle on it. */
    height(p: THREE.Vector3, list: number[], outward?: THREE.Vector3, broad = 1) {
      let nearest = Infinity;
      for (let i = 0; i < list.length; i++) { const j = list[i] * 3, d = (p.x - at[j]) ** 2 + (p.y - at[j + 1]) ** 2 + (p.z - at[j + 2]) ** 2; apart[i] = d; if (d < nearest) nearest = d; }
      let total = 0, value = 0, nx = 0, ny = 0, nz = 0; const wide = broad * broad;
      for (let i = 0; i < list.length; i++) {
        const excess = (apart[i] - nearest) / kernel; if (excess > 9 * wide) continue;
        const j = list[i] * 3;
        if (outward) { const w = Math.exp(-excess / wide); nx += w * out[j]; ny += w * out[j + 1]; nz += w * out[j + 2]; }
        if (excess > 9) continue;
        const w = Math.exp(-excess);
        value += w * ((p.x - at[j]) * out[j] + (p.y - at[j + 1]) * out[j + 1] + (p.z - at[j + 2]) * out[j + 2]); total += w;
      }
      if (outward) outward.set(nx, ny, nz).normalize();
      return total ? value / total : Infinity;
    },
    /** Which way the skin faces where an arm went into the body: the skin that lies along the line from `p`, under the skin, toward
     *  `q` up the arm and looks that way. Returns how much skin answered (0: none, and `outward` is left as it was). */
    entry(p: THREE.Vector3, q: THREE.Vector3, list: number[], outward: THREE.Vector3) {
      const dx = q.x - p.x, dy = q.y - p.y, dz = q.z - p.z, length = Math.hypot(dx, dy, dz) || 1, near = 4 * kernel;
      let nx = 0, ny = 0, nz = 0;
      for (let i = 0; i < list.length; i++) {
        const j = list[i] * 3, toward = (out[j] * dx + out[j + 1] * dy + out[j + 2] * dz) / length; if (toward <= 0) continue;
        const vx = at[j] - p.x, vy = at[j + 1] - p.y, vz = at[j + 2] - p.z, t = clamp((vx * dx + vy * dy + vz * dz) / (length * length), 0, .6);
        const excess = ((vx - t * dx) ** 2 + (vy - t * dy) ** 2 + (vz - t * dz) ** 2) / near; if (excess > 9) continue;
        const w = toward * Math.exp(-excess); nx += w * out[j]; ny += w * out[j + 1]; nz += w * out[j + 2];
      }
      const size = Math.hypot(nx, ny, nz);
      if (size > 1e-9) outward.set(nx / size, ny / size, nz / size);
      return size;
    },
  };
}

type Touch = { node: THREE.Object3D; local: THREE.Vector3; radius: number; digit: number };  // digit: 0 the palm, 1-4 the fingers, 5 the thumb

/** Keeps hands that come to the body resting on its skin. Call `update()` once the body is posed; hands that hold equipment have no need of it. */
export function restHands(performer: THREE.Object3D, rig: RigRest, metre = 2.5 / 1.75) {
  toRest(rig, performer);
  const skin = bodySkin(performer, rig, .012 * metre);
  if (!skin) return null;
  const hands = (['left', 'right'] as const).flatMap((side, index) => {
    const frame = handFrame(rig, side), upper = rig.get(`${side}arm`)?.node, lower = rig.get(`${side}forearm`)?.node;
    if (!frame || !upper || !lower) return [];
    const { hand, wrist, knuckle, distal, palmar } = frame, flesh = handSkin(performer, frame), turned = worldQ(hand).invert();
    // Where a hand can touch: balls along the palm, every finger and the thumb, as thick as the skin around them.
    const touches: Touch[] = [];
    const touch = (node: THREE.Object3D, at: THREE.Vector3, radius: number, digit: number) => { const entry = { node, local: node.worldToLocal(at.clone()), radius: radius * GIVE, digit }; touches.push(entry); return entry; };
    const middle = knuckle[0].clone().add(knuckle[3]).multiplyScalar(.5), length = middle.clone().sub(wrist).dot(distal);
    const thick = (points: THREE.Vector3[], from: THREE.Vector3, to: THREE.Vector3) => {
      const d = to.clone().sub(from), r = percentile(points.map(p => p.distanceTo(from.clone().addScaledVector(d, clamp(p.clone().sub(from).dot(d) / d.lengthSq(), .15, .85)))), .5);
      return Number.isFinite(r) ? r : length * .085;
    };
    // The palm is thicker on its inner side: its balls sit in the middle of the flesh, not on the bones.
    const offsets = flesh[0].filter(p => { const along = p.clone().sub(wrist).dot(distal) / length; return along > .3 && along < .95; }).map(p => p.clone().sub(middle).dot(palmar));
    const front = percentile(offsets.filter(v => v > 0), .8), back = percentile(offsets.filter(v => v < 0).map(v => -v), .8), measured = Number.isFinite(front + back);
    const palm = measured ? (front + back) / 2 : length * .14, inward = measured ? (front - back) / 2 : 0;
    touch(hand, wrist.clone().addScaledVector(palmar, inward), palm, 0);
    touch(hand, wrist.clone().lerp(middle, .55).addScaledVector(palmar, inward), palm, 0);  // the middle of the palm: touches[1]
    const digits = [...frame.fingers, frame.thumb].map((nodes, f) => {
      const joints = nodes.map(node => worldP(node)), radius = [0, 1].map(j => thick(flesh[1 + f * 3 + j], joints[j], joints[j + 1]));
      // The last bone has no child: its tip is as far as its skin reaches, less the rounding of the fingertip. (This holds
      // wherever a rig puts that bone, at the last crease or out at the fingertip.)
      const direction = joints[2].clone().sub(joints[1]).normalize(), ahead = flesh[3 + f * 3].map(p => p.clone().sub(joints[2])).filter(r => r.dot(direction) > 0);
      const reachOut = ahead.length ? Math.max(...ahead.map(r => r.dot(direction))) : joints[2].distanceTo(joints[1]) * .6, round = percentile(ahead.map(r => r.clone().addScaledVector(direction, -r.dot(direction)).length()), .5);
      radius.push(Number.isFinite(round) ? round : radius[1] * .9);
      if (f < 4) {
        touch(hand, wrist.clone().lerp(joints[0], .5).addScaledVector(palmar, inward), palm, 0);
        touch(hand, joints[0], Math.max(radius[0], palm * .8), 0);
      } else {
        // The ball of the thumb is part of the palm: it is as thick as most of its skin stands off the bone.
        const from = joints[0], d = joints[1].clone().sub(from), ball = percentile(flesh[13].map(p => p.distanceTo(from.clone().addScaledVector(d, clamp(p.clone().sub(from).dot(d) / d.lengthSq(), 0, 1)))), .75);
        touch(hand, from.clone().addScaledVector(d, .4), Number.isFinite(ball) ? ball : palm, 0);
      }
      // `straight`: where the first segment points, in the hand's own axes, with the finger in line with the hand (the rest pose).
      return { nodes, straight: joints[1].clone().sub(joints[0]).normalize().applyQuaternion(turned),
        touches: [touch(nodes[0], joints[0].clone().lerp(joints[1], .5), radius[0], f + 1), touch(nodes[1], joints[1], (radius[0] + radius[1]) / 2, f + 1), touch(nodes[1], joints[1].clone().lerp(joints[2], .5), radius[1], f + 1),
          touch(nodes[2], joints[2], (radius[1] + radius[2]) / 2, f + 1), touch(nodes[2], joints[2].clone().addScaledVector(direction, Math.max(reachOut - radius[2], reachOut * .5)), radius[2], f + 1)] };
    });
    // The drawn skin of the hand (0) and the forearm (1), thinned out: what `measure` checks the result on.
    const mine = new Set<THREE.Object3D>(), below = new Set<THREE.Object3D>(), drawn: { mesh: THREE.SkinnedMesh; v: number; part: number }[] = [];
    hand.traverse(node => { mine.add(node); }); lower.traverse(node => { below.add(node); });
    performer.traverse(object => {
      if (!(object instanceof THREE.SkinnedMesh) || !object.geometry.attributes.skinIndex) return;
      const { skinIndex, skinWeight } = object.geometry.attributes, parts = object.skeleton.bones.map(bone => mine.has(bone) ? 0 : below.has(bone) ? 1 : -1);
      if (parts.every(part => part < 0)) return;
      for (let v = 0; v < skinIndex.count; v += 5) {
        let best = 0; for (let k = 1; k < 4; k++) if (skinWeight.getComponent(v, k) > skinWeight.getComponent(v, best)) best = k;
        const part = parts[skinIndex.getComponent(v, best)]; if (part >= 0) drawn.push({ mesh: object, v, part });
      }
    });
    return [{ side, index, hand, upper, lower, touches, drawn, fingers: digits.slice(0, 4), thumb: digits[4], reach: 1.3 * length + worldP(lower).distanceTo(wrist) + .05 * metre,
      palmar: palmar.clone().applyQuaternion(turned), distal: distal.clone().applyQuaternion(turned), neutral: worldQ(lower).invert().multiply(worldQ(hand)) }];
  });
  if (!hands.length) return null;
  const point = new THREE.Vector3(), probe = new THREE.Vector3(), facing = new THREE.Vector3(), push = new THREE.Vector3(), slack = 5e-4 * metre;
  return {
    /** How deep the drawn skin of each hand and forearm lies under the body's skin now (mm; 0 when none of it does). A check on
     *  the result, made on the mesh itself, not on the touch points the hands are solved with. */
    measure() {
      performer.updateMatrixWorld(true); skin.refresh();
      return Object.fromEntries(hands.map(hand => {
        const list = skin.around(worldP(hand.hand), hand.reach * 1.6, hand.index), deepest = [0, 0];
        if (list.length) for (const { mesh, v, part } of hand.drawn) deepest[part] = Math.min(deepest[part], skin.height(mesh.getVertexPosition(v, point).applyMatrix4(mesh.matrixWorld), list));
        return [hand.side, { hand: Math.round(-deepest[0] / metre * 1000), forearm: Math.round(-deepest[1] / metre * 1000) }];
      }));
    },
    /** How far each finger joint is bent toward the palm now (degrees; negative would be a finger bent backwards), as a check:
     *  the knuckle against the hand, each further joint against the segment before it. */
    bends() {
      performer.updateMatrixWorld(true);
      return Object.fromEntries(hands.map(hand => {
        const palmar = hand.palmar.clone().applyQuaternion(worldQ(hand.hand)), turn = worldQ(hand.hand);
        return [hand.side, hand.fingers.map(finger => {
          const joints = finger.nodes.map(node => worldP(node)), tip = finger.touches[4].node.localToWorld(finger.touches[4].local.clone());
          const along = [finger.straight.clone().applyQuaternion(turn), joints[1].clone().sub(joints[0]).normalize(), joints[2].clone().sub(joints[1]).normalize(), tip.sub(joints[2]).normalize()];
          const hinge = along[1].clone().cross(palmar).normalize();
          return [0, 1, 2].map(j => Math.round(THREE.MathUtils.radToDeg(Math.atan2(hinge.dot(along[j].clone().cross(along[j + 1])), along[j].dot(along[j + 1])))));
        })];
      }));
    },
    update() {
      performer.updateMatrixWorld(true); skin.refresh();
      const report: Record<string, { rests: number; under_mm: number; moved_mm: number }> = {};
      for (const hand of hands) {
        const captured = worldP(hand.hand), turn = worldQ(hand.hand), list = skin.around(captured, hand.reach, hand.index);
        if (!list.length) continue;
        // Every touch point in the hand's own axes, with the fingers as they are posed now.
        const spots = () => { const back = worldQ(hand.hand).invert(), from = worldP(hand.hand); return hand.touches.map(entry => entry.node.localToWorld(entry.local.clone()).sub(from).applyQuaternion(back)); };
        let spot = spots();
        /** How far the lowest chosen touch point is above the skin with the wrist at `wrist` and the hand turned to `turn`. */
        const lowest = (wrist: THREE.Vector3, turn: THREE.Quaternion, chosen: (entry: Touch) => boolean) => {
          let least = Infinity;
          hand.touches.forEach((entry, k) => { if (chosen(entry)) least = Math.min(least, skin.height(point.copy(spot[k]).applyQuaternion(turn).add(wrist), list) - entry.radius); });
          return least;
        };
        const everything = () => true, palmOnly = (entry: Touch) => entry.digit === 0;
        const depth = lowest(captured, turn, everything);
        if (depth > REST_FAR * metre) continue;
        const weight = smooth((REST_FAR * metre - depth) / ((REST_FAR - REST_NEAR) * metre));
        const bendLimit = Math.max(WRIST_LIMIT, worldQ(hand.lower).multiply(hand.neutral).angleTo(turn));  // never less than the wrist was captured with
        // Which way is out. Just under the skin it is the way the nearest skin faces. Deep in the body the nearest skin may
        // be the far side of a hip: there it is the way the skin faces where the arm went in.
        const out = new THREE.Vector3(), way = new THREE.Vector3(), centre = spot[1].clone().applyQuaternion(turn).add(captured);
        const sunk = -skin.height(centre, list, out, 3), deep = smooth(sunk / (DEEP * metre));
        way.copy(out);
        if (deep > 0) { const found = skin.entry(centre, worldP(hand.lower), list, way); way.lerpVectors(out, way, deep * smooth(found / 3)); if (way.lengthSq() < 1e-6) way.copy(out); way.normalize(); }
        // Bring the palm out of the body along that way: as far as it takes for none of it to be under the skin.
        const wrist = captured.clone();
        if (lowest(wrist, turn, palmOnly) < -slack) {
          const step = .004 * metre, clearAt = (far: number) => lowest(probe.copy(captured).addScaledVector(way, far), turn, palmOnly) >= -slack;
          let far = step; while (far < .2 * metre && !clearAt(far)) far += step;
          let low = far - step; for (let k = 0; k < 5; k++) { const mid = (low + far) / 2; if (clearAt(mid)) far = mid; else low = mid; }
          wrist.addScaledVector(way, far);
        }
        const start = wrist.clone();
        // Lay the hand along the skin under its palm. The side that faces the body (palm or back) is turned to face it
        // squarely; a hand that meets the body edge on keeps its turn. Fingers that still point into the body are levelled.
        // Only a hand whose palm is at the skin is laid on it: fingertips that brush past the body turn nothing.
        const palmar = hand.palmar.clone().applyQuaternion(turn);
        const laid = weight * smooth((REST_FAR * metre - (skin.height(point.copy(spot[1]).applyQuaternion(turn).add(start), list, out, 3) - hand.touches[1].radius)) / ((REST_FAR - REST_NEAR) * metre));
        const toward = -palmar.dot(out);
        turn.premultiply(new THREE.Quaternion().slerp(new THREE.Quaternion().setFromUnitVectors(palmar, out.clone().multiplyScalar(toward > 0 ? -1 : 1)), LAY * laid * smooth((Math.abs(toward) - .2) / .4)));
        const distal = hand.distal.clone().applyQuaternion(turn), into = -distal.dot(out);
        if (into > 0) turn.premultiply(new THREE.Quaternion().slerp(new THREE.Quaternion().setFromUnitVectors(distal, distal.clone().addScaledVector(out, into).normalize()), laid));
        /** Move the wrist out until none of the chosen touch points is under the skin. Each pushes the way its own skin faces,
         *  the deepest hardest, so there is no choosing between them from one frame to the next. */
        const clear = (chosen: (entry: Touch) => boolean) => {
          for (let pass = 0; pass < 12; pass++) {
            let total = 0, worst = 0; push.set(0, 0, 0);
            hand.touches.forEach((entry, k) => {
              if (!chosen(entry)) return;
              const under = entry.radius - skin.height(point.copy(spot[k]).applyQuaternion(turn).add(wrist), list, facing);
              if (under > 0) { push.addScaledVector(facing, under ** 3); total += under ** 2; worst = Math.max(worst, under); }
            });
            if (worst < slack) break;
            wrist.addScaledVector(push, 1 / total);
          }
        };
        const place = () => { reach(hand.upper, hand.lower, hand.hand, wrist, hingeOf(rig, `${hand.side}arm`)); setWorldQ(hand.hand, turn); };
        for (let round = 0; ; round++) {
          wrist.copy(start); clear(palmOnly);
          // A hand that hovers just above the skin is meant to be on it.
          const above = lowest(wrist, turn, everything);
          if (above > 0) wrist.addScaledVector(out, -above * weight);
          place();
          const straight = worldQ(hand.lower).multiply(hand.neutral), bend = straight.angleTo(turn);
          if (bend <= bendLimit + 1e-3 || round === 2) break;
          turn.slerp(straight, 1 - bendLimit / bend);
        }
        // Fingers. One left in the air above skin the palm faces closes at its knuckle toward it. One that is under the skin
        // opens at its knuckle, as far as straight and no further: a finger never bends back.
        const inner = hand.palmar.clone().applyQuaternion(turn), faces = smooth((-inner.dot(out) - .2) / .3);
        const bends = hand.fingers.map(finger => {
          const base = worldP(finger.nodes[0]), along = worldP(finger.nodes[1]).sub(base).normalize(), hinge = along.clone().cross(inner).normalize();
          const straight = finger.straight.clone().applyQuaternion(turn), bent = Math.atan2(hinge.dot(straight.clone().cross(along)), straight.dot(along));
          const open = clamp(bent, 0, FINGER_LIFT), shut = clamp(FLEX_LIMIT[0] - bent, 0, FINGER_CLOSE);
          const arms = finger.touches.map(entry => entry.node.localToWorld(entry.local.clone()).sub(base));
          const low = (angle: number) => Math.min(...arms.map((arm, k) => skin.height(point.copy(arm).applyAxisAngle(hinge, angle).add(base), list) - finger.touches[k].radius));
          const now = low(0); let angle = 0;
          if (now < -slack && open > 0) { angle = -turnUntil(lift => low(-lift) >= -slack, open); if (Number.isNaN(angle)) angle = -open; }
          // It closes by the turn that takes its nearest part most of the way down, worked out in one step from how far above
          // the skin it is. (Searching for the turn at which it touches exactly makes a finger at the edge of a hip snap
          // between two answers from one frame to the next.)
          else if (now > slack && shut > 0) angle = shut * Math.tanh(.85 * Math.atan(now / arms[4].length()) / shut) * weight * faces;
          return { finger, hinge, angle, open };
        });
        // Fingers move together: one that opens takes its neighbours most of the way with it (a lone raised finger points).
        for (const order of [[0, 1, 2, 3], [3, 2, 1, 0]]) for (let k = 1; k < 4; k++) bends[order[k]].angle = Math.max(-bends[order[k]].open, Math.min(bends[order[k]].angle, bends[order[k - 1]].angle + FINGER_APART));
        for (const { finger, hinge, angle } of bends) if (angle) setWorldQ(finger.nodes[0], turnQ(hinge, angle).multiply(worldQ(finger.nodes[0])));
        {
          // The thumb comes off the skin toward the back of the hand, as far as the plane of the palm and a little behind it.
          const base = worldP(hand.thumb.nodes[0]), along = worldP(hand.thumb.nodes[2]).sub(base).normalize(), arms = hand.thumb.touches.map(entry => entry.node.localToWorld(entry.local.clone()).sub(base));
          const low = (axis: THREE.Vector3, angle: number, away?: THREE.Vector3) => { let least = Infinity; arms.forEach((arm, k) => { const above = skin.height(point.copy(arm).applyAxisAngle(axis, angle).add(base), list, facing) - hand.thumb.touches[k].radius; if (above < least) { least = above; away?.copy(facing); } }); return least; };
          const away = new THREE.Vector3();
          if (low(UP, 0, away) < -slack) {
            const axis = along.clone().cross(away).normalize(), floor = Math.min(along.dot(inner), -Math.sin(THUMB_BACK));
            const most = turnUntil(lift => along.clone().applyAxisAngle(axis, lift).dot(inner) < floor, THUMB_LIFT), room = Number.isNaN(most) ? THUMB_LIFT : Math.max(0, most - radians(.5));
            let angle = room > 0 ? turnUntil(lift => low(axis, lift) >= -slack, room) : 0; if (Number.isNaN(angle)) angle = room;
            if (angle) setWorldQ(hand.thumb.nodes[0], turnQ(axis, angle).multiply(worldQ(hand.thumb.nodes[0])));
          }
        }
        // Whatever a finger could not clear by straightening moves the whole hand out.
        spot = spots(); const before = wrist.clone(); clear(everything);
        if (wrist.distanceTo(before) > slack) place();
        report[hand.side] = { rests: Math.round(weight * 100) / 100, under_mm: Math.round(Math.max(0, -depth) / metre * 1000), moved_mm: Math.round(wrist.distanceTo(captured) / metre * 1000) };
      }
      return report;
    },
  };
}
