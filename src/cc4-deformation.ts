import * as THREE from 'three';
import { installSegmentPose } from './segment-pose.ts';

/**
 * CC4's helper joints, as native Afterglow.Core.Models.Cc4Deformation drives them. CC4 puts the skin of the knees,
 * elbows, wrists and upper arms on helper joints rather than on the joints mocap animates:
 *  - elbow, knee and toe share joints take half of the joint's bend (volume at the crease);
 *  - forearm twist joints take one and two thirds of the hand's roll (no candy-wrapped wrist);
 *  - the shoulder-side upper-arm twist joint follows the arm's swing without its roll, and the elbow-side one takes
 *    half the roll, so rolling an arm no longer spins the whole deltoid and the chest skin next to it. A model can
 *    set its own two shares of the roll with `afterglow_upperarm_twist` on the rig (shoulder end first): Ms. Color
 *    uses [0.2, 0.9], which spreads the roll evenly from shoulder to elbow instead of wringing the arm above the
 *    elbow.
 * Mocap leaves these joints at rest relative to their parents. Their world matrices are set just before the skeleton
 * uploads its bone matrices, for every skeleton of a model flagged `afterglow_anatomy: cc4-dance-v2`.
 */
type Helper = { bone: THREE.Bone; rest: THREE.Quaternion; solve: (out: THREE.Quaternion) => void };
const installed = new WeakSet<THREE.Object3D>();
declare module 'three' { interface Skeleton { userData?: Record<string, unknown> } }

export function installCc4Deformation(root: THREE.Object3D, rig: Map<string, { node: THREE.Object3D }>) {
  if (installed.has(root)) return;
  let flagged = false; let upperarmTwist = [0, .5];
  let segments: string | undefined;
  root.traverse(node => {
    if (node.userData?.afterglow_anatomy !== 'cc4-dance-v2') return;
    flagged = true;
    segments = node.userData.afterglow_segment_roll;
    const shares = node.userData.afterglow_upperarm_twist;
    if (Array.isArray(shares) && shares.length === 2 && shares.every(v => Number.isFinite(v))) upperarmTwist = shares.map(v => Math.min(1, Math.max(0, v)));
  });
  if (!flagged) return;
  installed.add(root);
  root.updateMatrixWorld(true);
  if (segments) {
    installSegmentPose(root, typeof segments === 'string' ? JSON.parse(segments) : segments);
    return;
  }
  const bones = new Map<string, THREE.Bone>();
  root.traverse(node => { if (node instanceof THREE.Bone) bones.set(node.name, node); });
  const restOf = new Map<THREE.Object3D, THREE.Quaternion>();
  const rest = (node: THREE.Object3D) => {
    let q = restOf.get(node);
    if (!q) restOf.set(node, q = node.getWorldQuaternion(new THREE.Quaternion()));
    return q;
  };
  const p = new THREE.Vector3(), s = new THREE.Vector3();
  const world = (node: THREE.Object3D, out: THREE.Quaternion) => { node.matrixWorld.decompose(p, out, s); return out; };
  const position = (node: THREE.Object3D, out: THREE.Vector3) => out.setFromMatrixPosition(node.matrixWorld);
  const deltaQ = (node: THREE.Object3D, out: THREE.Quaternion) => world(node, out).multiply(rest(node).clone().invert());
  const qa = new THREE.Quaternion(), qb = new THREE.Quaternion(), qc = new THREE.Quaternion(), va = new THREE.Vector3(), vb = new THREE.Vector3();
  const identity = new THREE.Quaternion();
  /** Twist of `relative` about `axis` (unit), as a quaternion. */
  const twistAbout = (relative: THREE.Quaternion, axis: THREE.Vector3, out: THREE.Quaternion) => {
    const d = relative.x * axis.x + relative.y * axis.y + relative.z * axis.z;
    out.set(axis.x * d, axis.y * d, axis.z * d, relative.w);
    return out.lengthSq() > 1e-10 ? out.normalize() : out.identity();
  };
  const helpers: Helper[] = [];
  const add = (name: string, solve: Helper['solve']) => {
    const bone = bones.get(name); if (bone) helpers.push({ bone, rest: rest(bone).clone(), solve });
  };
  // Rest rotations of every driver, captured now (bind pose), never lazily during a dance.
  for (const side of ['left', 'right'])
    for (const key of ['shoulder', 'arm', 'forearm', 'hand', 'upleg', 'leg', 'foot', 'toebase']) { const n = rig.get(side + key)?.node; if (n) rest(n); }
  for (const [cc, side] of [['L', 'left'], ['R', 'right']] as const) {
    const node = (key: string) => rig.get(side + key)?.node;
    for (const [helper, first, second] of [['Elbow', 'arm', 'forearm'], ['Knee', 'upleg', 'leg'], ['ToeBase', 'foot', 'toebase']] as const) {
      const a = node(first), b = node(second); if (!a || !b) continue;
      add(`CC_Base_${cc}_${helper}ShareBone`, out => { deltaQ(a, qa); deltaQ(b, qb); out.slerpQuaternions(qa, qb, .5); });
    }
    const forearm = node('forearm'), hand = node('hand'), arm = node('arm'), shoulder = node('shoulder');
    if (forearm && hand) for (const i of [1, 2]) add(`CC_Base_${cc}_ForearmTwist0${i}`, out => {
      deltaQ(forearm, qa); deltaQ(hand, qb);
      const relative = qb.multiply(qa.clone().invert()).normalize();
      const axis = position(hand, va).sub(position(forearm, vb)).normalize();
      out.slerpQuaternions(identity, twistAbout(relative, axis, qc), i / 3).multiply(qa);
    });
    if (arm && shoulder && forearm) for (const i of [1, 2]) add(`CC_Base_${cc}_UpperarmTwist0${i}`, out => {
      deltaQ(shoulder, qa); deltaQ(arm, qb);
      const relative = qb.multiply(qa.clone().invert()).normalize();
      const axis = position(forearm, va).sub(position(arm, vb)).normalize();
      const twist = twistAbout(relative, axis, qc);
      const swing = twist.clone().invert().multiply(relative);
      out.slerpQuaternions(identity, twist, upperarmTwist[i - 1]).multiply(swing).multiply(qa);
    });
  }
  if (!helpers.length) return;
  const desired = new THREE.Quaternion(), place = new THREE.Vector3(), scale = new THREE.Vector3(), current = new THREE.Quaternion();
  const apply = () => {
    for (const helper of helpers) {
      helper.solve(desired); desired.multiply(helper.rest);
      helper.bone.matrixWorld.decompose(place, current, scale);
      helper.bone.matrixWorld.compose(place, desired, scale);
    }
  };
  const skeletons = new Set<THREE.Skeleton>();
  root.traverse(node => { if (node instanceof THREE.SkinnedMesh) skeletons.add(node.skeleton); });
  for (const skeleton of skeletons) {
    const update = skeleton.update.bind(skeleton);
    skeleton.update = () => { apply(); update(); };
    skeleton.userData = { ...(skeleton.userData ?? {}), afterglowCc4Helpers: helpers.length };
  }
}
