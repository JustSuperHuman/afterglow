import * as THREE from 'three';
import { setMotionContact } from './shoulder-contact.ts';
import { installArmPoseCorrectives } from './arm-pose-correctives.ts';
import { installCc4Deformation } from './cc4-deformation.ts';
import { installDualQuaternionSkinning } from './dual-quaternion-skinning.ts';

const canonical = (name: string) => name.replace(/^mixamorig\d*[:_]?/i, '').replace(/[^a-z0-9]/gi, '').toLowerCase();
type BoneRest = { node: THREE.Object3D; world: THREE.Quaternion; parent: THREE.Quaternion; position: THREE.Vector3; rotation: THREE.Quaternion };
export type RigRest = Map<string, BoneRest>;
export function captureRig(root: THREE.Object3D): RigRest {
  root.updateMatrixWorld(true);
  const map: RigRest = new Map();
  root.traverse(node => {
    if (!(node instanceof THREE.Bone)) return;
    map.set(canonical(node.name), { node, world: node.getWorldQuaternion(new THREE.Quaternion()), parent: node.parent?.getWorldQuaternion(new THREE.Quaternion()) ?? new THREE.Quaternion(), position: node.position.clone(), rotation: node.quaternion.clone() });
  });
  installCc4Deformation(root, map);
  installArmPoseCorrectives(root, map);
  installDualQuaternionSkinning(root);
  return map;
}

// Rest-space correction preserves the target's proportions and accommodates the
// armature rotation difference between Blender GLB and standard Mixamo FBX rigs.
// Hip height is measured from the clip's first frame, or from the source rig's
// standing rest pose with `fromRest`: a take that starts on the floor (push-ups,
// burpees, sit-ups) would otherwise treat lying down as standing height.
// Each joint is converted when its keyframes are first read: a dancer only ever
// uses part of the library, and most plans never look at the fingers.
function converted(track: THREE.KeyframeTrack, convert: () => Float32Array) {
  let values: Float32Array | undefined;
  return Object.defineProperty(track, 'values', { get: () => values ??= convert(), set: (next: Float32Array) => { values = next; }, enumerable: true, configurable: true });
}
const opposite = (key: string) => key.startsWith('left') ? `right${key.slice(4)}` : key.startsWith('right') ? `left${key.slice(5)}` : key;
/** `mirror` dances the clip on the other side: every joint takes its opposite's movement, reflected left to right. */
export function retarget(clip: THREE.AnimationClip, source: RigRest, target: RigRest, fromRest = false, mirror = false) {
  const tracks: THREE.KeyframeTrack[] = [];
  for (const track of clip.tracks) {
    const split = track.name.lastIndexOf('.'), key = canonical(track.name.slice(0, split)), property = track.name.slice(split + 1);
    const from = source.get(key), to = target.get(mirror ? opposite(key) : key);
    if (!from || !to) continue;
    if (property === 'quaternion') {
      tracks.push(converted(new THREE.QuaternionKeyframeTrack(`${to.node.name}.quaternion`, track.times, track.values), () => {
        const values = new Float32Array(track.values.length);
        const pre = to.parent.clone().invert(), post = to.world.clone(), q = new THREE.Quaternion();
        if (!mirror) { pre.multiply(from.parent); post.premultiply(from.world.clone().invert()); }
        const intoWorld = from.parent, fromWorld = from.world.clone().invert();
        for (let i = 0; i < values.length; i += 4) {
          q.fromArray(track.values, i);
          if (mirror) { q.premultiply(intoWorld).multiply(fromWorld); q.y = -q.y; q.z = -q.z; }
          q.premultiply(pre).multiply(post).normalize().toArray(values, i);
        }
        return values;
      }));
    } else if (property === 'position' && key === 'hips') {
      const values = new Float32Array(track.values.length), start = fromRest ? from.position.clone() : new THREE.Vector3().fromArray(track.values);
      const scale = to.position.length() / Math.max(.01, from.position.length());
      const intoTarget = to.parent.clone().invert();
      const value = new THREE.Vector3();
      for (let i = 0; i < values.length; i += 3) {
        value.fromArray(track.values, i).sub(start).applyQuaternion(from.parent);
        value.x = 0; value.z = 0; value.multiplyScalar(scale).applyQuaternion(intoTarget).add(to.position).toArray(values, i);
      }
      tracks.push(new THREE.VectorKeyframeTrack(`${to.node.name}.position`, track.times, values));
    }
  }
  if (tracks.filter(t => t instanceof THREE.QuaternionKeyframeTrack).length < 12) throw new Error('Dance rig is incompatible. Use a humanoid Mixamo FBX/GLB with named bones.');
  setMotionContact(target.get('spine2')?.node, true);
  const mapped = new THREE.AnimationClip(clip.name, clip.duration, tracks), floor = clip.userData.floor as FloorPlan | undefined;
  if (floor) mapped.userData.floor = mirror ? mirrored(floor) : floor;
  return mapped;
}

/** Where a keyed move takes the body and each ankle over the floor, `rate` samples a count, in hip heights. */
export type FloorPlan = { rate: number; x: number[]; z: number[]; left: FootPlan; right: FootPlan; turn?: number | number[] };
/** `firm`: 1 on the floor, still or sliding; 0 in the air. */
export type FootPlan = { x: number[]; z: number[]; firm: number[] };
const flipped = (values: number[]) => values.map(v => -v);
function mirrored({ rate, x, z, left, right, turn }: FloorPlan): FloorPlan {
  return { rate, x: flipped(x), z, left: { ...right, x: flipped(right.x) }, right: { ...left, x: flipped(left.x) }, turn: Array.isArray(turn) ? flipped(turn) : turn && -turn };
}
