import * as THREE from 'three';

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
  return map;
}

// Rest-space correction preserves the target's proportions and accommodates the
// armature rotation difference between Blender GLB and standard Mixamo FBX rigs.
export function retarget(clip: THREE.AnimationClip, source: RigRest, target: RigRest) {
  const tracks: THREE.KeyframeTrack[] = [];
  for (const track of clip.tracks) {
    const split = track.name.lastIndexOf('.'), key = canonical(track.name.slice(0, split)), property = track.name.slice(split + 1);
    const from = source.get(key), to = target.get(key);
    if (!from || !to) continue;
    if (property === 'quaternion') {
      const values = new Float32Array(track.values.length);
      const pre = to.parent.clone().invert().multiply(from.parent);
      const post = from.world.clone().invert().multiply(to.world);
      const q = new THREE.Quaternion();
      for (let i = 0; i < values.length; i += 4) q.fromArray(track.values, i).premultiply(pre).multiply(post).normalize().toArray(values, i);
      tracks.push(new THREE.QuaternionKeyframeTrack(`${to.node.name}.quaternion`, track.times, values));
    } else if (property === 'position' && key === 'hips') {
      const values = new Float32Array(track.values.length), start = new THREE.Vector3().fromArray(track.values);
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
  return new THREE.AnimationClip(clip.name, clip.duration, tracks);
}
