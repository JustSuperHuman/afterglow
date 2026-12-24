import * as THREE from 'three';
import { readSkinnedJoint, readSkinnedOrientation } from './shoulder-contact.ts';

const installed = new WeakSet<THREE.Object3D>();
type Rig = Map<string, { node: THREE.Object3D }>;

/**
 * Arm-elevation correctives, measured in the performer's moving chest frame (as native ArmPoseCorrectives does).
 * - `color-arms-up-v2`: one raised-arm sculpt per side fades in above the bind pose.
 * - `afterglow_bend_correctives` (the Color dancers): shapes for deeply bent elbows and knees, where forearm meets
 *   biceps and calf meets hamstring, keyed by the bend of the joint.
 * - `afterglow_arm_correctives` (the Color dancers): keyed shapes below the bind pose (the original arms-down
 *   sculpt) and above it (raised arms, where skinning alone balloons the shoulder). Neighbouring keys blend linearly,
 *   the bind pose is the zero key, and the outermost keys hold beyond their elevations.
 * - `afterglow_reach_correctives` (the Color dancers): shapes for an arm held in front of the chest (a hip hinge, a
 *   row, a front squat), where skinning alone leaves the back of the shoulder standing as a square wing and passes
 *   the inner arm through the chest. Keyed on a grid by the arm's azimuth round from sideways to the front and its
 *   elevation above the level, both in the chest's frame; see `reachWeights`.
 */
export function installArmPoseCorrectives(root: THREE.Object3D, rig: Rig) {
  const chest = rig.get('spine2')?.node, neck = rig.get('neck')?.node, spine = rig.get('spine1')?.node;
  if (!chest || !neck || !spine) return;
  const restChest = chest.getWorldQuaternion(new THREE.Quaternion());
  const up = neck.getWorldPosition(new THREE.Vector3()).sub(spine.getWorldPosition(new THREE.Vector3())).normalize();
  const localUp = up.clone().applyQuaternion(restChest.clone().invert());
  const elevationOf = (arm: THREE.Object3D, elbow: THREE.Object3D, upAxis: THREE.Vector3, scratch: THREE.Vector3, other: THREE.Vector3) =>
    Math.asin(THREE.MathUtils.clamp(readSkinnedJoint(elbow, scratch).sub(readSkinnedJoint(arm, other)).normalize().dot(upAxis), -1, 1));
  root.traverse(node => {
    if (installed.has(node)) return;
    const keyed = node.userData.afterglow_arm_correctives, bends = node.userData.afterglow_bend_correctives, reach = node.userData.afterglow_reach_correctives;
    const parsed = (value: unknown) => typeof value === 'string' ? JSON.parse(value) : value;
    if (keyed || bends || reach) { installed.add(node); installKeyed(node, parsed(keyed) ?? {}, parsed(bends) ?? [], parsed(reach) ?? {}); return; }
    if (!(node instanceof THREE.Mesh) || node.userData.afterglow_reconstruction !== 'color-arms-up-v2') return;
    const dictionary = node.morphTargetDictionary, influences = node.morphTargetInfluences;
    if (!dictionary || !influences) return;
    const controls = ['left', 'right'].flatMap(side => {
      const arm = rig.get(`${side}arm`)?.node, elbow = rig.get(`${side}forearm`)?.node;
      const shape = dictionary[`ArmRaise${side === 'left' ? 'Left' : 'Right'}`];
      if (!arm || !elbow || shape === undefined) return [];
      const degrees = Number(node.userData[`afterglow_arm_raise_degrees_${side}`] ?? 45);
      return [{ arm, elbow, shape, rest: elevationOf(arm, elbow, up, new THREE.Vector3(), new THREE.Vector3()),
        raised: THREE.MathUtils.degToRad(THREE.MathUtils.clamp(Number.isFinite(degrees) ? degrees : 45, 20, 80)) }];
    });
    const worldUp = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3(), rotation = new THREE.Quaternion();
    const previous = node.onBeforeRender;
    node.onBeforeRender = (renderer, scene, camera, geometry, material, group) => {
      worldUp.copy(localUp).applyQuaternion(readSkinnedOrientation(chest,rotation));
      for (const control of controls) {
        const t = THREE.MathUtils.clamp((elevationOf(control.arm, control.elbow, worldUp, a, b) - control.rest) / control.raised, 0, 1);
        influences[control.shape] = t * t * (3 - 2 * t);
      }
      previous.call(node, renderer, scene, camera, geometry, material, group);
    };
    installed.add(node);
  });

  type Bend = { joint: string; from: string; to: string; keys: { shape: string; degrees: number }[] };
  function installKeyed(owner: THREE.Object3D, keys: Record<string, { shape: string; elevation: number }[]>, bends: Bend[], reach: Record<string, { shape: string; azimuth: number; elevation?: number }[]>) {
    if (!chest) return;
    const torso = chest;
    const meshes: THREE.Mesh[] = [];
    owner.traverse(child => { if (child instanceof THREE.Mesh && child.morphTargetDictionary && child.morphTargetInfluences) meshes.push(child); });
    if (!meshes.length) return;
    const sides = ['left', 'right'].flatMap(side => {
      const arm = rig.get(`${side}arm`)?.node, elbow = rig.get(`${side}forearm`)?.node, list = keys[side];
      if (!arm || !elbow || !Array.isArray(list) || !list.length) return [];
      const sorted = [...list].sort((p, q) => q.elevation - p.elevation)
        .map(k => ({ elevation: THREE.MathUtils.degToRad(k.elevation), slots: meshes.flatMap(m => m.morphTargetDictionary![k.shape] === undefined ? [] : [{ mesh: m, index: m.morphTargetDictionary![k.shape] }]) }));
      return [{ arm, elbow, rest: elevationOf(arm, elbow, up, new THREE.Vector3(), new THREE.Vector3()), keys: sorted, weights: new Float32Array(sorted.length) }];
    });
    const slotsOf = (shape: string) => meshes.flatMap(m => m.morphTargetDictionary![shape] === undefined ? [] : [{ mesh: m, index: m.morphTargetDictionary![shape] }]);
    // Forward reach: keyed by the arm's azimuth and elevation in the chest's frame. `out` is the bind pose's sideways arm with its
    // share of `up` removed, `forward` completes the frame; both are kept in the chest's own axes so they turn with it.
    const toChest = restChest.clone().invert();
    const reaching = ['left', 'right'].flatMap(side => {
      const arm = rig.get(`${side}arm`)?.node, elbow = rig.get(`${side}forearm`)?.node, list = reach[side];
      if (!arm || !elbow || !Array.isArray(list) || !list.length) return [];
      const out = elbow.getWorldPosition(new THREE.Vector3()).sub(arm.getWorldPosition(new THREE.Vector3()));
      out.addScaledVector(up, -out.dot(up)).normalize();
      const forward = side === 'left' ? out.clone().cross(up) : up.clone().cross(out);
      return [{ arm, elbow, out: out.applyQuaternion(toChest), forward: forward.normalize().applyQuaternion(toChest), grid: reachGrid(list.map(k => THREE.MathUtils.degToRad(k.azimuth)), list.map(k => THREE.MathUtils.degToRad(k.elevation ?? 0))),
        slots: list.map(k => slotsOf(k.shape)), weights: new Float32Array(list.length) }];
    });
    // Deep bends (elbows, knees): keyed by the angle between the limb's two bones, zero when it is straight.
    const joints = (Array.isArray(bends) ? bends : []).flatMap(bend => {
      const from = rig.get(bend.from)?.node, joint = rig.get(bend.joint)?.node, to = rig.get(bend.to)?.node;
      if (!from || !joint || !to || !Array.isArray(bend.keys) || !bend.keys.length) return [];
      return [{ from, joint, to, angles: bend.keys.map(k => THREE.MathUtils.degToRad(k.degrees)), slots: bend.keys.map(k => slotsOf(k.shape)), weights: new Float32Array(bend.keys.length) }];
    });
    if (!sides.length && !joints.length && !reaching.length) return;
    const worldUp = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), rotation = new THREE.Quaternion();
    const worldOut = new THREE.Vector3(), worldForward = new THREE.Vector3();
    let frame = -1;
    const update = (renderer: THREE.WebGLRenderer) => {
      if (renderer.info.render.frame === frame) return;
      frame = renderer.info.render.frame;
      worldUp.copy(localUp).applyQuaternion(readSkinnedOrientation(torso,rotation));
      for (const side of sides) {
        keyWeights(side.keys.map(k => k.elevation), elevationOf(side.arm, side.elbow, worldUp, a, b) - side.rest, side.weights);
        side.keys.forEach((key, i) => { for (const slot of key.slots) slot.mesh.morphTargetInfluences![slot.index] = side.weights[i]; });
      }
      for (const side of reaching) {
        worldOut.copy(side.out).applyQuaternion(rotation); worldForward.copy(side.forward).applyQuaternion(rotation);
        reachWeights(side.grid, readSkinnedJoint(side.elbow, a).sub(readSkinnedJoint(side.arm, b)).normalize(), worldUp, worldOut, worldForward, side.weights);
        side.slots.forEach((slots, i) => { for (const slot of slots) slot.mesh.morphTargetInfluences![slot.index] = side.weights[i]; });
      }
      for (const joint of joints) {
        readSkinnedJoint(joint.joint, b);
        readSkinnedJoint(joint.from, a).sub(b).negate().normalize();
        readSkinnedJoint(joint.to, c).sub(b).normalize();
        keyWeights(joint.angles, Math.acos(THREE.MathUtils.clamp(a.dot(c), -1, 1)), joint.weights);
        joint.slots.forEach((slots, i) => { for (const slot of slots) slot.mesh.morphTargetInfluences![slot.index] = joint.weights[i]; });
      }
    };
    for (const mesh of meshes) {
      const previous = mesh.onBeforeRender;
      mesh.onBeforeRender = (renderer, scene, camera, geometry, material, group) => { update(renderer); previous.call(mesh, renderer, scene, camera, geometry, material, group); };
    }
  }
}

/** The grid forward-reach keys lie on: every key's azimuth and elevation (radians), sorted into columns and rows. */
export function reachGrid(azimuths: number[], elevations: number[]) {
  const columns = [...new Set(azimuths)].sort((p, q) => p - q), rows = [...new Set(elevations)].sort((p, q) => p - q);
  return { columns, rows, column: azimuths.map(v => columns.indexOf(v)), row: elevations.map(v => rows.indexOf(v)), across: new Float32Array(columns.length), along: new Float32Array(rows.length) };
}

/**
 * Weights of forward-reach correctives for an upper arm pointing along `direction` (unit), given the chest's `up`,
 * `out` (sideways, away from the body on this arm's side) and `forward` axes. The keys lie on a grid of azimuth
 * (round from sideways to the front) by elevation (above the chest's level). Along the azimuth they blend linearly
 * from none at sideways and hold past the last; an arm behind the chest's plane gets none. Along the elevation they
 * blend linearly between rows, and beyond the lowest and the highest row they fade with the square of how level the
 * arm is against that row, because an arm that hangs or points overhead has no azimuth to speak of.
 */
export function reachWeights(grid: ReturnType<typeof reachGrid>, direction: THREE.Vector3, up: THREE.Vector3, out: THREE.Vector3, forward: THREE.Vector3, weights = new Float32Array(grid.column.length)) {
  const { rows, along } = grid, last = rows.length - 1, elevation = Math.asin(THREE.MathUtils.clamp(direction.dot(up), -1, 1));
  keyWeights(grid.columns, Math.atan2(direction.dot(forward), direction.dot(out)), grid.across);
  const level = (angle: number) => Math.cos(angle) ** 2;
  along.fill(0);
  if (last < 0) return weights.fill(0);
  if (elevation <= rows[0]) along[0] = Math.min(1, level(elevation) / Math.max(level(rows[0]), 1e-6));
  else if (elevation >= rows[last]) along[last] = Math.min(1, level(elevation) / Math.max(level(rows[last]), 1e-6));
  else {
    let k = 1;
    while (elevation > rows[k]) k++;
    const t = (elevation - rows[k - 1]) / (rows[k] - rows[k - 1]);
    along[k - 1] = 1 - t; along[k] = t;
  }
  for (let i = 0; i < weights.length; i++) weights[i] = grid.across[grid.column[i]] * along[grid.row[i]];
  return weights;
}

/**
 * Weights of keyed correctives at an arm elevation (both relative to the bind pose). Keys may lie below the bind pose
 * (arms down) and above it (arms raised), in any order; the bind pose is a key of its own at zero with no shape.
 * Neighbouring keys blend linearly and the outermost keys hold beyond their elevations.
 */
export function keyWeights(elevations: number[], elevation: number, out = new Float32Array(elevations.length)) {
  out.fill(0);
  // The nearest key at or below the elevation and the nearest above it; -1 stands for the bind pose.
  let low = -2, high = -2, lowAt = -Infinity, highAt = Infinity;
  const consider = (index: number, at: number) => {
    if (at <= elevation && at >= lowAt) { low = index; lowAt = at; }
    if (at > elevation && at < highAt) { high = index; highAt = at; }
  };
  consider(-1, 0);
  for (let i = 0; i < elevations.length; i++) consider(i, elevations[i]);
  if (low === -2) { if (high >= 0) out[high] = 1; return out; }
  if (high === -2) { if (low >= 0) out[low] = 1; return out; }
  const t = (elevation - lowAt) / (highAt - lowAt);
  if (low >= 0) out[low] = 1 - t;
  if (high >= 0) out[high] = t;
  return out;
}
