import * as T from 'three';
import { makeMotionFit } from './motion-fit.ts';
import { makeShoulderContact } from './shoulder-contact.ts';
import { makeFingertipContact } from './fingertip-contact.ts';
import { makeFingerTravel, makeGripFilter } from './finger-pose.ts';

type Channels = Record<string, number[][]>;
type Driver = { joint: string; shape: string; axis: number; to: number; gate?: string; along?: number; mode?: 'hipAir' | 'kneePressure' | 'kneeMedial' | 'kneeLateral' };
type Bone = { node: T.Bone; rest: T.Quaternion; inverse: T.Quaternion; delta: T.Quaternion };
const projected = new WeakMap<T.BufferGeometry, number[]>();

// Couple the last few degrees of flexion to the thigh's alignment with
// the pelvis. This keeps a high knee lift out of the heel-to-seat response.
function kneePressure(get: (name: string) => Bone, thigh: Bone, mode: Driver['mode']) {
  const side = thigh.node.name === 'LeftUpLeg' ? 'Left' : 'Right';
  const hip = get('Hips'), knee = get(side + 'Leg'), ankle = get(side + 'Foot');
  const d = new T.Vector3(), e = new T.Vector3(), p = new T.Vector3(), x = new T.Vector3();
  const sign = (side === 'Left') === (mode === 'kneeMedial') ? 1 : -1;
  return () => {
    p.setFromMatrixPosition(knee.node.matrixWorld);
    d.setFromMatrixPosition(thigh.node.matrixWorld).sub(p).normalize();
    e.setFromMatrixPosition(ankle.node.matrixWorld).sub(p).normalize();
    const fold = d.dot(e);
    if (fold <= .884) return 0;
    const down = d.dot(p.set(0, 1, 0).applyQuaternion(hip.delta));
    if (mode === 'kneePressure') {
      return T.MathUtils.smoothstep(fold, .903, .938) * T.MathUtils.smoothstep(down, .11, .90);
    }
    if (down <= .41) return 0;
    // The bisector is dimensionless. Read bind-space lateral axes from the
    // same pose as the compressed knee, including any rotation of the actor.
    const gain = T.MathUtils.smoothstep(fold, .884, .927) * T.MathUtils.smoothstep(down, .41, .95);
    x.set(1, 0, 0).applyQuaternion(hip.delta);
    x.addScaledVector(p.set(1, 0, 0).applyQuaternion(thigh.delta), .26);
    x.addScaledVector(p.set(1, 0, 0).applyQuaternion(knee.delta), -.13);
    const z = d.sub(e);
    if (z.lengthSq() < 1e-14) return 0;
    return gain * T.MathUtils.smoothstep(sign * z.normalize().dot(x), 0, .42);
  };
}

// Lift, flexion and torso lean must coincide. Read the final leg positions,
// including support-foot and knee corrections. Both sides use MotionFit's
// left femur calibration to make the lift independent of the scene scale.
function foldedHip(get: (name: string) => Bone, joint: Bone, mm: number) {
  const left = joint.node.name === 'LeftUpLeg';
  const side = left ? 'Left' : 'Right';
  const pelvis = get('Hips'), spine = get('Spine2'), root = get('CC_Base_BoneRoot');
  const thigh = get('LeftUpLeg'), shin = get('LeftLeg');
  const knee = get(side + 'Leg'), foot = get(side + 'Foot'), other = get(left ? 'RightFoot' : 'LeftFoot');
  const scratch = new T.Vector3(), u = new T.Vector3(), v = new T.Vector3(), w = new T.Vector3();
  const delta = (out: T.Vector3, a: Bone, b: Bone) =>
    out.setFromMatrixPosition(b.node.matrixWorld).sub(scratch.setFromMatrixPosition(a.node.matrixWorld));
  return () => {
    const size = delta(w, thigh, shin).length();
    if (size < 1e-8) return 0;
    const height = delta(v, other, foot).dot(u.set(0, 1, 0).applyQuaternion(root.delta)) * mm / size;
    if (height <= 285) return 0;
    const d = delta(v, joint, knee).normalize();
    const fold = d.dot(delta(w, knee, foot).normalize());
    if (fold >= .18) return 0;
    const up = delta(u, pelvis, spine).normalize();
    const lean = up.dot(w.set(left ? .4 : -.4, -1, 0).applyQuaternion(pelvis.delta));
    return T.MathUtils.smoothstep(height, 285, 470) * T.MathUtils.smoothstep(-fold, -.18, .33)
      * T.MathUtils.smoothstep(.36 + d.dot(up) + lean, 0, .21);
  };
}


// Each glTF primitive has the same target table. Elbow targets on a face,
// for instance, would otherwise fill entire layers of a floating point texture.
function compact(mesh: T.Mesh) {
  const dict = mesh.morphTargetDictionary, values = mesh.morphTargetInfluences;
  if (!dict || !values) return;
  const attr = mesh.geometry.morphAttributes;
  let indices = projected.get(mesh.geometry);
  if (!indices) {
    indices = [];
    const arrays = Object.values(attr);
    for (let i = 0; i < values.length; i++) {
      if (arrays.some(list => {
        const a = list?.[i];
        if (!a) return false;
        if (a instanceof T.InterleavedBufferAttribute) return true;
        for (let k = 0; k < a.array.length; k++) if (a.array[k] !== 0) return true;
        return false;
      })) indices.push(i);
    }
    for (const list of arrays) {
      if (list?.length) list.splice(0, list.length, ...indices.map(i => list[i]));
    }
    if (!indices.length) mesh.geometry.morphAttributes = {};
    projected.set(mesh.geometry, indices);
  }
  if (values.length === indices.length) return;
  const byIndex: string[] = [];
  for (const [key, i] of Object.entries(dict)) byIndex[i] = key;
  mesh.morphTargetDictionary = Object.fromEntries(indices.map((index, i) => [byIndex[index], i]));
  mesh.morphTargetInfluences = indices.map(index => values[index]);
}

const twist = (q: T.Quaternion, axis: T.Vector3) => {
  const dot = q.x * axis.x + q.y * axis.y + q.z * axis.z;
  return 2 * Math.atan2(q.w < 0 ? -dot : dot, Math.abs(q.w));
};

/** Match Afterglow.Core SegmentPose. All calculations are relative to the bind axes.
 * No state from the previous animation frame is needed when seeking or cloning. */
export function installSegmentPose(root: T.Object3D, config: Channels) {
  const bones = new Map<string, Bone>();
  const skeletons = new Set<T.Skeleton>();
  const meshes: T.Mesh[] = [];
  let drivers: Driver[] = [];
  root.traverse(node => {
    if (node instanceof T.Bone) {
      const rest = node.getWorldQuaternion(new T.Quaternion());
      bones.set(node.name, { node, rest, inverse: rest.clone().invert(), delta: new T.Quaternion() });
    }
    if (node instanceof T.SkinnedMesh) skeletons.add(node.skeleton);
    const loaded = node.userData.afterglow_pose_response;
    if (loaded) {
      drivers = typeof loaded === 'string' ? JSON.parse(loaded) : loaded;
      node.traverse(child => {
        if (child instanceof T.Mesh) { compact(child); meshes.push(child); }
      });
    }
  });
  const bone = (name: string) => {
    const item = bones.get(name);
    if (!item) throw new Error('Missing CC4 pose node ' + name);
    return item;
  };
  const axis = (a: Bone, b: Bone) => new T.Vector3().setFromMatrixPosition(b.node.matrixWorld)
    .sub(new T.Vector3().setFromMatrixPosition(a.node.matrixWorld)).normalize();
  const pivot = (name: string, parent: Bone) => {
    const helper = bone(name);
    const offset = new T.Vector3().setFromMatrixPosition(helper.node.matrixWorld)
      .applyMatrix4(parent.node.matrixWorld.clone().invert());
    return { helper, parent, offset };
  };
  type Pivot = ReturnType<typeof pivot>;
  const pos = new T.Vector3(), scale = new T.Vector3(), q = new T.Quaternion(), r = new T.Quaternion();
  const place = (p: Pivot, delta: T.Quaternion) => {
    const m = p.helper.node.matrixWorld;
    scale.setFromMatrixScale(m);
    pos.copy(p.offset).applyMatrix4(p.parent.node.matrixWorld);
    m.compose(pos, r.copy(delta).multiply(p.helper.rest).normalize(), scale);
  };
  const relative = (child: Bone, parent: Bone, out = q) => out.copy(parent.delta).invert().multiply(child.delta).normalize();
  const segment = (a: Bone, b: Bone, part: string, prefix: string) => ({
    start: a, end: b, axis: axis(a, b), weights: config[part],
    pivots: [pivot(prefix + part + 'Twist01', a), pivot(prefix + part + 'Twist02', a)]
  });
  const move = (s: ReturnType<typeof segment>, roll: number, distal: number, turn: number, pole: number[], offset: number) => {
    for (let i = 0; i < 2; i++) {
      const angle = (s.weights[0][i] - 1) * roll + s.weights[1][i] * distal + pole[offset + i] * turn;
      place(s.pivots[i], q.setFromAxisAngle(s.axis, angle).premultiply(s.start.delta));
    }
  };
  const sides = ['Left', 'Right'].map((side, index) => {
    const prefix = 'CC_Base_' + side[0] + '_';
    const hand = bone(side + 'Hand'), foot = bone(side + 'Foot'), toe = bone(side + 'ToeBase');
    const finger = ['Index', 'Middle', 'Ring', 'Pinky', 'Thumb'].flatMap(name => [1, 2, 3].map(i => {
      const key = side + 'Hand' + name + i;
      return pivot(key, bone(bone(key).node.parent!.name));
    }));
    const chains = [0, 1].map(knee => {
      const first = bone(side + (knee ? 'UpLeg' : 'Arm')), second = bone(side + (knee ? 'Leg' : 'ForeArm'));
      const upper = segment(first, second, knee ? 'Thigh' : 'Upperarm', prefix);
      const lower = segment(second, knee ? foot : hand, knee ? 'Calf' : 'Forearm', prefix);
      const face = new T.Vector3(0, 0, knee ? -1 : 1);
      return { first, second, upper, lower, face, cross: lower.axis.clone().cross(face), pole: config.bendPlane[knee],
        center: pivot(prefix + (knee ? 'Knee' : 'Elbow') + 'ShareBone', second), base: bone(knee ? 'Hips' : side + 'Shoulder') };
    });
    const reach = makeShoulderContact(config, index ? -1 : 1, bone);
    const limits = config.GripTravel?.[0];
    const travel = makeFingerTravel(limits);
    const middle = makeFingertipContact(config[side + 'MiddlePad']);
    return { hand, finger, chains, foot, toe, reach, travel, limits, middle, pads: makeFingertipContact(config[side + 'Pad']), share: pivot(prefix + 'ToeBaseShareBone', foot), sign: index ? -1 : 1 };
  });
  const responses = drivers.map(key => {
    const joint = bone(key.joint), gate = key.gate ? bone(key.gate) : undefined;
    const slots = meshes.flatMap(mesh => {
      const i = mesh.morphTargetDictionary?.[key.shape];
      return i === undefined ? [] : [{ values: mesh.morphTargetInfluences!, i }];
    });
    const coupled = key.mode === 'hipAir' ? foldedHip(bone, joint, config.MotionFit[0][1])
      : key.mode ? kneePressure(bone, joint, key.mode) : undefined;
    return { key, joint, parent: bone(joint.node.parent!.name), gate, base: gate && bone(gate.node.parent!.name), slots, coupled };
  });
  const dir = new T.Vector3(), bend = new T.Quaternion(), half = new T.Quaternion();
  const identity = new T.Quaternion();
  const grip = Array.isArray(config.Thumb) ? makeGripFilter(config.Thumb, config.Grip?.[0]) : undefined;
  const digits = Array.from({ length: 15 }, () => new T.Vector3());
  const motionFit = makeMotionFit(config, bone);
  const values = Array.from(bones.values());
  const component = (joint: Bone, parent: Bone, src: number, to: number) =>
    dir.set(0, 0, 0).setComponent(src, 1).applyQuaternion(relative(joint, parent)).getComponent(to);
  const apply = () => {
    // A mesh may have several skins. Recover the raw FK finger matrices from
    // live local transforms before each upload, including repeated paused draws.
    if (motionFit) motionFit.restore();
    else for (const side of sides) {
      if (side.reach) side.chains[0].base.node.updateWorldMatrix(false, true);
      else if (grip) side.hand.node.updateWorldMatrix(false, true);
    }
    for (const b of values) {
      b.node.matrixWorld.decompose(pos, b.delta, scale);
      b.delta.multiply(b.inverse).normalize();
    }
    motionFit?.stance();
    for (const side of sides) {
      side.reach?.();
      motionFit?.wrist(side.sign);
    }
    motionFit?.clearance();
    for (const side of sides) {
      for (const chain of side.chains) {
        const { first, second, upper, lower, face, cross, pole, center, base } = chain;
        relative(second, first, bend);
        dir.copy(lower.axis).applyQuaternion(bend);
        const t = T.MathUtils.clamp((1 - dir.dot(lower.axis)) / .24, 0, 1);
        const turn = Math.atan2(dir.dot(cross), Math.max(dir.dot(face), .12) + .03) * t * t * (3 - 2 * t);
        const roll = twist(bend, lower.axis);
        move(upper, twist(relative(first, base), upper.axis), twist(bend, upper.axis), turn, pole, 0);
        move(lower, roll, twist(relative(lower.end, second), lower.axis), turn, pole, 2);
        bend.multiply(q.setFromAxisAngle(lower.axis, -roll)).normalize();
        half.slerpQuaternions(identity, bend, .5).premultiply(first.delta);
        place(center, half.multiply(q.setFromAxisAngle(lower.axis, turn * pole[4] + roll * pole[5])));
      }
      place(side.share, q.slerpQuaternions(side.foot.delta, side.toe.delta, .5));
      if (grip) {
        for (let i = 0; i < digits.length; i++) {
          const p = side.finger[i];
          relative(p.helper, p.parent);
          digits[i].set(q.x, q.y * side.sign, q.z * side.sign).multiplyScalar(q.w < 0 ? -1 : 1);
        }
        grip(digits);
        const imported = motionFit?.grip(digits);
        side.pads?.(digits);
        if (imported && side.travel) {
          side.travel(digits);
          // The thumb may oppose two fingertips at once. Recheck the first
          // after the second pushes it back across a nearly closed grip.
          for (let pass = 0; pass < (side.limits[13] ? 2 : 1); pass++) {
            side.middle?.(digits, side.limits[11], 3);
            side.pads?.(digits, side.limits[9]);
          }
        }
        for (let i = 0; i < digits.length; i++) {
          const v = digits[i], p = side.finger[i];
          q.set(v.x, v.y * side.sign, v.z * side.sign, Math.sqrt(Math.max(.0001, 1 - v.lengthSq()))).normalize();
          p.helper.delta.multiplyQuaternions(p.parent.delta, q);
          place(p, p.helper.delta);
        }
      }
    }
    motionFit?.snapshot();
    for (const { key, joint, parent, gate, base, slots, coupled } of responses) {
      if (coupled) {
        const x = coupled();
        for (const slot of slots) slot.values[slot.i] = x;
        continue;
      }
      let x = component(joint, parent, key.axis, key.to);
      if (key.to === key.axis) x = .5 * (1 - x);
      if (gate && base) x *= (.5 * (1 - component(gate, base, key.along!, key.along!))) ** 2;
      for (const slot of slots) slot.values[slot.i] = T.MathUtils.clamp(x, -1, 1);
    }
  };
  for (const skeleton of skeletons) {
    const update = skeleton.update.bind(skeleton);
    skeleton.update = () => { apply(); update(); };
    skeleton.userData = { ...skeleton.userData, afterglowCc4Helpers: 22 };
  }
}
