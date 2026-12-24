import { Quaternion, Vector3 } from 'three';
import type { Bone, Object3D } from 'three';

// Position queries in Three.js can rebuild FK matrices from the original keys.
// Use the same arm positions that were submitted to the skin for this frame.
const skinned = new WeakMap<Object3D, Vector3>();
const orientation = new WeakMap<Object3D, Quaternion>();
const motionTargets = new WeakSet<Object3D>();

/** Enable clearance on a motion receiver. Directly posed rigs retain their exact angles. */
export function setMotionContact(chest: Object3D | undefined, enabled: boolean) {
  if (!chest) return;
  if (enabled) motionTargets.add(chest); else motionTargets.delete(chest);
}
export function hasMotionContact(chest: Object3D) { return motionTargets.has(chest); }
export function rememberSkinnedJoint(node: Object3D, position: Vector3) { skinned.set(node, position); }
// Chest orientation must be sampled at the same time as the elbow and
// shoulder. A world transform query can restore the uncorrected torso.
export function rememberSkinnedOrientation(node: Object3D, q: Quaternion) { orientation.set(node,q); }
export function readSkinnedOrientation(node: Object3D, out: Quaternion) {
  const q=orientation.get(node);
  return q ? out.copy(q) : node.getWorldQuaternion(out);
}
export function readSkinnedJoint(node: Object3D, out: Vector3) {
  const position = skinned.get(node);
  return position ? out.copy(position) : node.getWorldPosition(out);
}

type Control = { node: Bone; delta: Quaternion; rest: Quaternion };
type Rules = Record<string, number[][]>;
const vec = () => new Vector3();
const quat = () => new Quaternion();

/** Preserve wrist targets while distributing shoulder clearance over the
 * clavicle and humerus. Operate on world matrices only, from a fresh FK pose.
 * The contact field is measured on the skinned model in thorax coordinates. */
export function makeShoulderContact(rules: Rules, sign: number, get: (name: string) => Control) {
  if (!rules.ShoulderSettings) return;
  const side = sign > 0 ? 'Left' : 'Right';
  const torso = get('Spine2'), shoulder = get(side + 'Shoulder'), arm = get(side + 'Arm');
  const fore = get(side + 'ForeArm'), hand = get(side + 'Hand');
  const rows = rules.ShoulderField, detail = rules.ShoulderDetail;
  const fixed = rules.ShoulderAnchors[sign > 0 ? 0 : 1];
  const settings = rules.ShoulderSettings[0];
  if (!rows?.length || !detail?.length || !fixed || !settings ||
      rows.some(row => row.length !== 9 || !row.every(Number.isFinite)) ||
      detail.some(row => row.length !== 15 || !row.every(Number.isFinite)) ||
      fixed.length !== 4 || !fixed.every(Number.isFinite) || settings.length !== 10 || !settings.every(Number.isFinite)) throw new Error('Invalid shoulder contact profile');
  const [smooth, bound, goal, clavicle, cost, passes, gradient, damping, soft, project] = settings;
  if (smooth <= 0 || bound <= 0 || clavicle <= 0 || cost <= 0 || damping <= 0 || soft <= 0 ||
      project <= 0 || !Number.isInteger(passes) || passes < 1 || passes > 24 || fixed[3] <= 0)
    throw new Error('Invalid shoulder calibration');

  const O = vec().fromArray(fixed), A = vec(), E = vec(), H = vec();
  const anchor = vec(), upper = vec(), lower = vec(), d = vec(), y = vec(), z = vec();
  const rawY = vec(), rawZ = vec(), pos = vec(), scale = vec(), origin = vec();
  const v = vec(), u = vec(), r = vec(), ac = vec(), au = vec(), c = vec(), axis = vec();
  const ca = vec(), ua = vec(), hc = vec(), hu = vec();
  const C = quat(), U = quat(), B = quat(), basis = quat(), inv = quat(), q = quat();
  const mirror = new Vector3(sign, 1, 1);
  const input = new Float64Array(13), derivative = new Float64Array(13);
  const fields = rows.map(a => ({ a, offset: vec(), normal: vec(), gap: 0 }));
  let toMm = 1;
  function read(joint: Control, out: Vector3) {
    return out.setFromMatrixPosition(joint.node.matrixWorld).sub(origin).applyQuaternion(inv)
      .multiply(mirror).multiplyScalar(toMm).add(O);
  }
  function write(joint: Control, change: Quaternion | null, p: Vector3) {
    const m = joint.node.matrixWorld;
    pos.copy(p).sub(O).multiply(mirror).multiplyScalar(1 / toMm).applyQuaternion(basis).add(origin);
    if (change) {
      q.set(change.x, change.y * sign, change.z * sign, change.w).premultiply(basis).multiply(inv);
      joint.delta.premultiply(q).normalize();
      m.compose(pos, q.copy(joint.delta).multiply(joint.rest), scale.setFromMatrixScale(m));
    } else m.setPosition(pos);
  }
  function measure() {
    let smallest = Infinity;
    for (const field of fields) {
      const { a, offset, normal } = field;
      offset.copy(d).multiplyScalar(a[0]).addScaledVector(y, a[1]).addScaledVector(z, a[2]);
      normal.addVectors(A, offset).sub(v.fromArray(a, 3));
      normal.y *= a[7]; normal.z *= a[8];
      const length = Math.max(.001, normal.length());
      field.gap = length - a[6];
      smallest = Math.min(smallest, field.gap);
      normal.y *= a[7]; normal.z *= a[8];
      normal.multiplyScalar(1 / length);
    }
    // The residual is bounded. A distant arm cannot make contact.
    if (smallest - smooth * Math.log(fields.length) > goal + bound) return Infinity;
    let sum = 0;
    c.set(0, 0, 0); ua.set(0, 0, 0);
    for (const { gap, offset, normal } of fields) {
      const w = Math.exp((smallest - gap) / smooth);
      sum += w;
      c.addScaledVector(normal, w);
      ua.addScaledVector(v.crossVectors(offset, normal), w);
    }
    ua.multiplyScalar(1 / sum);
    c.multiplyScalar(1 / sum);
    input[0] = (A.x - 181) / 65; input[1] = A.y / 65; input[2] = A.z / 65;
    d.toArray(input, 3);
    v.copy(y).multiplyScalar(.82).toArray(input, 6);
    v.copy(z).multiplyScalar(.82).toArray(input, 9);
    input[12] = sign * .22;
    derivative.fill(0);
    let value = 0;
    for (const row of detail) {
      let h = row[14];
      for (let i = 0; i < 13; i++) h += row[i+1] * input[i];
      h = Math.tanh(h);
      value += row[0] * h;
      const t = row[0] * (1 - h*h);
      for (let i = 0; i < 12; i++) derivative[i] += row[i+1] * t;
    }
    const slope = Math.tanh(value / bound), f = (1 - slope*slope) * gradient;
    c.addScaledVector(v.fromArray(derivative), f / 65);
    ca.crossVectors(v.subVectors(A, O), c);
    ua.addScaledVector(u.crossVectors(d, v.fromArray(derivative, 3)), f);
    ua.addScaledVector(u.crossVectors(y, v.fromArray(derivative, 6)), .82 * f);
    ua.addScaledVector(u.crossVectors(z, v.fromArray(derivative, 9)), .82 * f);
    return smallest - smooth * Math.log(sum) + slope * bound;
  }
  function turn(out: Quaternion, delta: Vector3, limit: number) {
    const m = delta.length();
    if (m > 1e-11) out.premultiply(q.setFromAxisAngle(v.copy(delta).multiplyScalar(1/m),
      limit * Math.tanh(m/limit))).normalize();
  }
  // The avatar's clavicle ends at the humeral pivot. Work in chest-space
  // azimuth and elevation to bound both the incoming pose and total travel
  // across all clearance and wrist iterations.
  const guide = rules.Girdle?.[0];
  if (guide && (guide.length !== 11 || !guide.every(Number.isFinite) ||
      Math.min(guide[8],guide[9],guide[10]) <= 0 ||
      guide[1] + Math.min(guide[5],0) - guide[0] - Math.max(guide[4],0) <= .066 + 2*guide[8] ||
      guide[3] - guide[2] + Math.min(0,guide[7]-guide[6]) <= .066 + 2*guide[8]))
    throw new Error('Invalid shoulder travel');
  const restAxis = vec(), trial = vec();
  let yawMin=0, yawMax=0, yawSoft=0, pitchMin=0, pitchMax=0, pitchSoft=0;
  function ease(t: number) {
    const s = Math.max(0,Math.min(1,t));
    return s*s*(3-2*s);
  }
  function limit(x: number, lo: number, hi: number, w: number) {
    if (x > hi-w) return hi-w + w*Math.tanh((x-hi+w)/w);
    if (x < lo+w) return lo+w + w*Math.tanh((x-lo-w)/w);
    return x;
  }
  function setArc(yaw: number, pitch: number) {
    const c = Math.cos(pitch);
    trial.set(Math.cos(yaw)*c, Math.sin(pitch), Math.sin(yaw)*c);
    C.setFromUnitVectors(restAxis,trial);
  }
  function prepareArc(g: number[]) {
    restAxis.copy(anchor).normalize();
    const raised = ease((d.y+.76)/1.51);
    const back = g[0]+g[4]*raised, front = g[1]+g[5]*ease((d.z+.25)/1.1);
    const down = g[2]+g[6]*ease((d.y+.44)/1.31), top = g[3]+g[7]*raised;
    const az = Math.atan2(restAxis.z,restAxis.x);
    const el = Math.atan2(restAxis.y,Math.hypot(restAxis.x,restAxis.z));
    const yaw = limit(az,back+.033,front-.033,g[8]);
    const pitch = limit(el,down+.033,top-.033,g[8]);
    yawMin=Math.max(back,yaw-g[9]); yawMax=Math.min(front,yaw+g[9]);
    pitchMin=Math.max(down,pitch-g[10]); pitchMax=Math.min(top,pitch+g[10]);
    yawSoft=Math.min(.046,.46*Math.min(yaw-yawMin,yawMax-yaw));
    pitchSoft=Math.min(.046,.46*Math.min(pitch-pitchMin,pitchMax-pitch));
    if (Math.max(Math.abs(yaw-az),Math.abs(pitch-el)) < 1e-10) return false;
    setArc(yaw,pitch);
    A.copy(anchor).applyQuaternion(C).add(O);
    E.copy(upper).add(A);
    return true;
  }
  function constrainArc() {
    trial.copy(anchor).applyQuaternion(C);
    const az = Math.atan2(trial.z,trial.x);
    const el = Math.atan2(trial.y,Math.hypot(trial.x,trial.z));
    setArc(limit(az,yawMin,yawMax,yawSoft),limit(el,pitchMin,pitchMax,pitchSoft));
  }
  // Let the forearm clear the anterior rib surface before recovering reach.
  // Changing both segments by one rotation preserves the incoming bend.
  const front = rules.Corridor?.[0];
  const carry = rules.Carry?.[0];
  if (front && ((front.length !== 5 && (front.length !== 6 || front[5]!==4)) ||
      !front.every(Number.isFinite) || front.slice(0,4).some(v=>v<=0)))
    throw new Error('Invalid forearm clearance');
  if (carry && (carry.length !== 5 || !carry.every(Number.isFinite) || carry.some(v=>v<0) ||
      carry[0]>1 || carry[2]>1 || carry[4]>1)) throw new Error('Invalid reach');
  const samples = [0,.235,.48,.70,.94];
  const arcs = new Float64Array(samples.length);
  function forwardArc(p: number[]) {
    const [reach,width,limit,gain,station,elastic] = p;
    const y = .55*E.y+.45*H.y, z = .55*E.z+.45*H.z;
    const on = elastic ?
        ease((y+612)/226)*ease((27-y)/171)*ease((166-H.x)/194)*ease((331-E.x)/182)
        *ease((E.z-station+85)/181)*ease((z-station+82)/152)*ease((A.y-H.y+8)/222)
        *ease((station+318-H.z)/202) :
        ease((y+572)/158)*ease((51-y)/137)*ease((215-H.x)/125)*ease((347-E.x)/117)
        *ease((E.z-station+20)/108)*ease((z-station+63)/103);
    if (on <= 0) return 0;
    let peak=0;
    for (let j=0; j<samples.length; j++) {
      const f=samples[j];
      const x=E.x+lower.x*f, y=E.y+lower.y*f, z=E.z+lower.z*f;
      const d=1-(x/width)**2;
      const radius=Math.sqrt(.5*(d+Math.sqrt(d*d+.0016)));
      const deficit=Math.max(0,station+(reach-.060*Math.max(-y-101,0))*radius-z);
      arcs[j] = elastic ? deficit*deficit*ease((A.y-y+18)/162)/((deficit+14)*Math.hypot(77,A.y-y))
          : deficit*deficit/((deficit+6)*Math.max(117,A.y-y));
      peak=Math.max(peak,arcs[j]);
    }
    let sum=0,travel=0;
    for (const angle of arcs) {
      const w=Math.exp((elastic?15:32)*(angle-peak));
      sum+=w; travel+=w*angle;
    }
    return -on*limit*Math.tanh(travel*gain/(sum*limit));
  }
  function solvePose() {
    if (guide) constrainArc();
    A.copy(anchor).applyQuaternion(C).add(O);
    E.copy(upper).applyQuaternion(U).add(A);
  }
  function constraint() {
    v.subVectors(H, E).normalize();
    hc.crossVectors(r.subVectors(A,O), v);
    hu.crossVectors(r.subVectors(E,A), v);
    return clavicle * hc.lengthSq() + hu.lengthSq();
  }

  const solve = () => {
    basis.copy(torso.delta); inv.copy(basis).invert();
    origin.setFromMatrixPosition(shoulder.node.matrixWorld);
    const len = v.setFromMatrixPosition(arm.node.matrixWorld).distanceTo(r.setFromMatrixPosition(fore.node.matrixWorld));
    if (len <= 1e-8) return;
    toMm = fixed[3] / len;
    read(arm, A); read(fore, E); read(hand, H);
    anchor.subVectors(A, O); upper.subVectors(E, A); lower.subVectors(H, E);
    d.copy(upper).normalize();
    q.copy(inv).multiply(arm.delta);
    rawY.set(0, 1, 0).applyQuaternion(q).multiply(mirror);
    rawZ.set(0, 0, 1).applyQuaternion(q).multiply(mirror);
    y.copy(rawY); z.copy(rawZ);
    C.identity(); U.identity();
    const swing = front ? forwardArc(front) : 0;
    const adjusted = guide && prepareArc(guide);
    if (swing) {
      U.setFromAxisAngle(axis.set(1,0,0),swing);
      H.sub(O).sub(anchor).applyQuaternion(U).add(anchor).add(O);
      E.copy(upper).applyQuaternion(U).add(A);
      d.applyQuaternion(U); y.applyQuaternion(U); z.applyQuaternion(U);
    }
    let proj2=project*project, reach=1;
    if (carry) {
      // Carry the original gesture around the bounded clavicle pivot.
      // This avoids selecting an arbitrary elbow pole close to lockout.
      const base=v.copy(H).sub(O).sub(anchor);
      const distance=base.length();
      const parallel=axis.copy(base).normalize();
      const offset=u.copy(A).sub(O).sub(anchor);
      offset.addScaledVector(parallel,-parallel.dot(offset));
      const tilt=ease((distance-205)/259);
      const direction=r.copy(base).addScaledVector(offset,-tilt*tilt*carry[0]).normalize();
      q.setFromUnitVectors(parallel,direction);
      U.premultiply(q);
      const cosine=upper.dot(lower)/(upper.length()*lower.length());
      const extended=ease((cosine-.41)/.54), folded=ease((.05-cosine)/.73);
      H.lerp(base.applyQuaternion(q).add(A),carry[2]+(1-carry[2])*extended);
      E.copy(upper).applyQuaternion(U).add(A);
      d.copy(upper).normalize().applyQuaternion(U);
      y.copy(rawY).applyQuaternion(U); z.copy(rawZ).applyQuaternion(U);
      proj2+=(carry[1]*extended)**2+(carry[3]*folded)**2;
      reach-=carry[4]*folded;
    }
    const forearm = lower.length();
    for (let pass = 0; pass < passes; pass++) {
      const gap = measure();
      if (pass === 0 && gap >= goal && !adjusted && !swing) return;
      if (gap < goal) {
        const depth = goal - gap;
        const denom = constraint() + cost*cost;
        const bias = (ca.dot(hc) * clavicle + ua.dot(hu)) / denom;
        ac.copy(ca).addScaledVector(hc, -bias).multiplyScalar(clavicle);
        au.copy(ua).addScaledVector(hu, -bias);
        const gain = depth*depth / ((depth + damping) * (ca.dot(ac) + ua.dot(au) + soft*soft));
        turn(C, ac.multiplyScalar(gain), .108);
        turn(U, au.multiplyScalar(gain), .078);
        solvePose();
      } else if (guide) solvePose();
      // Restore the wrist-length constraint even when the elbow is straight.
      for (let k = 0; k < (pass === passes-1 ? 2 : 1); k++) {
        const error = H.distanceTo(E) - forearm;
        const gain = error / (constraint() + proj2);
        turn(C, hc.multiplyScalar(clavicle * gain), .09);
        turn(U, hu.multiplyScalar(gain), .09);
        solvePose();
      }
      d.copy(upper).normalize().applyQuaternion(U);
      y.copy(rawY).applyQuaternion(U); z.copy(rawZ).applyQuaternion(U);
    }
    if (A.distanceTo(v.addVectors(anchor,O)) + E.distanceTo(v.add(upper)) <= .00002) return;
    const f = u.copy(lower).normalize().applyQuaternion(U);
    const aim = r.subVectors(H, E).normalize();
    if (reach < 1) aim.lerp(f,1-reach).normalize();
    const along = axis.crossVectors(f, aim).dot(d);
    const across = f.dot(aim) - f.dot(d) * aim.dot(d);
    const spin = .32 * Math.tanh(Math.atan2(along, Math.max(.065, across + .073)) / .32);
    q.setFromAxisAngle(d, spin);
    U.premultiply(q); f.applyQuaternion(q);
    B.setFromUnitVectors(f, aim).multiply(U).normalize();
    H.copy(lower).applyQuaternion(B).add(E);
    write(shoulder, C, O); write(arm, U, A); write(fore, B, E); write(hand, null, H);
  };
  const snapshot = [arm, fore, hand].map(({ node }) => ({ node, position: vec() }));
  return () => {
    if (motionTargets.has(torso.node)) solve();
    for (const { node, position } of snapshot) {
      position.setFromMatrixPosition(node.matrixWorld);
      skinned.set(node, position);
    }
  };
}
