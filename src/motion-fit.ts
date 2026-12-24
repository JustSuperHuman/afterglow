import { MathUtils, Quaternion, Vector3 } from 'three';
import type { Bone } from 'three';
import { makeMotionBalance } from './motion-balance.ts';
import { hasMotionContact, rememberSkinnedJoint, rememberSkinnedOrientation } from './shoulder-contact.ts';

type Control = { node: Bone; delta: Quaternion; rest: Quaternion };
type Rules = Record<string, number[][]>;
const vec = () => new Vector3();
const ease = (x: number) => MathUtils.smoothstep(x,0,1);

/** Matched with Afterglow.Core MotionFit. Only the world matrices used for
 * skinning change. GlTF tracks and bone-local rotations stay untouched.
 */
export function makeMotionFit(config: Rules, get: (name: string) => Control) {
  if (!config.MotionFit) return;
  const [settings,wrist,offset] = config.MotionFit;
  const layers = [config.SwivelIn,config.SwivelHidden,config.SwivelOut];
  const little = config.LittleFinger?.[0];
  const valid = (v: number[], n: number) => v?.length === n && v.every(Number.isFinite);
  if (!valid(settings,2) || !valid(wrist,6) || !valid(offset,27) ||
      (little && (!valid(little,3) || little[1] <= little[0]))) throw new Error('Invalid motion calibration');
  const [bound,length] = settings;
  if (bound <= 0 || bound > 1 || length <= 0 || length > 1000 ||
      wrist.slice(0,4).some(x => x <= 0) || wrist[5] < 0 || wrist[5] >= 1)
    throw new Error('Invalid motion range');
  let width = 27;
  for (const layer of layers) {
    if (!layer?.length || layer.length > 128 || layer.some(row => !valid(row,width+1)))
      throw new Error('Invalid knee swivel field');
    width = layer.length;
  }
  if (width !== 1) throw new Error('Expected one knee angle');
  const balance = makeMotionBalance(config,get,length);
  const hips = get('Hips'), torso = get('Spine2');
  const side = ['Left','Right'].map((s,i) => ({
    thigh:get(s+'UpLeg'), shin:get(s+'Leg'), foot:get(s+'Foot'),
    upper:get(s+'Arm'), forearm:get(s+'ForeArm'), hand:get(s+'Hand'),
    fingers:['Index','Middle','Ring','Pinky','Thumb'].flatMap(d => [1,2,3].map(k => get(s+'Hand'+d+k))),
    hip:vec(), knee:vec(), ankle:vec(), sign:i ? -1 : 1
  }));
  const chestOrientation = new Quaternion();
  // Clavicle motion may move the upper arm after the first contact solve.
  const samples = [torso,...side.flatMap(s => [s.thigh,s.shin,s.foot,s.upper,s.forearm,s.hand,s.fingers[3]])]
    .map(({node}) => ({node, p:vec()}));
  const x = Array.from({length:9},vec);
  const input = new Float64Array(128), output = new Float64Array(128);
  const v=vec(), axis=vec(), scale=vec(), origin=vec(), shifted=vec();
  const inverse=new Quaternion(), q=new Quaternion(), actual=new Quaternion();
  function predict(i: number) {
    const sign=side[i].sign;
    let u=input, out=output;
    for (let j=0;j<9;j++) {
      const idx = j < 6 && i ? (j+3)%6 : j;
      v.copy(x[idx]).applyQuaternion(inverse);
      if (j >= 6) v.multiplyScalar(sign*.0039);
      v.x *= sign;
      for (let k=0;k<3;k++) u[j*3+k]=v.getComponent(k)-offset[j*3+k];
    }
    for (const layer of layers) {
      for (let j=0;j<layer.length;j++) {
        const row=layer[j];
        let sum=row[0];
        for (let k=1;k<row.length;k++) sum+=row[k]*u[k-1];
        out[j]=Math.tanh(sum);
      }
      const tmp=u; u=out; out=tmp;
    }
    return u[0]*bound*sign;
  }
  function turn(joint: Control, pivot: Vector3) {
    const m=joint.node.matrixWorld;
    shifted.setFromMatrixPosition(m).sub(pivot).applyQuaternion(q).add(pivot);
    joint.delta.premultiply(q).normalize();
    m.compose(shifted,actual.copy(joint.delta).multiply(joint.rest),scale.setFromMatrixScale(m));
  }
  function knees() {
    for (let i=0;i<2;i++) {
      const s=side[i];
      s.hip.setFromMatrixPosition(s.thigh.node.matrixWorld);
      s.knee.setFromMatrixPosition(s.shin.node.matrixWorld);
      s.ankle.setFromMatrixPosition(s.foot.node.matrixWorld);
      if (s.hip.distanceToSquared(s.knee)<1e-12 || s.knee.distanceToSquared(s.ankle)<1e-12) return;
      x[i*3].subVectors(s.knee,s.hip).normalize();
      x[i*3+1].subVectors(s.ankle,s.knee).normalize();
      x[i*3+2].set(0,0,1).applyQuaternion(s.thigh.delta);
    }
    const [l,r]=side;
    const mm=length/l.hip.distanceTo(l.knee);
    x[7].subVectors(l.knee,r.knee).multiplyScalar(mm);
    x[6].subVectors(l.hip,r.hip).multiplyScalar(.49*mm).addScaledVector(x[7],.51);
    x[8].subVectors(l.ankle,r.ankle).multiplyScalar(.35*mm).addScaledVector(x[7],.65);
    const gate=1-(1-ease((271-x[6].length())/143))*(1-ease((279-x[7].length())/143))*(1-ease((263-x[8].length())/143));
    if (gate <= 0) return;
    inverse.copy(hips.delta).invert();
    for (let i=0;i<2;i++) {
      const s=side[i];
      axis.subVectors(s.ankle,s.hip);
      if (axis.lengthSq()<1e-12) continue;
      const theta=gate*predict(i);
      if (Math.abs(theta)<=1e-7) continue;
      q.setFromAxisAngle(axis.normalize(),theta);
      turn(s.thigh,s.hip);
      turn(s.shin,s.hip);
    }
  }
  function wristFit(i: number) {
    const s=side[i], b=s.hand.delta;
    inverse.copy(b).invert().multiply(s.forearm.delta).normalize();
    v.set(s.sign,0,0).applyQuaternion(inverse);
    axis.set(0,-s.sign*v.z,s.sign*v.y);
    const r=axis.length();
    if (r<1e-7) return;
    const theta=Math.atan2(r,s.sign*v.x), factor=theta*(180/Math.PI)/r;
    const flex=-v.y*factor, spread=-v.z*factor-wrist[4]*flex;
    const radius=Math.hypot(flex/(flex>0?wrist[0]:wrist[1]),spread/(spread>0?wrist[2]:wrist[3]));
    const excess=radius-wrist[5], width=1-wrist[5];
    if (excess<=0) return;
    const angle=theta*(excess-width*Math.tanh(excess/width))/radius;
    q.setFromAxisAngle(axis.divideScalar(r).applyQuaternion(b),angle);
    turn(s.hand,origin.setFromMatrixPosition(s.hand.node.matrixWorld));
    for (const finger of s.fingers) finger.delta.premultiply(q).normalize();
  }
  return {
    restore() { hips.node.updateWorldMatrix(false,true); },
    stance() {
      if (hasMotionContact(torso.node)) { knees(); balance?.stance(); }
    },
    clearance() { if (hasMotionContact(torso.node)) balance?.clearance(); },
    snapshot() {
      // Reading a live Three bone with getWorldPosition can reconstruct FK
      // from the input tracks. Bend drivers need the final skinned pivots.
      rememberSkinnedOrientation(torso.node, chestOrientation.multiplyQuaternions(torso.delta,torso.rest).normalize());
      for (const { node,p } of samples)
        rememberSkinnedJoint(node,p.setFromMatrixPosition(node.matrixWorld));
    },
    wrist(sign: number) { if (hasMotionContact(torso.node)) wristFit(sign>0 ? 0 : 1); },
    grip(input: Vector3[]) {
      const imported=hasMotionContact(torso.node);
      if (little && imported)
        input[9].z+=little[2]*ease((-input[10].z-little[0])/(little[1]-little[0]))*ease((-input[9].z-.23)/.16);
      return imported;
    }
  };
}
