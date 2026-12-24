import { MathUtils, Quaternion, Vector3 } from 'three';
import type { Bone } from 'three';
type Joint = { node: Bone; delta: Quaternion; rest: Quaternion };
type Config = Record<string,number[][]>;
const vec = () => new Vector3();
const ease = (x: number) => MathUtils.smoothstep(x,0,1);
const position = (out: Vector3,bone: Joint) => out.setFromMatrixPosition(bone.node.matrixWorld);

/** Local corrections in mirrored joint coordinates. The torso controller
 * uses degrees, while the shoulder model stores output in radians. The
 * compact kernel and its first two derivatives vanish at the boundary. */
function readLocalSupport(raw:number[][] | undefined, width:30|51) {
  if (!raw) return;
  const metric=raw[0];
  if (!metric || metric.length!==width || metric.some(v=>!Number.isFinite(v) || v<0) ||
      raw.length<3 || raw.length>8193) throw new Error('Invalid adjustment basis');
  const sets:{cap:number;rows:number[][]}[]=[];
  for (let j=1;j<raw.length;) {
    const header=raw[j++], [n,cap]=header;
    if (header.length!==2 || !Number.isInteger(n) || n<1 || n>raw.length-j ||
        !Number.isFinite(cap) || cap<=0 || cap>1) throw new Error('Invalid local contact control');
    const rows=raw.slice(j,j+n);
    if (rows.some(r=>r.length!==width+5 || !r.every(Number.isFinite) || r[4]<=0 ||
        Math.max(Math.abs(r[0]),Math.abs(r[1]),Math.abs(r[2]),Math.abs(r[3]))>5))
      throw new Error('Invalid local contact shape');
    j+=n;
    sets.push({cap,rows});
  }
  const x=new Float64Array(width), tmp=new Float64Array(4), v=vec();
  const scale=width===30 ? 180/Math.PI : 1;
  return (axes:Vector3[],inverse:Quaternion,sign:number,y:Float64Array) => {
    for (let i=0;i<width;i+=3) {
      v.copy(axes[i/3]).applyQuaternion(inverse);
      x[i]=sign*v.x*metric[i];
      x[i+1]=v.y*metric[i+1]; x[i+2]=v.z*metric[i+2];
    }
    for (const {cap,rows} of sets) {
      tmp.fill(0);
      for (const r of rows) {
        const width2=r[4]*r[4];
        let d=0;
        for (let j=0;j<width && d<width2;j+=3) {
          const a=x[j]-r[j+5], b=x[j+1]-r[j+6], c=x[j+2]-r[j+7];
          d+=a*a+b*b+c*c;
        }
        if (d>=width2) continue;
        const u=Math.sqrt(d)/r[4], w=(1-u)*(1-u);
        const k=w*w*(1+4*u);
        for (let i=0;i<4;i++) tmp[i]+=k*r[i];
      }
      for (let i=0;i<4;i++) y[i]+=scale*cap*Math.tanh(tmp[i]/cap);
    }
  };
}

/** Match ContactField on native. Variables carry no animation history. */
// One smooth field for both legs. Support is local, so an unrelated pose
// outside every kernel gets its original ankle, knee and foot orientation.
function readStepSupport(raw?: number[][]) {
  if (!raw) return;
  const [metric,limit,...rows]=raw;
  if (!metric || metric.length!==39 || !metric.every(v=>Number.isFinite(v)&&v>=0) ||
      !limit || limit.length!==5 || !limit.every((v,i)=>Number.isFinite(v)&&v>0&&v<=(i<3?300:1)) ||
      !rows.length || rows.length>4096 ||
      rows.some(r=>r.length!==45 || r[5]<=0 || !r.every(Number.isFinite))) throw new Error('Invalid stride correction field');
  const v=new Vector3(), features=new Float64Array(39);
  function evaluate(x:Vector3[], inverse:Quaternion, sign:number, out:Float64Array) {
    for (let i=0;i<39;i+=3) {
      v.copy(x[i/3]).applyQuaternion(inverse);
      features[i]=v.x*sign*metric[i];
      features[i+1]=v.y*metric[i+1];
      features[i+2]=v.z*metric[i+2];
    }
    out.fill(0);
    for (const row of rows) {
      const w=row[5], w2=w*w;
      let d=0;
      for (let i=0;i<39 && d<w2;i+=3) {
        const a=features[i]-row[i+6], b=features[i+1]-row[i+7], c=features[i+2]-row[i+8];
        d+=a*a+b*b+c*c;
      }
      if (d>=w2) continue;
      const u=Math.sqrt(d)/w, k=(1-u)*(1-u);
      const weight=k*k*(1+4*u);
      for (let i=0;i<5;i++) out[i]+=weight*row[i];
    }
    for (let i=0;i<5;i++) out[i]=limit[i]*Math.tanh(out[i]);
  }
  return evaluate;
}

function readField(config: Config, name: string, width: number, size: number, bound: number, count=0) {
  const p=config[name+'Shape'];
  if (!p) return;
  const [mean,limit,quiet,release]=p;
  const valid=(a: number[],n: number) => a?.length===n && a.every(Number.isFinite);
  if (p.length!==4 || !valid(mean,width) || !valid(limit,size) || !valid(quiet,1) ||
      !valid(release,count) || limit.some(t=>t<=0 || t>bound) || quiet[0]<0 || quiet[0]>bound ||
      release.some(t=>Math.abs(t)>1)) throw new Error('Invalid calibration for '+name);
  const layers=['In','Hidden','Out'].map(k=>config[name+k]);
  for (const layer of layers) {
    if (!layer?.length || layer.length>128 || layer.some(row=>!valid(row,width+1)))
      throw new Error('Invalid motion layer for '+name);
    width=layer.length;
  }
  if (width!==size) throw new Error('Invalid motion output for '+name);
  const a=new Float64Array(128), b=new Float64Array(128), d=vec();
  function evaluate(x: Vector3[], inverse: Quaternion, sign: number, y: Float64Array) {
    let u=a,v=b;
    for (let j=0;j<mean.length;j+=3) {
      d.copy(x[j/3]).applyQuaternion(inverse);
      u[j]=d.x*sign-mean[j];
      u[j+1]=d.y-mean[j+1];
      u[j+2]=d.z-mean[j+2];
    }
    for (const layer of layers) {
      for (let i=0;i<layer.length;i++) {
        const row=layer[i];
        let h=row[0];
        for (let k=1;k<row.length;k++) h+=row[k]*u[k-1];
        v[i]=Math.tanh(h);
      }
      const tmp=u;u=v;v=tmp;
    }
    for (let i=0;i<limit.length;i++) y[i]=u[i]*limit[i];
  }
  return {evaluate,quiet:quiet[0],release};
}

/** Pose corrections use world transforms only. The next upload starts from
 * the untouched FK tracks, including when a paused frame is drawn twice. */
export function makeMotionBalance(config: Config,get: (name: string)=>Joint, length: number) {
  const footing=readField(config,'Footing',36,3,1);
  const posture=readField(config,'Posture',30,4,90,3);
  const path=readField(config,'ArmPath',51,4,1,config.ArmPathShape?.[3]?.length===3 ? 3 : 0);
  const adjust=readLocalSupport(config.ArmPathLocal,51);
  const plane=readLocalSupport(config.ArmPlane,51);
  const relief=new Float64Array(4), spin=new Quaternion();
  const tuck=readLocalSupport(config.PostureLocal,30);
  const stepSupport=readStepSupport(config.StepCrossing);
  const swing=config.LegSwing;
  if (swing) {
    const dimensions=[4,5,5,5,5,5,5,1];
    if ((swing.length!==5 && swing.length!==8) ||
        swing.some((a,i)=>a.length!==dimensions[i] || a.some(v=>!Number.isFinite(v) || Math.abs(v)>360 ||
          ((i===0 || i===5) && v<=0)))) throw new Error('Invalid airborne leg control');
  }
  const nape=config.NeckExtension?.[0];
  if (config.NeckExtension && (!nape || nape.length!==3 || !nape.every(Number.isFinite) ||
      nape[0]<0 || nape[0]>90 || nape[1]<=0 || nape[1]>45 || nape[2]<0 || nape[2]>90))
    throw new Error('Invalid head extension limits');
  if (path && path.release.some(size=>size<=0)) throw new Error('Invalid overhead clearance');
  if (!footing && !posture && !path) return;
  const hips=get('Hips'), spine=get('Spine'), lumbar=get('Spine1'), chest=get('Spine2');
  const neck=get('Neck'),head=get('Head');
  function branch(start: Joint, ...stop: Joint[]) {
    const list=[start];
    for (let i=0;i<list.length;i++) {
      for (const child of list[i].node.children) {
        if ((child as Bone).isBone && !stop.some(b=>b.node===child)) list.push(get(child.name));
      }
    }
    return list;
  }
  const side=['Left','Right'].map((s,i)=>{
    const upper=get(s+'Arm'), fore=get(s+'ForeArm'), wrist=get(s+'Hand'), foot=get(s+'Foot');
    return {upper,fore,wrist,foot,collar:get(s+'Shoulder'),thigh:get(s+'UpLeg'),shin:get(s+'Leg'),toe:get(s+'ToeBase'),
      shoe:branch(foot),legTree:swing ? branch(get(s+'UpLeg')) : [],sleeve:branch(upper,wrist),palm:branch(wrist),sign:i?-1:1, y:new Float64Array(4), path:new Float64Array(5),
      hip:vec(), knee:vec(), ankle:vec(), h1:vec(), k1:vec(), A:vec(), E:vec(), H:vec(), P:vec()};
  });
  const pelvis=branch(get('CC_Base_Pelvis')), tree=branch(spine);
  const trunk=branch(chest,neck,side[0].upper,side[1].upper),cervical=branch(neck);
  const headTree=nape?branch(head):[];
  const actual=new Quaternion(), inverse=new Quaternion(), identity=new Quaternion(), q=new Quaternion(), r=new Quaternion();
  const scale=vec(),point=vec(), zero=vec(), up=vec().set(0,1,0);
  const x=Array.from({length:17},vec);
  const t=Array.from({length:16},vec);
  function place(b: Joint, turn: Quaternion, p: Vector3) {
    const m=b.node.matrixWorld;
    b.delta.premultiply(turn).normalize();
    m.compose(p,actual.copy(b.delta).multiply(b.rest),scale.setFromMatrixScale(m));
  }
  function shift(items: Joint[], turn: Quaternion, origin: Vector3, newOrigin: Vector3) {
    for (const b of items) {
      position(point,b).sub(origin).applyQuaternion(turn).add(newOrigin);
      place(b,turn,point);
    }
  }
  // The rear rim on this scalp follows both neck and head skinning.
  // Limit extension about the head pivot, including simultaneous tilt.
  function extendHead() {
    if (!nape) return;
    const [onset,band,tilt]=nape;
    const relative=inverse.copy(neck.delta).invert().multiply(head.delta);
    const a=t[0].set(0,0,1).applyQuaternion(relative).y;
    const b=t[0].set(0,1,0).applyQuaternion(relative).y;
    const c=t[0].set(1,0,0).applyQuaternion(relative).y;
    const d=(MathUtils.radToDeg(Math.atan2(a,b))+tilt*c*c-onset)/band;
    if (d<=0) return;
    const angle=MathUtils.degToRad(band*d*(1-1/Math.sqrt(1+d*d)));
    const pivot=position(t[1],head);
    q.setFromAxisAngle(t[0].set(1,0,0).applyQuaternion(head.delta).normalize(),angle);
    shift(headTree,q,pivot,pivot);
  }
  function restoreLengths(theta: number,mm: number) {
    if (Math.abs(theta)<=1e-6) return;
    const [axis,root,h,k,f,b,c,pole,dir]=t;
    position(root,hips);
    axis.set(0,1,0).applyQuaternion(hips.delta);
    let damper=1;
    for (const s of side) {
      h.subVectors(s.hip,root).multiplyScalar(mm);
      k.subVectors(s.knee,root).multiplyScalar(mm);
      f.subVectors(s.ankle,root).multiplyScalar(mm);
      b.crossVectors(axis,h);c.crossVectors(b,axis);
      const rise=2*((1-Math.cos(theta))*f.dot(c)-Math.sin(theta)*f.dot(b));
      const span=h.distanceTo(k)+k.distanceTo(f);
      const slack=span*span-f.distanceToSquared(h);
      const v=rise>0 ? rise/Math.max(.00002,.83*slack) : rise/Math.max(.001,46*span);
      damper+=v**4;
    }
    theta/=Math.sqrt(Math.sqrt(damper));
    if (Math.abs(theta)<1e-7) return;
    q.setFromAxisAngle(axis,theta);
    for (const s of side) {
      s.h1.subVectors(s.hip,root).applyQuaternion(q).add(root);
      dir.subVectors(s.ankle,s.h1);
      const d=dir.length();
      if (d<1e-7) return;
      dir.divideScalar(d);
      pole.subVectors(s.knee,s.hip);
      pole.addScaledVector(dir,-pole.dot(dir));
      if (pole.lengthSq()<1e-14) return;
      const a=s.hip.distanceToSquared(s.knee), b=s.knee.distanceToSquared(s.ankle);
      const h=(a+d*d-b)/(2*d);
      if (h*h>a+1e-6) return;
      s.k1.copy(s.h1).addScaledVector(dir,h).addScaledVector(pole.normalize(),Math.sqrt(Math.max(0,a-h*h)));
    }
    place(hips,q,root);
    shift(pelvis,q,root,root);
    position(dir,spine).sub(root);
    c.copy(dir).applyQuaternion(q).sub(dir);
    for (const b of tree) b.node.matrixWorld.setPosition(position(point,b).add(c));
    for (const s of side) {
      r.setFromUnitVectors(h.subVectors(s.knee,s.hip).normalize(),k.subVectors(s.k1,s.h1).normalize());
      place(s.thigh,r,s.h1);
      r.setFromUnitVectors(h.subVectors(s.ankle,s.knee).normalize(),k.subVectors(s.ankle,s.k1).normalize());
      place(s.shin,r,s.k1);
    }
  }
  function stride() {
    if (!footing) return;
    for (let i=0;i<2;i++) {
      const s=side[i];
      position(s.hip,s.thigh);position(s.knee,s.shin);position(s.ankle,s.foot);
      if (s.hip.distanceToSquared(s.knee)<1e-12 || s.knee.distanceToSquared(s.ankle)<1e-12) return;
      x[3*i].subVectors(s.knee,s.hip).normalize();
      x[3*i+1].subVectors(s.ankle,s.knee).normalize();
      x[3*i+2].set(0,0,1).applyQuaternion(s.thigh.delta);
      x[9+i].set(0,0,.62).applyQuaternion(s.foot.delta);
    }
    const [l,r]=side;
    const mm=length/l.hip.distanceTo(l.knee);
    const [foot,toe,d,a,b]=t;
    foot.subVectors(l.ankle,r.ankle).multiplyScalar(mm);
    position(toe,l.toe).sub(position(a,r.toe)).multiplyScalar(mm);
    const inv=inverse.copy(hips.delta).invert();
    d.copy(foot).applyQuaternion(inv);
    const cross=ease((90-d.x)/257)*ease((760-Math.abs(d.z))/412)*ease((570-Math.abs(d.y))/275);
    x[7].subVectors(l.knee,r.knee).multiplyScalar(mm);
    x[6].subVectors(l.hip,r.hip).multiplyScalar(.49*mm).addScaledVector(x[7],.51);
    x[8].copy(x[7]).multiplyScalar(.65).addScaledVector(foot,.35);
    const pole=1-(1-ease((271-x[6].length())/143))*(1-ease((279-x[7].length())/143))*(1-ease((263-x[8].length())/143));
    a.copy(foot).lerp(toe,.29);b.copy(foot).lerp(toe,1.23);
    const toeGate=1-(1-ease((246-a.length())/154))*(1-ease((246-toe.length())/154))*(1-ease((246-b.length())/154));
    if (cross+pole+toeGate<=0) return;
    x[11].copy(toe).multiplyScalar(.0021);
    for (let j=6;j<=8;j++) x[j].multiplyScalar(.0039);
    footing.evaluate(x,inv,1,l.y);
    for (let j=0;j<3;j++) {
      const old=x[j];x[j]=x[3+j];x[3+j]=old;
      x[j+6].negate();
    }
    const old=x[9];x[9]=x[10];x[10]=old;
    x[11].negate();
    footing.evaluate(x,inv,-1,r.y);
    for (const s of side) {
      const y=s.y;
      y[0]*=s.sign*cross;y[1]*=s.sign*pole;y[2]*=s.sign*toeGate;
      if (footing.quiet>0) for(let j=0;j<3;j++) y[j]*=ease((Math.abs(y[j])/footing.quiet-.25)/1.4);
    }
    restoreLengths(.5*(l.y[0]+r.y[0]),mm);
    for (const s of side) {
      const axis=t[0].subVectors(s.ankle,position(s.hip,s.thigh));
      if (Math.abs(s.y[1])>1e-7 && axis.lengthSq()>1e-14) {
        q.setFromAxisAngle(axis.normalize(),s.y[1]);
        position(s.knee,s.shin).sub(s.hip).applyQuaternion(q).add(s.hip);
        place(s.thigh,q,s.hip);
        place(s.shin,q,s.knee);
      }
      if (Math.abs(s.y[2])>1e-7) shift(s.shoe,q.setFromAxisAngle(up,s.y[2]),s.ankle,s.ankle);
    }
  }
  const pose=Array.from({length:7},()=>new Quaternion());
  function crossing() {
    if (!stepSupport) return;
    for (let i=0;i<2;i++) {
      const s=side[i];
      position(s.hip,s.thigh);position(s.knee,s.shin);position(s.ankle,s.foot);
      if (s.hip.distanceToSquared(s.knee)<1e-12 || s.knee.distanceToSquared(s.ankle)<1e-12) return;
      x[3*i].subVectors(s.knee,s.hip).normalize();
      x[3*i+1].subVectors(s.ankle,s.knee).normalize();
      x[3*i+2].set(0,0,1).applyQuaternion(s.thigh.delta);
      x[9+i].set(0,0,.62).applyQuaternion(s.foot.delta);
    }
    const [l,b]=side;
    const mm=length/l.hip.distanceTo(l.knee);
    const inv=inverse.copy(hips.delta).invert();
    const foot=t[0].subVectors(l.ankle,b.ankle).multiplyScalar(.0039*mm);
    x[7].subVectors(l.knee,b.knee).multiplyScalar(.0039*mm);
    x[6].subVectors(l.hip,b.hip).multiplyScalar(.0039*.49*mm).addScaledVector(x[7],.51);
    x[8].copy(x[7]).multiplyScalar(.65).addScaledVector(foot,.35);
    position(x[11],l.toe).sub(position(t[1],b.toe)).multiplyScalar(.0021*mm);
    x[12].copy(up);
    stepSupport(x,inv,1,l.path);
    for (let i=0;i<3;i++) {
      const old=x[i];x[i]=x[i+3];x[i+3]=old;
      x[6+i].negate();
    }
    const old=x[9];x[9]=x[10];x[10]=old;
    x[11].negate();
    stepSupport(x,inv,-1,b.path);
    for (const s of side) {
      const [dx,lift,dz,poleTurn,yaw]=s.path;
      if (Math.max(.01*Math.abs(dx),.01*Math.abs(lift),.01*Math.abs(dz),Math.abs(poleTurn),Math.abs(yaw))<=1e-7) continue;
      const [upper,lower,span,u,pole,motion,d,axis,knee,ankle,temp]=t;
      upper.subVectors(s.knee,s.hip).multiplyScalar(mm);
      lower.subVectors(s.ankle,s.knee).multiplyScalar(mm);
      span.addVectors(upper,lower);
      u.copy(span).normalize();
      pole.copy(upper).addScaledVector(u,-upper.dot(u));
      const radius=pole.length();
      motion.set(s.sign*dx,0,dz).applyQuaternion(hips.delta);
      motion.y=Math.max(0,lift);
      motion.multiplyScalar(ease((radius-4)/34));
      const a=upper.length(), b=lower.length();
      const room=Math.max(.001,.91*((a+b)*(a+b)-span.lengthSq()));
      const cost=Math.max(0,2*motion.dot(span)+motion.lengthSq())/room;
      motion.multiplyScalar(1/Math.sqrt(1+cost*cost));
      d.addVectors(span,motion);
      axis.copy(d).normalize();
      q.setFromUnitVectors(u,axis).premultiply(r.setFromAxisAngle(axis,s.sign*poleTurn));
      if (motion.lengthSq()<1e-14 || radius<1e-8) knee.copy(upper).applyQuaternion(q);
      else {
        const h=(d.lengthSq()+a*a-b*b)/(2*d.length());
        knee.copy(pole).applyQuaternion(q).multiplyScalar(Math.sqrt(Math.max(0,a*a-h*h))/radius).addScaledVector(axis,h);
      }
      r.setFromUnitVectors(upper.applyQuaternion(q).normalize(),temp.copy(knee).normalize()).multiply(q);
      place(s.thigh,r,s.hip);
      r.setFromUnitVectors(lower.applyQuaternion(q).normalize(),temp.subVectors(d,knee).normalize()).multiply(q);
      place(s.shin,r,knee.multiplyScalar(1/mm).add(s.hip));
      ankle.copy(s.ankle).addScaledVector(motion,1/mm);
      shift(s.shoe,r.setFromAxisAngle(up,s.sign*yaw),s.ankle,ankle);
    }
  }
  // A planted heel or toe suppresses the whole correction. Read both legs
  // before turning either one so the result is independent of update order.
  function airborne() {
    if (!swing) return;
    for (const s of side) {
      position(s.hip,s.thigh);position(s.knee,s.shin);
      position(s.ankle,s.foot);position(s.h1,s.toe);
    }
    const [a,b]=side, thigh=a.hip.distanceTo(a.knee);
    if (thigh<1e-6) return;
    const mm=length/thigh;
    const [u,f,left,xHip,yHip,ySpine,leg,shin,tmp,axis]=t;
    u.subVectors(position(u,chest),position(tmp,hips)).normalize();
    f.subVectors(a.hip,b.hip).cross(u).normalize();
    left.crossVectors(u,f).normalize();
    xHip.set(1,0,0).applyQuaternion(hips.delta);
    yHip.set(0,1,0).applyQuaternion(hips.delta);
    ySpine.set(0,1,0).applyQuaternion(spine.delta);
    for (let j=0;j<2;j++) {
      const s=side[j], other=side[1-j];
      const lift=mm*Math.min(s.ankle.y-other.ankle.y,s.h1.y-other.h1.y);
      const low=mm*Math.min(s.ankle.y,s.h1.y);
      const free=ease((lift-100)/185)*ease((low-75)/126);
      if (free<=0) continue;
      leg.subVectors(s.knee,s.hip).normalize();
      shin.subVectors(s.ankle,s.knee).normalize();
      const bend=Math.acos(MathUtils.clamp(leg.dot(shin),-1,1))*180/Math.PI;
      const lateral=leg.dot(left)*s.sign, raised=leg.dot(u), front=leg.dot(f);
      const tilt=u.dot(xHip)*s.sign, pitch=u.dot(yHip), curl=leg.dot(ySpine);
      const gate=free*ease((front-.16)/.23)*ease((raised-.05)/.38)*ease((bend-51)/22);
      let effort=0;
      for (let k=1;k<=4;k++) {
        const p=swing[k], m=swing[0];
        const i0=(raised-p[0])*m[0], i1=(tilt-p[1])*m[1], i2=(pitch-p[2])*m[2], i3=(curl-p[3])*m[3];
        const v=i0*i0+i1*i1+i2*i2+i3*i3;
        if (v<1) effort+=p[4]*(1-v)**3*(1+3*v);
      }
      const margin=Math.max(0,gate*effort-.14);
      let degrees=margin*margin/(margin+.13);
      if (swing.length===8) {
        const p=swing[6], m=swing[5];
        const i0=(lateral-p[0])*m[0], i1=(raised-p[1])*m[1], i2=(tilt-p[2])*m[2];
        const i3=(pitch-p[3])*m[3], i4=(bend-p[4])*m[4];
        const v=i0*i0+i1*i1+i2*i2+i3*i3+i4*i4;
        if (v<1) degrees+=free*swing[7][0]*(1-v)**3*(1+3*v);
      }
      if (degrees<=1e-6) continue;
      axis.crossVectors(leg,tmp.copy(left).multiplyScalar(.38*s.sign).sub(u));
      if (axis.lengthSq()<1e-20) continue;
      q.setFromAxisAngle(axis.normalize(),Math.min(26,degrees)*Math.PI/180);
      shift(s.legTree,q,s.hip,s.hip);
    }
  }
  function bend() {
    if (!posture) return;
    inverse.copy(hips.delta).invert();
    x[0].set(0,1,0).applyQuaternion(spine.delta).applyQuaternion(inverse);
    x[1].set(0,1,0).applyQuaternion(lumbar.delta).applyQuaternion(inverse);
    x[2].set(0,1,0).applyQuaternion(chest.delta).applyQuaternion(inverse);
    x[3].set(0,0,1).applyQuaternion(chest.delta).applyQuaternion(inverse);
    let free=(1-ease((x[0].z-.205)/.565))*(1-ease((x[2].z-.43)/.47));
    for(let i=0;i<2;i++) {
      const s=side[i];
      const u=x[4+3*i].set(0,-1,0).applyQuaternion(s.thigh.delta).applyQuaternion(inverse);
      x[5+3*i].set(0,0,.68).applyQuaternion(s.thigh.delta).applyQuaternion(inverse);
      x[6+3*i].set(0,-.64,0).applyQuaternion(s.shin.delta).applyQuaternion(inverse);
      free*=(1-ease((u.y+.55)/.82)*ease((u.z+.08)/.68))*(1-ease((u.dot(x[2])+.295)/.764)*ease((u.z+.22)/.6));
    }
    if (free>=1) return;
    const y=side[0].y,w=side[1].y;
    posture.evaluate(x,identity,1,y);
    tuck?.(x,identity,1,y);
    for(let i=4;i<7;i++) {const old=x[i];x[i]=x[i+3];x[i+3]=old;}
    posture.evaluate(x,identity,-1,w);
    tuck?.(x,identity,-1,w);
    let sum=0;
    for(let i=0;i<4;i++) {
      y[i]=(y[i]+w[i])*.5*(1-free);
      sum+=y[i]*y[i];
    }
    const fade=posture.quiet>0 ? ease((Math.sqrt(sum)/posture.quiet-.33)/1.84) : 1;
    if (sum*fade*fade<1e-10) return;
    const [left,right,axis,base,lo,mid,hi,lo1,mid1,hi1,n,n1,a,a1,h,h1]=t;
    position(left,side[0].thigh);position(right,side[1].thigh);
    axis.subVectors(left,right);
    if (axis.lengthSq()<1e-14) return;
    axis.normalize();
    for(let j=0;j<7;j++) {
      const v=j<4 ? y[j] : y[3]*posture.release[j-4];
      pose[j].setFromAxisAngle(axis,v*fade*Math.PI/180);
    }
    base.copy(left).lerp(right,.5);
    position(n,hips).sub(base).applyQuaternion(pose[0]).add(base);
    place(hips,pose[0],n);
    shift(pelvis,pose[0],base,base);
    position(lo,spine);position(mid,lumbar);position(hi,chest);
    lo1.subVectors(lo,base).applyQuaternion(pose[0]).add(base);
    mid1.subVectors(mid,lo).applyQuaternion(pose[1]).add(lo1);
    hi1.subVectors(hi,mid).applyQuaternion(pose[2]).add(mid1);
    place(spine,pose[1],lo1);place(lumbar,pose[2],mid1);
    shift(trunk,pose[3],hi,hi1);
    position(n,neck);
    n1.subVectors(n,hi).applyQuaternion(pose[3]).add(hi1);
    shift(cervical,pose[4],n,n1);
    for(const s of side) {
      position(a,s.upper);position(h,s.wrist);
      a1.subVectors(a,hi).applyQuaternion(pose[3]).add(hi1);
      h1.subVectors(h,a).applyQuaternion(pose[5]).add(a1);
      shift(s.sleeve,pose[5],a,a1);
      shift(s.palm,pose[6],h,h1);
    }
  }
  const guide=Array.from({length:15},vec);
  const radii=[216,179,179,197,143,124,108,105,90,122,102,96,88,97,96];
  function clearance() {
    if (!path) return;
    const [center,c,n,d,b,axis,elbow,wrist,v,start,newElbow,newHand]=t;
    const thigh=position(c,side[0].thigh).distanceTo(position(n,side[0].shin));
    if (thigh<1e-6) return;
    const mm=length/thigh;
    position(c,chest);
    position(center,hips).sub(c).multiplyScalar(mm);
    position(n,neck).sub(c).multiplyScalar(mm);
    position(d,head).sub(c).multiplyScalar(mm).add(v.set(0,61,0).applyQuaternion(head.delta));
    inverse.copy(chest.delta).invert();
    for (const s of side) {
      position(s.A,s.upper).sub(c).multiplyScalar(mm);
      position(s.E,s.fore).sub(c).multiplyScalar(mm);
      position(s.H,s.wrist).sub(c).multiplyScalar(mm);
      s.P.set(90*s.sign,0,0).applyQuaternion(s.wrist.delta).add(s.H);
      position(s.hip,s.thigh).sub(c).multiplyScalar(mm);
      position(s.knee,s.shin).sub(c).multiplyScalar(mm);
      position(s.ankle,s.foot).sub(c).multiplyScalar(mm);
    }
    for (let j=0;j<2;j++) {
      const s=side[j], other=side[1-j],sign=s.sign;
      const g=guide;
      g[0].copy(center);g[1].copy(center).multiplyScalar(.48);g[2].copy(zero);
      g[3].copy(n).multiplyScalar(.5);g[4].copy(d);
      g[5].copy(s.hip).lerp(s.knee,.31);g[6].copy(s.hip).lerp(s.knee,.78);
      g[7].copy(s.knee);g[8].copy(s.knee).lerp(s.ankle,.5);
      g[9].copy(other.hip).lerp(other.knee,.52);g[10].copy(other.knee);g[11].copy(other.P);
      g[12].copy(other.E).lerp(other.H,.56);g[13].copy(other.A).lerp(other.E,.38);g[14].copy(s.A);
      b.copy(s.E).lerp(s.H,.54);
      let free=1;
      for (let i=0;i<g.length && free>0;i++) {
        const z=108+radii[i];
        free*=(1-ease((z+94-s.P.distanceTo(g[i]))/110))*(1-ease((z+54-s.H.distanceTo(g[i]))/110))
            *(1-ease((z+55-b.distanceTo(g[i]))/110));
      }
      x[0].subVectors(s.E,s.A).normalize();
      // The palm can be clear while a raised humerus approaches the head.
      if (path.release.length) {
        const [outer,width,reach]=path.release;
        v.subVectors(s.E,d);
        const t=MathUtils.clamp(x[0].dot(v),0,1000*reach);
        const separation=v.addScaledVector(x[0],-t).length();
        free*=1-ease((1000*outer-separation)/(1000*width));
      }
      let gate=1-free;
      if (gate<=0 && !adjust && !plane) continue;
      x[1].subVectors(s.H,s.E).normalize();
      x[2].set(0,0,.55).applyQuaternion(s.upper.delta);
      x[3].set(0,.68,0).applyQuaternion(s.wrist.delta);
      x[4].set(0,0,.73).applyQuaternion(s.wrist.delta);
      x[5].set(0,.59,0).applyQuaternion(hips.delta);
      x[6].set(0,0,.57).applyQuaternion(hips.delta);
      x[7].copy(s.P).multiplyScalar(.0024);
      x[8].copy(s.E).multiplyScalar(.0022);
      x[9].subVectors(s.P,d).multiplyScalar(.0016);
      x[10].subVectors(s.P,center).multiplyScalar(.002);
      x[11].subVectors(s.P,v.copy(s.hip).lerp(s.knee,.5)).multiplyScalar(.00165);
      x[12].subVectors(s.P,s.knee).multiplyScalar(.0011);
      x[13].subVectors(s.P,other.knee).multiplyScalar(.00075);
      x[14].subVectors(s.P,other.P).multiplyScalar(.0015);
      x[15].subVectors(s.P,other.E).multiplyScalar(.00118);
      x[16].copy(b).multiplyScalar(.0019);
      const y=s.y;
      path.evaluate(x,inverse,sign,y);
      const mag=Math.hypot(y[0],y[1],y[2],y[3]);
      if (path.quiet>0) gate*=ease((mag*gate/path.quiet-.23)/1.42);
      let axial=0,protract=0,lift=0;
      if (adjust || plane) {
        for (let j=0;j<4;j++) y[j]*=gate;
        adjust?.(x,inverse,sign,y);
        if (plane) {
          relief.fill(0);
          plane(x,inverse,sign,relief);
          axial=sign*relief[0];
          protract=sign*relief[2]; lift=sign*relief[3];
          y[3]+=relief[1];
        }
        if (Math.max(Math.abs(y[0]),Math.abs(y[1]),Math.abs(y[2]),Math.abs(y[3]),Math.abs(axial),Math.abs(protract),Math.abs(lift))<=1e-7) continue;
        gate=1;
      } else if (mag*gate<=1e-7) continue;
      v.set(y[0],sign*y[1],sign*y[2]).applyQuaternion(chest.delta);
      const turn=v.length();
      if (turn>1e-10) q.setFromAxisAngle(v.divideScalar(turn),turn*gate);
      else q.identity();
      axis.crossVectors(x[0],x[1]);
      const l=axis.length();
      if (l>1e-10) r.setFromAxisAngle(axis.divideScalar(l),gate*y[3]*l/Math.sqrt(.026+l*l)).premultiply(q).normalize();
      else r.copy(q);
      position(start,s.upper);position(elbow,s.fore);position(wrist,s.wrist);
      newElbow.subVectors(elbow,start).applyQuaternion(q).add(start);
      newHand.subVectors(wrist,elbow).applyQuaternion(r).add(newElbow);
      // The shoulder follows the reach around the base of the clavicle.
      // Carry all arm points by the same displacement to preserve lengths.
      if (protract || lift) {
        v.set(0,-protract,lift).applyQuaternion(chest.delta);
        const tilt=v.length();
        spin.setFromAxisAngle(v.divideScalar(tilt),tilt);
        const pivot=position(t[12],s.collar);
        v.subVectors(start,pivot).applyQuaternion(spin).add(pivot).sub(start);
        place(s.collar,spin,pivot);
        start.add(v); newElbow.add(v); newHand.add(v);
      }
      // Humeral roll changes the hinge plane without rotating the hand.
      if (axial) q.multiply(spin.setFromAxisAngle(x[0],axial)).normalize();
      place(s.upper,q,start);
      place(s.fore,r,newElbow);
      shift(s.palm,r,wrist,newHand);
    }
  }
  return { stance() { stride(); bend(); crossing(); airborne(); extendHead(); }, clearance };
}
