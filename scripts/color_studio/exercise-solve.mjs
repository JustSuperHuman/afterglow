/** Capture complete retargeted exercise loops and equipment, directly from the rig. */
import fs from 'node:fs';
import path from 'node:path';
import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { captureRig,retarget } from '../../src/retarget.ts';
import { Choreographer } from '../../src/choreographer.ts';
import { plantFeet,holdEquipment,restHands } from '../mocap/exercise.ts';

const root=path.resolve('artifacts/color-refine');
const version='baseline';
const rest=JSON.parse(fs.readFileSync('scripts/mocap/rig.json'));
const source=new Map(rest.bones.map(b=>{
  const node=new T.Bone();node.name=b.name;
  return [b.key,{node,world:new T.Quaternion().fromArray(b.world),parent:new T.Quaternion().fromArray(b.parentWorld),
      position:new T.Vector3().fromArray(b.position),rotation:new T.Quaternion().fromArray(b.rotation)}]
}));
async function load(who) {
  const bytes = fs.readFileSync(path.join(root, version, who+'.glb'));
  const end = bytes.readUInt32LE(12)+20;
  const json = JSON.parse(bytes.subarray(20, end).toString('utf8'));
  json.images = []; json.textures = []; json.samplers = [];
  json.materials = json.materials.map(m => ({ name:m.name }));
  const small = Buffer.from(JSON.stringify(json));
  if (small.length > end-20) throw Error('Unexpected JSON layout');
  bytes.fill(32,20,end); small.copy(bytes,20);
  return (await new GLTFLoader().parseAsync(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),'')).scene;
}

const programs={
  curl:'dumbbell-hammer-curl-fullcolor-female',press:'dumbbell-standing-overhead-press-grey-female',
  squat:'dumbbell-front-squat-fullcolor-female',lunge:'lunge-grey-female',raise:'dumbbell-standing-lateral-raise-grey-female',
  row:'barbell-bent-over-row-grey-female',deadlift:'barbell-deadlift-grey-female',arnold:'dumbbell-standing-arnold-press-grey-male',
  wide:'dumbbell-standing-wide-bicep-curl-fullcolor-female',overhead:'barbell-standing-shoulders-press-grey-male',
  twist:'twist-squat-grey-female'
};
async function capture(who,names,fps){
  const model=await load(who);
  const box=new T.Box3().setFromObject(model),size=box.getSize(new T.Vector3()),center=box.getCenter(new T.Vector3());
  const scale=2.5/size.y;model.scale.multiplyScalar(scale);model.position.set(-center.x*scale,-box.min.y*scale,-center.z*scale);
  const performer=new T.Group();
  performer.add(model);performer.updateMatrixWorld(true);
  const rig=captureRig(model);
  const meshes=[];
  model.getObjectByName('Body').traverse(o=>{if(o.isSkinnedMesh) meshes.push(o)});
  const skeleton=meshes[0].skeleton;
  const folder=path.join(root,'sources',who);
  fs.mkdirSync(folder,{recursive:true});
  const saved=new Map();
  model.traverse(o=>saved.set(o,[o.position.clone(),o.quaternion.clone(),o.scale.clone()]));
  for(const name of names){
    for(const [o,[p,q,s]] of saved){o.position.copy(p);o.quaternion.copy(q);o.scale.copy(s)}
    performer.position.set(0,0,0);performer.rotation.set(0,0,0);performer.updateMatrixWorld(true);
    const scene=new T.Group();scene.add(performer);
    const slug=programs[name],prop=slug.startsWith('barbell-')?'barbell':slug.startsWith('dumbbell-')?'dumbbells':'';
    const data=JSON.parse(fs.readFileSync('assets/reference/motions/exercises/clips/'+slug+'.json'));
    const clip=T.AnimationClip.parse(data);
    const mapped=retarget(clip,source,rig);
    const dancer=new Choreographer(performer,rig,[mapped],[{id:'workout',label:'Workout',family:'footwork',energy:.8,routine:true,fullBody:true}]);
    const profile=dancer.profiles[0];
    const pose={q:new Float32Array(rig.size*4),p:new Float32Array(rig.size*3)};
    const show=time=>{profile.sampler.exact(Math.min(time,clip.duration),pose);dancer.apply(pose);performer.position.set(0,profile.ground,0);performer.rotation.y=0;};
    const planted=plantFeet(performer,rig,show,data.contacts,Boolean(data.loop));
    const equipment=holdEquipment(scene,performer,rig,prop,scale);
    if(!planted || (prop&&!equipment))throw Error('Unsolved pose');
    const rest=equipment?null:restHands(performer,rig);
    const props=scene.children.filter(o=>o!==performer);
    let diameter=0;
    if(prop==='barbell'){
      let bottom=Infinity;
      for(let t=0;t<clip.duration;t+=1/30){planted.apply(t);equipment.update();bottom=Math.min(bottom,equipment.lowest())}
      diameter=equipment.settle(bottom);
    }
    const count=Math.round(clip.duration*fps);
    const joints=skeleton.bones.map(o=>o.name);
    const meta={name,who,slug,prop,seconds:clip.duration,count,fps,joints,scale,diameter,
      hardware:props.map(o=>o.children.map(c=>[c.geometry.parameters.radiusTop*c.scale.x/scale,c.geometry.parameters.height*c.scale.y/scale,c.position.y/scale]))};
    const stride=(joints.length+props.length)*16;
    const poses=new Float32Array(count*stride);
    for(let i=0;i<count;i++){
      planted.apply(i/fps);rest?.update();equipment?.update();scene.updateMatrixWorld(true);
      skeleton.update();poses.set(skeleton.boneMatrices,i*stride);
      props.forEach((o,k)=>o.matrixWorld.toArray(poses,i*stride+(joints.length+k)*16));
    }
    if(!poses.every(Number.isFinite))throw Error('Invalid exercise solution');
    fs.writeFileSync(path.join(folder,name+'.json'),JSON.stringify(meta));
    fs.writeFileSync(path.join(folder,name+'.bin'),Buffer.from(poses.buffer));
    console.log(who,name,count,meta.hardware[0]?.map(t=>t.map(v=>+v.toFixed(3))),diameter);
  }
}
const [who='pair',fps='60',...names]=process.argv.slice(2);
for(const name of who==='pair'?['mr-color','ms-color']:[who]){await capture(name,names.length?names:Object.keys(programs),Number(fps));global.gc?.()}
