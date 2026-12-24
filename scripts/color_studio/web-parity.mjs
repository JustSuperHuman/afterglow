/** Three.js CPU skinning parity. Run under Node with the local TypeScript loader.
 * Preserve the actual GLB skeleton, meshes, sparse targets and names. Omit image decoding
 * because this test reads matrices and weights rather than rasterizing a frame. */
import fs from 'node:fs';
import path from 'node:path';
import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { captureRig } from '../../src/retarget.ts';
import { setMotionContact } from '../../src/shoulder-contact.ts';

const root = path.resolve('artifacts/color-refine');
const version = process.argv[2];
const dense = process.argv.indexOf('--cycles');
const direct = process.argv.indexOf('--direct');
const set = dense >= 0 ? 'cycles' : process.argv.includes('--holdout') ? 'holdout' : 'samples';
function read(tag, who) {
  const base = path.join(root, tag, who + '-' + set);
  const meta = JSON.parse(fs.readFileSync(base + '.json'));
  const bytes = fs.readFileSync(base + '.bin');
  const data = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
  const m = 16 * meta.joints.length;
  const stride = m + meta.shapes.length;
  return { ...meta, n: data.length / stride, matrix: (i,j,out) => out.fromArray(data, i*stride + 16*j),
    pose: i => data.subarray(i*stride, i*stride+m), weights: i => data.subarray(i*stride+m, (i+1)*stride) };
}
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
async function run(who) {
  const target = read(dense >= 0 ? path.join('test', process.argv[dense + 1]) : version, who);
  const pre = read(direct >= 0 ? path.join('test', process.argv[direct + 1]) : dense >= 0 ? 'test/dense0' : 'baseline', who);
  if (target.n !== pre.n || pre.joints.join() !== target.joints.join()) throw Error('Mismatched captures');
  const scene = await load(who);
  const body = scene.getObjectByName('Body');
  const parts = [];
  body.traverse(o => { if(o.isSkinnedMesh) parts.push(o); });
  const cost = () => Math.round(parts.reduce((sum,m)=>sum+m.geometry.attributes.position.count*m.morphTargetInfluences.length*32,0)/2**20);
  const original = cost();
  const rig = captureRig(scene);
  // These inputs are already retargeted by the native sampler.
  setMotionContact(rig.get('spine2')?.node, direct < 0);
  const skeleton = parts[0].skeleton, bones = skeleton.bones;
  const keyed = parts.flatMap(mesh => Object.entries(mesh.morphTargetDictionary).map(([k,index]) => [mesh,index,target.shapes.indexOf(k)]));
  console.log(who,version,'targets',target.shapes.length, 'GPU morph layers per part',parts.map(o=>o.morphTargetInfluences.length),
    'MiB',original,'->',cost());
  if (skeleton.userData.afterglowCc4Helpers !== 22 || !keyed.length || keyed.some(row=>row[2]===-1)) throw Error('Control setup failed');
  if (bones.some((n,i)=>n.name!==target.joints[i])) throw Error('Unmatched skeleton');
  const bind = skeleton.boneInverses.map(m=>m.clone().invert());
  const poses = bind.map(m=>m.clone());
  const parents = bones.map(n=>bones.indexOf(n.parent));
  const local = new T.Matrix4();
  const renderer = {info:{render:{frame:0}}};
  let maxBone = 0, maxWeight = 0, unstable = 0, bone='', key='';
  let badFrames = 0, badWeights = 0;
  const first = new Float32Array(skeleton.boneMatrices.length);
  for (let f=0; f<target.n; f++) {
    for (let j=0;j<bones.length;j++) pre.matrix(f,j,poses[j]).multiply(bind[j]);
    for (let j=0;j<bones.length;j++) {
      const n=bones[j], i=parents[j];
      local.copy(i<0?n.parent.matrixWorld:poses[i]).invert().multiply(poses[j]);
      local.decompose(n.position,n.quaternion,n.scale);
    }
    scene.updateMatrixWorld(true);
    skeleton.update();
    first.set(skeleton.boneMatrices);
    renderer.info.render.frame++;
    for (const part of parts) part.onBeforeRender(renderer,null,null,part.geometry,part.material,null);
    const desired=target.pose(f);
    let frameError=0, weightError=0;
    for(let k=0;k<desired.length;k++) {
      const diff=Math.abs(desired[k]-first[k]);
      if(!Number.isFinite(diff))throw Error('Non-finite joint');
      frameError=Math.max(frameError,diff);
      if(diff>maxBone) { maxBone=diff;bone=target.joints[Math.floor(k/16)]+'@'+f; }
    }
    const coeff=target.weights(f);
    for(const [mesh,index,i] of keyed) {
      const diff=Math.abs(mesh.morphTargetInfluences[index]-coeff[i]);
      if(!Number.isFinite(diff))throw Error('Non-finite shape');
      weightError=Math.max(weightError,diff);
      if(diff>maxWeight) { maxWeight=diff;key=target.shapes[i]+'@'+f; }
    }
    if (frameError>.0008) badFrames++;
    if (weightError>.001) badWeights++;
    if (dense >= 0 && (f+1)%10000 === 0) console.log(who, f+1, 'poses', maxBone, maxWeight);
    if(f%7===0) {
      skeleton.update();
      for(let k=0;k<first.length;k++) unstable=Math.max(unstable,Math.abs(first[k]-skeleton.boneMatrices[k]));
    }
  }
  console.log(who, target.n, 'max transforms',maxBone,bone,'weights',maxWeight,key,'repeated draw',unstable,'outside tolerance',badFrames,badWeights);
  if(maxBone>.0008||maxWeight>.001||unstable>1e-6)process.exitCode=1;
}
for(const who of process.argv[3]?.endsWith('-color')?[process.argv[3]]:['mr-color','ms-color']) {
  await run(who);
  global.gc?.();
}
