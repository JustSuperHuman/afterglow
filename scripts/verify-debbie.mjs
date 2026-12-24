import { moveCatalog } from '../src/moves.mjs';
import { _electron as electron } from 'playwright';
import { control, dancerWindow, loadSong } from './app-windows.mjs';
import { writeFile } from 'node:fs/promises';
import { assetManifest } from './asset-manifest.mjs';
import path from 'node:path';
import assert from 'node:assert/strict';
const env={...process.env};delete env.ELECTRON_RUN_AS_NODE;
const app=await electron.launch({args:['.','--verify'],env});
const errors=[];
try {
 const page=await dancerWindow(app);page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
 await page.waitForFunction(()=>window.__afterglow?.stage?.model,null,{timeout:60000});await page.evaluate(()=>window.__afterglow.stage.ready);await control(page, '[data-character="debbie"]').click();await page.waitForFunction(()=>window.__afterglow.stage.characterId==='debbie');
 assert.equal(await control(page, '#performer-name').textContent(),'Debbie');
 const report=await page.evaluate(()=>{
  const {stage}=window.__afterglow;
  const body=stage.model.getObjectByName('Body');
  const reset=()=>{for(const b of stage.rig.values()){b.node.quaternion.copy(b.rotation);b.node.position.copy(b.position);}stage.performer.position.set(0,0,0);stage.performer.rotation.set(0,0,0);stage.performer.updateMatrixWorld(true);body.skeleton.update();};
  reset();
  const pos=body.geometry.attributes.position,weights=body.geometry.attributes.skinWeight,indices=body.geometry.attributes.skinIndex;
  const find=pattern=>{for(let i=0;i<pos.count;i++){let sum=0;for(let k=0;k<4;k++){const bone=body.skeleton.bones[indices.getComponent(i,k)];if(pattern.test(bone.name))sum+=weights.getComponent(i,k);}if(sum>.95)return i;}throw Error('Missing weighted region '+pattern);};
  const points={left:find(/^LeftHand/),right:find(/^RightHand/),torso:find(/^Spine/)};
  const sample=i=>{const p=stage.performer.position.clone().fromBufferAttribute(pos,i);return body.applyBoneTransform(i,p).applyMatrix4(body.matrixWorld);};
  const before=Object.fromEntries(Object.entries(points).map(([k,i])=>[k,sample(i)]));
  stage.rig.get('leftforearm').node.rotateX(.6);stage.performer.updateMatrixWorld(true);body.skeleton.update();
  const independence=Object.fromEntries(Object.entries(points).map(([k,i])=>[k,sample(i).distanceTo(before[k])]));reset();
  const fingers=[...stage.rig.keys()].filter(k=>/^left|^right/.test(k)&&/hand(thumb|index|middle|ring|pinky)[123]$/.test(k));
  let unweighted=0,maxWeightError=0,skinned=0;const materials=[];
  stage.model.traverse(o=>{if(o.isSkinnedMesh){skinned++;const w=o.geometry.attributes.skinWeight;for(let i=0;i<w.count;i++){let sum=0;for(let k=0;k<4;k++)sum+=w.getComponent(i,k);if(sum<.001)unweighted++;maxWeightError=Math.max(maxWeightError,Math.abs(1-sum));}}if(o.material)for(const m of (Array.isArray(o.material)?o.material:[o.material]))materials.push({name:m.name,alphaTest:m.alphaTest,roughness:m.roughness,metalness:m.metalness,originalPBR:!!m.userData.afterglow_pbr});});
  return {id:stage.characterId,bones:stage.rig.size,fingers:fingers.length,skinned,unweighted,maxWeightError,independence,materials,clips:stage.actions.length};
 });
 assert.equal(report.id,'debbie');assert.equal(report.bones,166);assert.equal(report.fingers,30);assert.equal(report.clips,moveCatalog.length);assert.equal(report.unweighted,0);assert.ok(report.maxWeightError<1e-5);
 assert.ok(report.independence.left>.05);assert.ok(report.independence.right<1e-6);assert.ok(report.independence.torso<1e-6);
 assert.ok(report.materials.find(m=>m.name==='V3_Hair').alphaTest>.1);assert.ok(report.materials.every(m=>m.originalPBR));
 await loadSong(page);await page.waitForFunction(()=>!window.__afterglow.isLive() && !!window.__afterglow.getAnalysis(),null,{timeout:90000});
 const hair=await page.evaluate(()=>{
  const {stage,getAnalysis,sampleAt}=window.__afterglow,data=getAnalysis();
  const bones=[...stage.rig.values()].filter(b=>/^Hair_/.test(b.node.name));
  const snapshot=t=>{stage.updateHair(t,sampleAt(data,t));return bones.flatMap(b=>b.node.quaternion.toArray());};
  const a=snapshot(39.5);snapshot(3);const b=snapshot(39.5);
  let maxStep=0,maxDeflection=0,previous;
  for(let i=0;i<=1200;i++){
   const pose=snapshot(30+i/60);
   bones.forEach((bone,j)=>{const offset=j*4;const dot=pose.slice(offset,offset+4).reduce((s,q,k)=>s+q*bone.rotation.toArray()[k],0);maxDeflection=Math.max(maxDeflection,2*Math.acos(Math.min(1,Math.abs(dot))));if(previous){const d=pose.slice(offset,offset+4).reduce((s,q,k)=>s+q*previous[offset+k],0);maxStep=Math.max(maxStep,2*Math.acos(Math.min(1,Math.abs(d))));}});
   previous=pose;
  }
  return {bones:bones.length,seekError:Math.max(...a.map((q,i)=>Math.abs(q-b[i]))),maxStep,maxDeflection};
 });
 assert.equal(hair.bones,30);assert.ok(hair.seekError<1e-7);assert.ok(hair.maxStep<.12);assert.ok(hair.maxDeflection>.01&&hair.maxDeflection<.4);report.hair=hair;
await page.waitForTimeout(250);
 for(const time of [3,35,39.5,45,70,155]){await page.evaluate(t=>window.__afterglow.audio.seek(t),time);await page.waitForTimeout(100);await page.locator('#stage-shell').screenshot({path:`artifacts/debbie-pose-${time}.png`});}
assert.equal(await control(page, '[data-character]').count(),assetManifest(path.resolve('assets/public')).models.length);await page.screenshot({path:'artifacts/debbie-gallery.png'});
 await writeFile('artifacts/debbie-verification.json',JSON.stringify({report,errors},null,2));console.log(JSON.stringify(report));assert.deepEqual(errors,[]);
}finally{await app.close()}
