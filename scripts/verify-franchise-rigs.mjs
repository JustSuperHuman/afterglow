import { _electron as electron } from 'playwright';
import { dancerWindow } from './app-windows.mjs';
import { mkdir, writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
import path from 'node:path';
import { assetManifest } from './asset-manifest.mjs';
import { moveCatalog } from '../src/moves.mjs';
const env={...process.env};delete env.ELECTRON_RUN_AS_NODE;
await mkdir('artifacts/rigs',{recursive:true});
const app=await electron.launch({args:['.','--verify'],env,timeout:60000});
const errors=[],results=[],installed=assetManifest(path.resolve('assets/public')).models.map(file=>path.basename(file).replace(/\.[^.]+$/,''));
try {
 const page=await dancerWindow(app);page.on('pageerror',e=>errors.push(e.message));
 await page.waitForFunction(()=>window.__afterglow?.stage?.model,null,{timeout:60000});
 await page.evaluate(()=>window.__afterglow.stage.ready);
 for(const id of (process.env.AFTERGLOW_VERIFY_CHARACTERS?.split(',') ?? ['samus','mario','hornet','spider-man-bnd'].filter(id=>installed.includes(id)))){
  const result=await page.evaluate(async id=>{
   const {stage}=window.__afterglow;await stage.loadCharacter(id);
   const d=stage.director, options={style:stage.settings.danceStyle,complexity:stage.settings.complexity,fluidity:stage.settings.fluidity,pace:stage.settings.dancePace,jointSync:0};
   d.plan({bpm:120,offset:0,duration:100,cues:[],phrases:[{start:0,end:100,kind:'drop',energy:.8,pace:1}]},options);
   const meshes=[];stage.model.traverse(o=>{if(o.isSkinnedMesh)meshes.push(o);});
   let unweighted=0,invalidWeights=0,vertices=0;
   for(const mesh of meshes){const w=mesh.geometry.attributes.skinWeight;vertices+=w.count;for(let i=0;i<w.count;i++){const weights=[w.getX(i),w.getY(i),w.getZ(i),w.getW(i)];const sum=weights.reduce((a,b)=>a+b,0);if(sum<.99)unweighted++;if(!weights.every(v=>Number.isFinite(v)&&v>=0)||Math.abs(sum-1)>.002)invalidWeights++;}}
   const reports=[];const v=stage.model.position.clone();
   for(const [motion,profile] of d.profiles.entries()){
    d.sequence=[{index:0,motion,upper:motion,upperPhase:0,upperWeight:0,phase:0,startBeat:0,endBeat:profile.beats,nativeBeats:profile.beats,upperBeats:profile.beats,rate:1,groove:0,hold:0,facing:0,role:'drive',pace:1,label:profile.label,combo:'Verification',routine:true}];
    let minimumFoot=Infinity,maxRadius=0,finite=true;const poses=[];
    const snapshot=t=>{d.update(t,{beatPosition:t*2,motionEnergy:1,bass:0,treble:0},options);stage.model.updateWorldMatrix(true,true);return [...stage.rig.values()].flatMap(b=>b.node.quaternion.toArray());};
    for(let tick=0;tick<=profile.beats*15;tick++){
     const pose=snapshot(tick/30);finite&&=pose.every(Number.isFinite);if(tick%15===0)poses.push(pose);
     for(const key of ['leftfoot','rightfoot','lefttoebase','righttoebase']){const b=stage.rig.get(key)?.node;if(b)minimumFoot=Math.min(minimumFoot,b.matrixWorld.elements[13]);}
     if(tick%30===0)for(const mesh of meshes){mesh.skeleton.update();const p=mesh.geometry.attributes.position;for(let i=0;i<p.count;i+=Math.max(1,Math.floor(p.count/64))){v.fromBufferAttribute(p,i);mesh.applyBoneTransform(i,v);mesh.localToWorld(v);finite&&=v.toArray().every(Number.isFinite);maxRadius=Math.max(maxRadius,v.length());}}
    }
    const first=snapshot(profile.beats*.17);snapshot(.01);const again=snapshot(profile.beats*.17);
    const seekError=Math.max(...first.map((v,i)=>Math.abs(v-again[i])));
    const movement=Math.max(...poses.slice(1).map(p=>Math.max(...p.map((v,i)=>Math.abs(v-poses[0][i])))));
    reports.push({motion:profile.id,finite,minimumFoot,maxRadius,seekError,movement});
   }
   return {id,bones:stage.rig.size,meshes:meshes.length,vertices,unweighted,invalidWeights,clips:stage.actions.length,motions:reports};
  },id);
  results.push(result);console.log(JSON.stringify({id,bones:result.bones,meshes:result.meshes,clips:result.clips,minimumFoot:Math.min(...result.motions.map(m=>m.minimumFoot)),maxRadius:Math.max(...result.motions.map(m=>m.maxRadius))}));
 }
 await writeFile(process.env.AFTERGLOW_RIG_REPORT ?? 'artifacts/rigs/runtime-verification.json',JSON.stringify({results,errors},null,2));
 assert.deepEqual(errors,[]);
 for(const r of results){assert.equal(r.clips,moveCatalog.length);assert.equal(r.motions.length,moveCatalog.length);assert.equal(r.unweighted,0);assert.equal(r.invalidWeights,0);for(const m of r.motions){assert.ok(m.finite,`${r.id}/${m.motion}: finite`);assert.ok(m.minimumFoot>-.08,`${r.id}/${m.motion}: grounding`);assert.ok(m.maxRadius<8,`${r.id}/${m.motion}: skin deformation`);assert.ok(m.seekError<1e-6,`${r.id}/${m.motion}: deterministic seeking`);assert.ok(m.movement>.01,`${r.id}/${m.motion}: movement`);}}
}finally{await app.close();}
