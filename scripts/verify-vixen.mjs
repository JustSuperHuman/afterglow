import { _electron as electron } from 'playwright';
import { control, dancerWindow } from './app-windows.mjs';
import { moveCatalog } from '../src/moves.mjs';
import { mkdir, writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
const folder='F:/Vixen/renders/justsomethin';await mkdir(folder,{recursive:true});
const env={...process.env};delete env.ELECTRON_RUN_AS_NODE;
const app=await electron.launch({args:['.','--verify'],env,timeout:60000});
const errors=[];
try{
 const page=await dancerWindow(app);page.on('pageerror',e=>errors.push(e.message));
 page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
 await page.waitForFunction(()=>window.__afterglow?.stage?.model,null,{timeout:90000});
 await page.evaluate(()=>window.__afterglow.stage.ready);
 assert.equal(await control(page, '[data-character="vixen"]').count(),1);
 await page.screenshot({path:folder+'/character-chooser.png'});
 await control(page, '[data-character="vixen"]').click();
 await page.waitForFunction(()=>window.__afterglow.stage.characterId==='vixen',null,{timeout:60000});
 
 await page.locator('#audio-file').setInputFiles('F:/justsomethin/assets/MP3s/Kesha - Blow (Cirkut Remix).mp3');
 await page.waitForFunction(()=>!window.__afterglow.isLive() && window.__afterglow.getAnalysis()?.duration>240,null,{timeout:120000});
 const stats=await page.evaluate(()=>{
  const {stage,getAnalysis,sampleAt}=window.__afterglow;let skinned=0,vertices=0,cel=0,materials=0;
  stage.model.traverse(o=>{if(o.isSkinnedMesh){skinned++;vertices+=o.geometry.attributes.position.count;}for(const m of(Array.isArray(o.material)?o.material:[o.material]))if(m){materials++;if(m.userData.afterglow_toon)cel++;}});
  let minFoot=Infinity;const poses=[];
  for(const t of[3,40,70,110,170,235]){
   stage.render(t,sampleAt(getAnalysis(),t));poses.push([...stage.rig.values()].flatMap(b=>b.node.quaternion.toArray()));
   for(const key of ['leftfoot','rightfoot'])minFoot=Math.min(minFoot,stage.rig.get(key).node.matrixWorld.elements[13]);
  }
  return {character:stage.characterId,bones:stage.rig.size,clips:stage.actions.length,skinned,vertices,materials,cel,minFoot,finite:poses.flat().every(Number.isFinite),movement:Math.max(...poses[0].map((v,i)=>Math.abs(v-poses[3][i]))),duration:getAnalysis().duration};
 });
 assert.equal(stats.clips,moveCatalog.length);assert.equal(stats.cel,stats.materials);assert.ok(stats.finite&&stats.movement>.05);assert.ok(stats.minFoot>-.08);assert.ok(stats.skinned>0);
 await page.setViewportSize({width:900,height:900});
 await page.evaluate(()=>{
  const style=document.createElement('style');style.textContent='body *{visibility:hidden!important}#stage-shell,#stage-shell canvas{visibility:visible!important}html,body{overflow:hidden!important;background:transparent!important}#stage-shell{position:fixed!important;inset:0!important;width:900px!important;height:900px!important;max-height:none!important;z-index:9999;border:0;border-radius:0;background:transparent!important}#stage-shell>:not(#stage),#stage-shell:after{display:none!important}';document.head.append(style);
  const s=window.__afterglow.stage;s.setOverlay(true);s.overlayPerformerOnly=true;s.settings.camera='locked';s.settings.finish='off';s.resize();
 });
 for(const t of[3,40,70]){
  await page.evaluate(t=>window.__afterglow.audio.seek(t),t);await page.waitForTimeout(250);
  await page.screenshot({path:folder+`/electron-${t}.png`,omitBackground:true});
 }
 assert.deepEqual(errors,[]);
 await writeFile(folder+'/electron-validation.json',JSON.stringify({stats,errors},null,2));console.log(JSON.stringify(stats,null,2));
}finally{await app.close();}
