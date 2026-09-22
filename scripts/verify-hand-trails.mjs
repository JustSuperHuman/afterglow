import {_electron as electron} from 'playwright';
import assert from 'node:assert/strict';
import {mkdir,writeFile} from 'node:fs/promises';
const env={...process.env};delete env.ELECTRON_RUN_AS_NODE;
const app=await electron.launch({args:['.','--verify'],env});
await mkdir('artifacts/hand-trails',{recursive:true});
const errors=[];
try{
 const first=await app.firstWindow();first.on('pageerror',e=>errors.push(e.message));
 await first.waitForFunction(()=>window.__afterglow?.stage?.model);await first.evaluate(()=>window.__afterglow.stage.ready);
 await first.locator('#demo').click();await first.waitForFunction(()=>window.__afterglow.getAnalysis());
 await first.evaluate(()=>window.__afterglow.stage.loadCharacter('grace'));
 await first.locator('#overlay-open').click();const opened=app.waitForEvent('window');await first.locator('#overlay-add-dancer').click();const second=await opened;
 second.on('pageerror',e=>errors.push(e.message));await second.waitForFunction(()=>window.__afterglow?.stage?.characterId==='arissa'&&window.__afterglow.getAnalysis());
 await second.locator('#overlay-character').selectOption('leon');await second.waitForFunction(()=>window.__afterglow.stage.characterId==='leon');
 for(const page of [first,second]){
  assert.ok(await page.locator('#overlay-hand-trails').isChecked());
  await page.locator('#overlay-content').selectOption('performer');
 }
 await second.locator('#overlay-hand-trails').uncheck();assert.ok(await first.locator('#overlay-hand-trails').isChecked());
 for(const mode of ['soft','scene','performer']){
  await second.locator('#overlay-content').selectOption(mode);assert.equal(await second.locator('#overlay-hand-trails').isChecked(),false);
  assert.equal(await second.evaluate(()=>window.__afterglow.stage.overlayHandTrails),false);
 }
 await second.locator('#overlay-hand-trails').check();await first.locator('#overlay-stagger').check();
 await first.locator('#overlay-clean').click();
 const reports=[];
 for(const page of [first,second]){
  await page.waitForFunction(()=>document.documentElement.classList.contains('overlay-clean'));
  const report=await page.evaluate(()=>{
   const {stage:s,sampleAt,getAnalysis}=window.__afterglow;
   s.settings.camera='locked';s.settings.layers.foreground=false;
   for(let i=0;i<=45;i++){const t=40+i/60;s.render(t,{...sampleAt(getAnalysis(),t),motionEnergy:1});}
   const time=40.75,frame={...sampleAt(getAnalysis(),time),motionEnergy:1};
   const gl=s.renderer.getContext(),w=gl.drawingBufferWidth,h=gl.drawingBufferHeight;
   const on=new Uint8Array(w*h*4),off=new Uint8Array(w*h*4);gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,on);
   const active=s.handTrailLayer.visible&&s.handTrails.every(t=>t.line.visible);
   const tips=s.handTrails.map((trail,i)=>{
    const hand=s.rig.get(i?'righthand':'lefthand').node.getWorldPosition(s.camera.position.clone());
    return trail.samples.at(-1).point.distanceTo(hand);
   });
   s.overlayHandTrails=false;s.render(time,frame);gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,off);
   let changed=0,isolated=0,badAlpha=0;
   for(let i=0;i<on.length;i+=4){
    if(Math.abs(on[i]-off[i])+Math.abs(on[i+1]-off[i+1])+Math.abs(on[i+2]-off[i+2])+Math.abs(on[i+3]-off[i+3])>3)changed++;
    if(off[i+3]===0&&on[i+3]>2)isolated++;
    if(Math.max(on[i],on[i+1],on[i+2])>on[i+3]+1)badAlpha++;
   }
   s.overlayHandTrails=true;s.render(time,frame);
   const paused=s.handTrails.map(t=>t.samples.length);s.render(time,frame);const stable=JSON.stringify(paused)===JSON.stringify(s.handTrails.map(t=>t.samples.length));
   s.render(3,{...sampleAt(getAnalysis(),3),motionEnergy:1});const seekReset=s.handTrails.every(t=>t.samples.length===1);
   return {character:s.characterId,active,changed,isolated,badAlpha,tips,stable,seekReset,cleanLighting:!s.rim.visible&&!s.bloom.enabled,otherEffectsHidden:!s.foreground.visible&&!s.portal.visible&&!s.geometryLayer.visible&&!s.atmosphere.visible,glError:gl.getError()};
  });
  assert.ok(report.active);assert.ok(report.changed>10,JSON.stringify(report));assert.ok(report.isolated>5,JSON.stringify(report));
  assert.equal(report.badAlpha,0);assert.ok(report.tips.every(d=>d<1e-7));assert.ok(report.stable&&report.seekReset&&report.cleanLighting&&report.otherEffectsHidden);assert.equal(report.glError,0);reports.push(report);
 }
 assert.deepEqual(errors,[]);await writeFile('artifacts/hand-trails/results.json',JSON.stringify({reports,independentToggle:true,presetChoicePreserved:true,cleanCapture:true,errors},null,2));console.log(JSON.stringify({reports,errors}));
}finally{await app.close();}
