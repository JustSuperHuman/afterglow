import { _electron as electron } from 'playwright';
import { dancerWindow, loadSong } from './app-windows.mjs';
import { mkdir, writeFile } from 'node:fs/promises';
const env={...process.env};delete env.ELECTRON_RUN_AS_NODE;
await mkdir('artifacts/rigs/previews',{recursive:true});
const app=await electron.launch({args:['.','--verify'],env,timeout:60000});
try {
 const page=await dancerWindow(app);
 await page.waitForFunction(()=>window.__afterglow?.stage?.model,null,{timeout:60000});
 await page.evaluate(()=>window.__afterglow.stage.ready);
 await loadSong(page);await page.waitForFunction(()=>window.__afterglow.getAnalysis(),null,{timeout:120000});
 await page.setViewportSize({width:600,height:800});
 await page.evaluate(()=>{
  const style=document.createElement('style');style.textContent='body *{visibility:hidden!important}#stage-shell,#stage-shell canvas{visibility:visible!important}html,body{overflow:hidden!important;background:transparent!important}#stage-shell{position:fixed!important;inset:0!important;width:600px!important;height:800px!important;max-height:none!important;z-index:9999;border:0;border-radius:0;background:transparent!important}#stage-shell>:not(#stage){display:none!important}#stage-shell:after{display:none!important}';document.head.append(style);
  const s=window.__afterglow.stage;s.setOverlay(true);s.overlayPerformerOnly=true;s.settings.camera='locked';s.resize();
 });
 const reports=[];
 for(const id of (process.env.AFTERGLOW_CANDIDATES?.split(',')??['samus','mario','hornet'])){
  await page.evaluate(async id=>{
   const bytes=await (await fetch(`./models/${id}.glb`)).arrayBuffer();await window.__afterglow.stage.importModel(new File([bytes],`${id}.glb`));
  },id);
  if(process.env.AFTERGLOW_NO_SHADOWS) await page.evaluate(()=>window.__afterglow.stage.model.traverse(o=>{o.castShadow=false;o.receiveShadow=false;}));
  if(process.env.AFTERGLOW_NO_CORNEA) await page.evaluate(()=>window.__afterglow.stage.model.traverse(o=>{if(o.isMesh && /cor[ nm]ea/i.test(o.name))o.visible=false;}));
  if(process.env.AFTERGLOW_NO_LIDS) await page.evaluate(()=>window.__afterglow.stage.model.traverse(o=>{if(o.isMesh && (Array.isArray(o.material)?o.material:[o.material]).some(m=>/Eyelids/.test(m.name)))o.visible=false;}));
  const report=await page.evaluate(()=>{const s=window.__afterglow.stage;const materials=[];s.model.traverse(o=>{if(o.isMesh&&/eye|cor/i.test(o.name))materials.push({name:o.name,visible:o.visible,materials:(Array.isArray(o.material)?o.material:[o.material]).map(m=>({name:m.name,opacity:m.opacity,extras:m.userData}))});});return {bones:s.rig.size,clips:s.actions.length,materials,error:s.modelError}});
  for(const time of [3,40,70]){
   await page.evaluate(t=>window.__afterglow.audio.seek(t),time);
   await page.waitForTimeout(200);
   await page.locator('#stage-shell').screenshot({path:`artifacts/rigs/previews/${id}-${time}.png`,omitBackground:true});
   if(time===3) await page.locator('#stage-shell').screenshot({path:`assets/public/models/thumbs/${id}.png`,omitBackground:true});
  }
  reports.push({id,...report});console.log(JSON.stringify({id,...report}));
 }
 await writeFile('artifacts/rigs/preview-check.json',JSON.stringify(reports,null,2));
}finally{await app.close();}
