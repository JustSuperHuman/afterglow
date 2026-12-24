import { _electron as electron } from 'playwright';
import { dancerWindow, loadSong } from './app-windows.mjs';
import { writeFile } from 'node:fs/promises';
const env={...process.env}; delete env.ELECTRON_RUN_AS_NODE;
const app=await electron.launch({args:['.','--verify'],env});
try {const page=await dancerWindow(app); page.on('pageerror',e=>console.log('ERROR',e.message));page.on('console',m=>{if(m.type()==='error')console.log('CONSOLE',m.text())});
await page.waitForFunction(()=>window.__afterglow?.stage?.model||window.__afterglow?.stage?.modelError,null,{timeout:60000});await page.evaluate(()=>window.__afterglow.stage.ready);console.log('bank ready');
await loadSong(page);await page.waitForFunction(()=>window.__afterglow.getAnalysis()?.choreography?.length>0,null,{timeout:90000});
const report=await page.evaluate(()=>{const {stage,audio,getAnalysis,sampleAt}=window.__afterglow;const d=getAnalysis();const seq=stage.director.sequence;const poses=[];for(const t of [3,25,35,38.5,39.5,42,45,55,70,90,110,150,155,175,198]){stage.render(t,sampleAt(d,t));poses.push({t,state:stage.danceState,ground:stage.performer.position.y,head:stage.rig.get('head').node.matrixWorld.elements.slice(12,15)});}return {clips:stage.actions.length,profiles:stage.director.profiles.map(p=>({id:p.id,beats:p.beats,ground:p.ground})),sequence:seq,poses,cues:d.cues};});
console.log(JSON.stringify(report.poses));await writeFile('artifacts/choreography-initial.json',JSON.stringify(report,null,2));
for (const t of [3,35,39,45,70]){await page.evaluate(t=>window.__afterglow.audio.seek(t),t);await page.waitForTimeout(80);await page.locator('#stage-shell').screenshot({path:`artifacts/routine-${t}.png`});}
await page.screenshot({path:'artifacts/choreography-studio.png'});
}finally{await app.close()}
