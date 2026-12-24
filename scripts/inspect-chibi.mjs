import { _electron as electron } from 'playwright';
import { dancerWindow } from './app-windows.mjs';
import { writeFile } from 'node:fs/promises';
const env={...process.env};delete env.ELECTRON_RUN_AS_NODE;
const app=await electron.launch({args:['.'],env});
try {const page=await dancerWindow(app);await page.waitForFunction(()=>window.__afterglow?.stage?.model);await page.evaluate(()=>window.__afterglow.stage.ready);await page.locator('#model-file').setInputFiles('assets/public/models/chibi-dance.glb');await page.waitForFunction(()=>document.querySelector('#toast').textContent==='Character loaded.');
await page.screenshot({path:'artifacts/chibi-original.png'});
const bones=await page.evaluate(()=>{const {stage}=window.__afterglow;stage.mixer.stopAllAction();stage.model.traverse(o=>{if(o.isSkinnedMesh)o.skeleton.pose()});stage.model.updateMatrixWorld(true);return [...stage.rig.entries()].map(([name,{node}])=>[node.name,...Array.from(node.matrixWorld.elements).slice(12,15)]);});
await writeFile('artifacts/chibi-bones.json',JSON.stringify(bones,null,2));console.log(bones);
}finally{await app.close()}
