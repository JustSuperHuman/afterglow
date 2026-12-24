import {_electron as electron} from 'playwright';
import { control, dancerWindow, loadSong, setView } from './app-windows.mjs';
import {mkdir,writeFile} from 'node:fs/promises';
import assert from 'node:assert/strict';
const env={...process.env};delete env.ELECTRON_RUN_AS_NODE;
const app=await electron.launch({args:['.','--verify'],env});
const label=process.argv[2]??'before';await mkdir('artifacts/face',{recursive:true});
const errors=[];
try {
 const page=await dancerWindow(app);page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});await page.waitForFunction(()=>window.__afterglow?.stage?.model);await page.evaluate(()=>window.__afterglow.stage.ready);
 await loadSong(page);await page.waitForFunction(()=>window.__afterglow.getAnalysis());
 await setView(page, 'desktop');
 await app.evaluate(({BrowserWindow})=>BrowserWindow.getAllWindows().find(w=>!/controls=1|about:blank/.test(w.webContents.getURL())).setBounds({x:40,y:40,width:800,height:800}));
 await control(page, '#overlay-content').selectOption('performer');
 await page.evaluate(()=>document.documentElement.classList.add('dancer-locked'));
 await page.evaluate(id=>window.__afterglow.stage.loadCharacter(id),process.argv.includes('--leon')?'leon':'grace');
 const materials=await page.evaluate(()=>{
  const s=window.__afterglow.stage;s.settings.camera='locked';s.render(3,window.__afterglow.sampleAt(window.__afterglow.getAnalysis(),3));s.render=()=>{};
  window.__faceRender=(angle)=>{const p=s.head.getWorldPosition(s.camera.position.clone());s.camera.fov=28;s.camera.position.copy(p).add({x:Math.sin(angle)*1.15,y:.04,z:Math.cos(angle)*1.15});s.camera.lookAt(p.x,p.y+.01,p.z);s.camera.updateProjectionMatrix();s.portrait(s.camera);};
  const m=[];s.model.traverse(o=>{if(o.material)for(const a of (Array.isArray(o.material)?o.material:[o.material]))m.push({mesh:o.name,name:a.name,surface:a.userData.afterglow_surface,map:!!a.map,alpha:a.alphaTest,transparent:a.transparent,depthWrite:a.depthWrite,opacity:a.opacity});});return m;
 });
 for(const [name,angle] of [['front',0],['left',-.55],['right',.55]]){await page.evaluate(a=>window.__faceRender(a),angle);await page.screenshot({path:`artifacts/face/${label}-${name}.png`,omitBackground:true});}
 await writeFile(`artifacts/face/${label}-materials.json`,JSON.stringify(materials,null,2));
 if(label==='final'){
  const eyes=materials.filter(m=>m.surface==='eye');assert.equal(eyes.length,2);assert.ok(eyes.every(m=>m.map&&!m.transparent));
  const hair=materials.find(m=>m.surface==='hair');assert.ok(hair.map&&hair.alpha>0&&!hair.transparent&&hair.depthWrite);
  assert.ok(materials.filter(m=>m.surface==='eye-shell').every(m=>m.transparent&&!m.depthWrite));
  const pixels=await page.evaluate(()=>{window.__faceRender(0);const gl=window.__afterglow.stage.renderer.getContext(),data=new Uint8Array(gl.drawingBufferWidth*gl.drawingBufferHeight*4);gl.readPixels(0,0,gl.drawingBufferWidth,gl.drawingBufferHeight,gl.RGBA,gl.UNSIGNED_BYTE,data);let fringes=0;for(let i=0;i<data.length;i+=4)if(Math.max(data[i],data[i+1],data[i+2])>data[i+3]+1)fringes++;return{fringes,error:gl.getError()};});
  assert.equal(pixels.error,0);assert.equal(pixels.fringes,0);assert.deepEqual(errors,[]);
  await writeFile('artifacts/face/verification.json',JSON.stringify({eyes:eyes.length,hair,pixels,errors},null,2));
 }
}finally{await app.close();}
