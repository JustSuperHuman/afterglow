import {_electron as electron} from 'playwright';
import {addDancer,control,dancerWindow,loadSong,setView} from './app-windows.mjs';
// AFTERGLOW_HIDDEN=1 checks stacking and focus only: what the screen shows needs windows that can be seen.
const hidden=process.env.AFTERGLOW_HIDDEN==='1';
import assert from 'node:assert/strict';
import {writeFile,mkdir} from 'node:fs/promises';
const env={...process.env};delete env.ELECTRON_RUN_AS_NODE;
const app=await electron.launch({args:['.','--verify'],env});
await mkdir('artifacts/topmost',{recursive:true});
try {
 const first=await dancerWindow(app);await first.waitForFunction(()=>window.__afterglow?.stage?.model);await first.evaluate(()=>window.__afterglow.stage.ready);
 await loadSong(first);await first.waitForFunction(()=>!window.__afterglow.isLive() && window.__afterglow.getAnalysis());
 await app.evaluate(({globalShortcut})=>{const register=globalShortcut.register.bind(globalShortcut);globalShortcut.register=(key,callback)=>{globalThis.recoverTopmost=callback;return register(key,callback);};});
 await setView(first,'desktop');const second=await addDancer(app,first,'vixen');
 await second.waitForFunction(()=>window.__afterglow?.stage?.characterId==='vixen'&&window.__afterglow.getAnalysis());
 await control(first,'#overlay-content').selectOption('performer');await second.waitForFunction(()=>window.__afterglow.stage.overlayPerformerOnly);
 await control(first,'#lock-dancer').check();
 await second.waitForFunction(()=>document.documentElement.classList.contains('dancer-locked'));
 const frameRects=await Promise.all([first,second].map(p=>p.evaluate(()=>window.desktop.windowMode()).then(s=>s.frame)));
 await app.evaluate(async({BrowserWindow,screen},frames)=>{
  globalThis.frameRects=frames;
  globalThis.dancers=BrowserWindow.getAllWindows().filter(w=>!/controls=1|about:blank/.test(w.webContents.getURL())).sort((a,b)=>a.id-b.id);
  const display=screen.getDisplayMatching(dancers[0].getBounds());
  globalThis.cover=new BrowserWindow({...display.workArea,frame:false,backgroundColor:'#208060',webPreferences:{sandbox:true}});
  await cover.loadURL('data:text/html,<html style="background:%23208060"><body>Capture foreground test</body></html>');
 },frameRects);
 const reports=[];
 for(const mode of ['focused','topmost','maximized','fullscreen','repair']){
  await app.evaluate(({},mode)=>{
   if(mode==='topmost')cover.setAlwaysOnTop(true,'screen-saver');
   if(mode==='maximized')cover.maximize();
   if(mode==='fullscreen')cover.setFullScreen(true);
   if(mode==='repair')dancers.forEach(w=>w.setAlwaysOnTop(false));
   cover.show();cover.focus();cover.moveTop();
  },mode);
  await first.waitForTimeout(800);
  const report=await app.evaluate(async({desktopCapturer,screen})=>{
   const display=screen.getDisplayMatching(dancers[0].getBounds());
   const sources=await desktopCapturer.getSources({types:['screen'],thumbnailSize:{width:display.size.width*display.scaleFactor,height:display.size.height*display.scaleFactor}});
   const source=sources.find(s=>s.display_id===String(display.id));const ratio=source.thumbnail.getSize().width/display.size.width;
   return {foregroundKeptFocus:cover.isFocused(),dancers:dancers.map((w,i)=>{
    const canvas=w.getBounds(),f=frameRects[i],b={x:canvas.x+f.x,y:canvas.y+f.y,width:f.width,height:f.height},img=source.thumbnail.crop({x:Math.round((b.x-display.bounds.x)*ratio),y:Math.round((b.y-display.bounds.y)*ratio),width:Math.round(b.width*ratio),height:Math.round(b.height*ratio)}),pixels=img.getBitmap();let nonBackground=0;
    for(let i=0;i<pixels.length;i+=4)if(Math.abs(pixels[i]-96)>10||Math.abs(pixels[i+1]-128)>10||Math.abs(pixels[i+2]-32)>10)nonBackground++;
    return {top:w.isAlwaysOnTop(),focusable:w.isFocusable(),focused:w.isFocused(),nonBackground,total:pixels.length/4,png:img.toPNG().toString('base64')};
   })};
  });
  for(const [i,w] of report.dancers.entries()){
   await writeFile(`artifacts/topmost/${mode}-${i+1}.png`,Buffer.from(w.png,'base64'));delete w.png;
   assert.equal(w.top,true);assert.equal(w.focusable,false);assert.equal(w.focused,false);
   if(!hidden)assert.ok(w.nonBackground>1000&&w.nonBackground<w.total*.5,`${mode}: dancer ${i+1} is covered or transparency failed: ${JSON.stringify(w)}`);
  }
  if(!hidden)assert.equal(report.foregroundKeptFocus,true);reports.push({mode,...report});
 }
 await app.evaluate(()=>{cover.destroy();globalThis.recoverTopmost();});
 await first.waitForFunction(()=>!document.documentElement.classList.contains('dancer-locked'));
 assert.ok(await app.evaluate(()=>dancers.every(w=>w.isFocusable())));
 await setView(first,'stage');
 assert.equal(await app.evaluate(()=>dancers[0].isAlwaysOnTop()),false);
 await first.waitForTimeout(500);assert.equal(await app.evaluate(()=>dancers[0].isAlwaysOnTop()),false);
 await writeFile('artifacts/topmost/verification.json',JSON.stringify(reports,null,2));console.log(JSON.stringify(reports));
}finally{await app.close();}
