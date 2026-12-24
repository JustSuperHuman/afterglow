import { _electron as electron } from 'playwright';
import { addDancer, control, dancerWindow, loadSong, setView } from './app-windows.mjs';
import assert from 'node:assert/strict';
import { mkdir, writeFile, readFile } from 'node:fs/promises';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [];
await mkdir('artifacts/quality', { recursive: true });
try {
  const first = await dancerWindow(app);
  first.on('pageerror', e => errors.push(e.message));
  await first.waitForFunction(() => window.__afterglow?.stage?.model); await first.evaluate(() => window.__afterglow.stage.ready);
  await loadSong(first); await first.waitForFunction(() => window.__afterglow.getAnalysis() && !window.__afterglow.isLive());
  assert.equal(await first.evaluate(() => window.__afterglow.stage.settings.quality), 'auto');
  await first.evaluate(() => window.__afterglow.stage.loadCharacter('grace'));
  await setView(first, 'desktop');
  const second = await addDancer(app, first, 'leon');
  second.on('pageerror', e => errors.push(e.message));
  await second.waitForFunction(() => window.__afterglow?.stage?.characterId === 'leon' && window.__afterglow.getAnalysis());
  const reports = [];
  for (const page of [first, second]) {
    await control(first, '#overlay-content').selectOption('performer'); await page.waitForFunction(() => window.__afterglow.stage.overlayPerformerOnly);
    const report = await page.evaluate(() => {
      const { stage: s, getAnalysis, sampleAt } = window.__afterglow;
      s.settings.camera = 'locked'; s.render(40, sampleAt(getAnalysis(),40));
      const director=s.director, frame=sampleAt(getAnalysis(),40); s.director=undefined;
      const gl=s.renderer.getContext(), w=gl.drawingBufferWidth,h=gl.drawingBufferHeight;
      const pixels=()=>{const p=new Uint8Array(w*h*4);gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,p);return p;};
      s.render(40,{...frame,energy:0,bass:0,impact:0,beatPosition:0});const a=pixels();
      s.render(40,{...frame,energy:1,bass:1,impact:1,beatPosition:36});const b=pixels();
      let changed=0, transparent=0;for(let i=0;i<a.length;i++){if(a[i]!==b[i])changed++;if(i%4===3&&a[i]===0)transparent++;}
      s.director=director;
      const maps=[]; s.model.traverse(o=>{for(const m of (Array.isArray(o.material)?o.material:[o.material])) if(m?.map) maps.push({anisotropy:m.map.anisotropy,width:m.map.image.width,height:m.map.image.height});});
      return {character:s.characterId,renderer:s.rendererName,viewport:[innerWidth,innerHeight],dpr:s.pipeline.heroRatio,samples:s.pipeline.hero.samples,shadow:s.key.shadow.mapSize.x,environment:!!s.scene.environment,bloom:s.bloom.enabled,rim:s.rim.visible,changedPixels:changed,transparent,total:w*h,maps,glError:gl.getError()};
    });
    assert.ok(report.dpr >= Math.min(2, Math.sqrt(16_000_000 / (report.viewport[0] * report.viewport[1]))));
    assert.equal(report.samples,4); assert.equal(report.shadow,4096); assert.ok(report.environment);
    assert.equal(report.bloom,false);assert.equal(report.rim,false);assert.equal(report.changedPixels,0);assert.equal(report.glError,0);
    assert.ok(report.transparent>report.total*.5);assert.ok(report.maps.some(m=>m.width>=4096||m.height>=4096));assert.ok(report.maps.every(m=>m.anisotropy>=8));
    await page.evaluate(()=>document.documentElement.classList.add('dancer-locked'));
    await page.screenshot({path:`artifacts/quality/${report.character}.png`,omitBackground:true});
    await page.evaluate(()=>document.documentElement.classList.remove('dancer-locked'));
    reports.push(report);
  }
  const alignment=JSON.parse(await readFile('artifacts/hand-alignment-after.json','utf8'));
  for(const r of alignment.rows.filter(r=>['grace','leon'].includes(r.id))) for(const side of r.target) assert.ok(side.wristBend<1,`${r.id}: bent neutral wrist`);
  await control(first, '#play').click();
  await first.waitForFunction(()=>window.__afterglow.audio.playing&&window.__afterglow.audio.time>1);
  // Measure actual GPU commands while both native windows keep rendering.
  for (const page of [first,second]) await page.evaluate(()=>{
    const s=window.__afterglow.stage, gl=s.renderer.getContext(), ext=gl.getExtension('EXT_disjoint_timer_query_webgl2');
    const original=s.render, pending=[], gpu=[],cpu=[], intervals=[];let previous=0,count=0;
    window.__qualityResult=undefined;
    s.render=function(...args){
      const now=performance.now();if(previous)intervals.push(now-previous);previous=now;
      const q=ext&&gl.createQuery();if(q)gl.beginQuery(ext.TIME_ELAPSED_EXT,q);
      const start=performance.now();original.apply(this,args);cpu.push(performance.now()-start);
      if(q){gl.endQuery(ext.TIME_ELAPSED_EXT);pending.push(q);}
      while(pending.length&&gl.getQueryParameter(pending[0],gl.QUERY_RESULT_AVAILABLE)){
        const done=pending.shift();if(!gl.getParameter(ext.GPU_DISJOINT_EXT))gpu.push(gl.getQueryParameter(done,gl.QUERY_RESULT)/1e6);gl.deleteQuery(done);
      }
      if(++count>=180){s.render=original;pending.forEach(q=>gl.deleteQuery(q));
        const stats=a=>{a=a.slice(20).sort((a,b)=>a-b);return a.length?{mean:a.reduce((a,b)=>a+b,0)/a.length,p95:a[Math.floor(a.length*.95)],samples:a.length}:null;};
        window.__qualityResult={character:s.characterId,viewport:[innerWidth,innerHeight],cpuMs:stats(cpu),gpuMs:stats(gpu),frameMs:stats(intervals),glError:gl.getError()};
      }
    };
  });
  const performance=[];
  for(const page of [first,second]){await page.waitForFunction(()=>window.__qualityResult,null,{timeout:60000});performance.push(await page.evaluate(()=>window.__qualityResult));}
  for(const p of performance){assert.equal(p.glError,0);assert.ok(p.frameMs.mean<40,'Dual-window renderer fell below 25 fps');}
  await control(first, '#overlay-content').selectOption('scene');
  await second.waitForFunction(()=>window.__afterglow.stage.rim.visible&&window.__afterglow.stage.bloom.enabled);
  // Quality changes release/recreate GPU attachments and propagate to dancer 2.
  await first.evaluate(()=>{const s=window.__afterglow.stage;s.settings.quality='balanced';s.resize();});
  await second.waitForFunction(()=>window.__afterglow.stage.settings.quality==='balanced');
  assert.equal(await second.evaluate(()=>window.__afterglow.stage.pipeline.hero.samples),0);
  await first.evaluate(()=>{const s=window.__afterglow.stage;s.settings.quality='ultra';s.resize();});
  await second.waitForFunction(()=>window.__afterglow.stage.pipeline.hero.samples===4);
  assert.deepEqual(errors,[]);
  const result={reports,performance,qualitySync:true,errors};
  await writeFile('artifacts/quality/verification.json',JSON.stringify(result,null,2));
  console.log(JSON.stringify({reports:reports.map(({maps,...r})=>({...r,textures:maps.length})),performance,errors}));
} finally {await app.close();}
