import { _electron as electron } from 'playwright';
import { dancerWindow } from './app-windows.mjs';
import { writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env });
try {
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().forEach(w => w.hide()));
  const page = await dancerWindow(app); await page.waitForFunction(() => window.__afterglow?.stage?.model); await page.evaluate(() => window.__afterglow.stage.ready);
  const gpu = await page.evaluate(() => window.desktop.gpu());
  const rows = [];
  for (const id of ['grace', 'leon', 'arissa']) {
    await page.evaluate(id => window.__afterglow.stage.loadCharacter(id), id);
    rows.push(await page.evaluate(() => {
      const s = window.__afterglow.stage;
      const inspect = (rig) => {
        for (const b of rig.values()) { b.node.quaternion.copy(b.rotation); b.node.position.copy(b.position); }
        const rows = [];
        for (const side of ['left', 'right']) {
          const names = ['forearm', 'hand', 'handmiddle1', 'handindex1', 'handpinky1'];
          const p = Object.fromEntries(names.map(n => { const b=rig.get(side+n); b.node.updateWorldMatrix(true,false); return [n, b.node.matrixWorld.elements.slice(12,15)]; }));
          const norm = v => { const l=Math.hypot(...v); return v.map(x=>x/l); };
          const sub = (a,b)=>a.map((x,i)=>x-b[i]);
          const arm=norm(sub(p.hand,p.forearm)), palm=norm(sub(p.handmiddle1,p.hand));
          rows.push({ side, p, arm, palm, wristBend: Math.acos(Math.max(-1,Math.min(1,arm.reduce((a,x,i)=>a+x*palm[i],0))))*180/Math.PI });
        }
        return rows;
      };
      const target = inspect(s.rig), source = inspect(s.danceSources[4].rig);
      const bend = (rig, side) => {
        const p = ['forearm','hand','handmiddle1'].map(name => {const b=rig.get(side+name).node; b.updateWorldMatrix(true,false);return b.matrixWorld.elements.slice(12,15);});
        const a=p[1].map((v,i)=>v-p[0][i]),b=p[2].map((v,i)=>v-p[1][i]);
        return Math.acos(Math.max(-1,Math.min(1,a.reduce((v,x,i)=>v+x*b[i],0)/Math.hypot(...a)/Math.hypot(...b))))*180/Math.PI;
      };
      const motions=[];
      for(let n=0;n<s.danceSources.length;n++){
        const {clip,rig}=s.danceSources[n];let maxError=0;
        const tracks=clip.tracks.map(track=>{const split=track.name.lastIndexOf('.'),name=track.name.slice(0,split),bone=[...rig.values()].find(b=>b.node.name===name);return {bone,property:track.name.slice(split+1),sample:track.createInterpolant()};});
        for(let f=0;f<=30;f++){
          for(const b of rig.values()){b.node.quaternion.copy(b.rotation);b.node.position.copy(b.position);}
          const time=clip.duration*f/30;
          for(const t of tracks)if(t.bone&&['quaternion','position'].includes(t.property))t.bone.node[t.property].fromArray(t.sample.evaluate(time));
          s.director.profiles[n].sampler.exact(time,s.director.first);s.director.apply(s.director.first);
          for(const side of ['left','right'])maxError=Math.max(maxError,Math.abs(bend(s.rig,side)-bend(rig,side)));
        }
        motions.push({clip:clip.name,maxWristBendDifference:maxError});
      }
      return { id:s.characterId, target, source, motions, renderer:s.rendererName, dpr:s.pipeline.heroRatio, samples:s.pipeline.hero.samples };
    }));
  }
  await writeFile(`artifacts/hand-alignment-${process.argv.includes('--after') ? 'after' : 'before'}.json`,JSON.stringify({rows,gpu},null,2)); console.log(JSON.stringify(rows));
  if(process.argv.includes('--after'))for(const row of rows.filter(r=>['grace','leon'].includes(r.id))){
    assert.ok(row.target.every(hand=>hand.wristBend<1),'Neutral wrists must align with the forearm');
    assert.ok(row.motions.every(m=>m.maxWristBendDifference<20),'Retargeted wrist bend diverges from the mocap');
  }
} finally {await app.close();}
