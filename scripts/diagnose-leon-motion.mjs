import { _electron as electron } from 'playwright';
import { dancerWindow, loadSong } from './app-windows.mjs';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env });
try {
 const page = await dancerWindow(app); await page.waitForFunction(() => window.__afterglow?.stage?.model); await page.evaluate(() => window.__afterglow.stage.ready);
 await loadSong(page); await page.waitForFunction(() => window.__afterglow.getAnalysis()); await page.evaluate(() => window.__afterglow.stage.loadCharacter('leon'));
 console.log(JSON.stringify(await page.evaluate(() => {
  const { stage, getAnalysis, sampleAt } = window.__afterglow, d = stage.director, data = getAnalysis(), index = d.keys.indexOf('hips');
  const options = { style: stage.settings.danceStyle, complexity: stage.settings.complexity, fluidity: stage.settings.fluidity, pace: stage.settings.dancePace, jointSync: stage.settings.jointSync };
  const report=[];
  for (const time of [160.2666666667, 163.4416666667,163.8666666667]) {
   const rows=[];
   for (const t of [time-1/120,time]) {
    const frame=sampleAt(data,t); d.update(t,frame,options);
    const segments=d.sequence.filter(s=>Math.abs(s.start-t)<4 || s.start<t&&s.end>t);
    rows.push({t,beat:frame.beatPosition,hip:stage.rig.get('hips').node.quaternion.toArray(),segments:segments.map(s=>({index:s.index,start:s.start,end:s.end,motion:s.motion,label:s.label,upperWeight:s.upperWeight})),
     samples:segments.map(s=>{const pose={q:d.first.q.slice(),p:d.first.p.slice()};d.sampleSegment(s,frame.beatPosition,pose);return{index:s.index,hip:Array.from(pose.q.slice(index*4,index*4+4))}})});
   }
   report.push(rows);
  }return report;
 })));
} finally {await app.close();}
