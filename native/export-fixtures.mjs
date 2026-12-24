import { mkdir,writeFile } from 'node:fs/promises';
import { analyze,sampleAt } from '../src/analysis.mjs';
import { synthTrack,festival,rate } from '../tests/synth.mjs';
import { LiveAnalyzer } from '../src/live.mjs';
await mkdir(new URL('./artifacts/fixtures/',import.meta.url),{recursive:true});
for(const [name,samples] of [['silence',new Float32Array(rate*8)],['festival-128',synthTrack(festival,{bpm:128}).samples],['festival-100',synthTrack(festival,{bpm:100}).samples]]){
 const data=analyze(samples,rate);
 const frames=Array.from({length:12},(_,i)=>sampleAt(data,data.duration*i/12));
 await writeFile(new URL(`./artifacts/fixtures/${name}.f32`,import.meta.url),Buffer.from(samples.buffer,samples.byteOffset,samples.byteLength));
 await writeFile(new URL(`./artifacts/fixtures/${name}.json`,import.meta.url),JSON.stringify({bpm:data.bpm,offset:data.offset,confidence:data.confidence,drops:data.drops,builds:data.builds,frames},(_,value)=>ArrayBuffer.isView(value)?Array.from(value):value));
 console.log(`${name}: ${data.bpm} BPM, ${data.drops.length} drops`);
 const live=new LiveAnalyzer(), checkpoints=[];let last=0;
 for(let i=0;i<samples.length;i+=110){live.push(samples.subarray(i,i+110));if(Math.floor(live.time/4)>last){last=Math.floor(live.time/4);const d=live.snapshot();checkpoints.push({samples:Math.min(samples.length,i+110),time:live.time,bpm:d.bpm,offset:d.offset,session:d.session,drops:d.drops,builds:d.builds,expected:d.expected,frame:sampleAt(d,Math.max(0,live.time-.1))});}}
 await writeFile(new URL(`./artifacts/fixtures/${name}.live.json`,import.meta.url),JSON.stringify({checkpoints},(_,value)=>ArrayBuffer.isView(value)?Array.from(value):value));
}
