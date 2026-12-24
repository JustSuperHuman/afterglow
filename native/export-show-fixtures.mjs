import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {gunzipSync} from 'node:zlib';
import {crewSchedule,crewPose,ensembleCue} from '../src/marshmallow.mjs';
import {planShow,sampleShow} from '../src/show.mjs';
import {sampleColors} from '../src/colors.mjs';
const bpm=128,period=60/bpm;
const data={bpm,offset:0,duration:420,cues:[30,70,110,150,190,250,310,370].map(time=>({type:'impact',time,strength:1})),phrases:Array.from({length:110},(_,i)=>({start:i*16*period,end:(i+1)*16*period,kind:['intro','groove','build','drop','break'][i%5],energy:.3+.7*Math.abs(Math.sin(i*1.7))})),builds:[],beats:[]};
const moves=JSON.parse(gunzipSync(await readFile(new URL('../assets/public/motions/group.json.gz',import.meta.url))));
const available=[0,1,2,3,4,5,6],schedule=crewSchedule(data,available,moves),show=planShow(data);
const obstacles=[{x:0,z:0,r:.6},{x:-1.75,z:-1.05,r:.55,backup:true},{x:1.75,z:-1.05,r:.55,backup:true}];
const frames=[];for(let time=0;time<420;time+=.371){const frame={beat:.2,beatPosition:time/period};frames.push({time,poses:crewPose(time,schedule,frame,obstacles),ensemble:ensembleCue(time,schedule),show:sampleShow(show,time),colors:sampleColors([[.1,.4,.8],[.9,.2,.3],[.7,.8,.2]],frame.beatPosition)});}
await mkdir(new URL('./artifacts/fixtures/',import.meta.url),{recursive:true});await writeFile(new URL('./artifacts/fixtures/show.json',import.meta.url),JSON.stringify({data,available,windows:schedule.windows.map(({kind,start,end,cast})=>({kind,start,end,cast})),stints:schedule.stints,frames}));
console.log(`${frames.length} show checkpoints, ${schedule.windows.length} crew gags: ${[...new Set(schedule.windows.map(w=>w.kind))]}`);
