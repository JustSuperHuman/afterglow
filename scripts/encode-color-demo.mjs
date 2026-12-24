// Assemble the two synchronized, premultiplied BGRA streams from ColorComparison.
import { closeSync, mkdirSync, openSync, readFileSync, readSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { join } from 'node:path';
import sharp from 'sharp';

const work = 'artifacts/color-finish';
const output = 'assets/characters/exports/Color review';
mkdirSync(output, { recursive: true });
const mark = readFileSync('assets/characters/shared/brand/justgains-mark.svg', 'utf8').match(/ d="([^"]+)"/)[1];
const chapters = ['Lateral raise', 'Hammer curl', 'Overhead press', 'Hip and knee flexion', 'Front squat'];
const gold = '#ffcf39';
const ink = '#141921';
const side = 1200;
const points = 240;
const src = side*side*4;
const raw = { width: side, height: side, channels: 4 };
const size = 960;
const header = 120;

async function studio(name, chapter, alone=false) {
  const width = alone?size:2*size;
  const svg = `<svg width="${width}" height="1080" viewBox="0 0 ${width} 1080" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <linearGradient id="wall" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="#647380"/><stop offset="0.72" stop-color="#a4afb4"/><stop offset="1" stop-color="#bbc2c5"/>
      </linearGradient>
      <radialGradient id="pool" cx=".5" cy=".43" r=".65">
        <stop offset="0" stop-color="#e2e6e8" stop-opacity=".41"/><stop offset="1" stop-color="#fbfcff" stop-opacity="0"/>
      </radialGradient>
    </defs>
    <rect width="${width}" height="1080" fill="${ink}"/>
    <path fill="${gold}" fill-rule="evenodd" transform="translate(43,28) scale(1.66)" d="${mark}"/>
    <g font-family="Segoe UI, sans-serif">
    <text x="118" y="77" fill="#fafbf9" font-size="48" font-weight="700">${name}</text>
    <path stroke="#545d68" stroke-width="2" d="M376,36 v48"/>
    <text x="416" y="75" font-size="${alone?33:40}" font-weight="500" fill="#d9dee5">${chapters[chapter]}</text>
    ${alone?'':`<text x="1530" y="70" font-weight="600" font-size="26" fill="#ebedf0">0${chapter+1} / 05</text>
      ${chapters.map((_,i)=>`<rect x="${1652+i*47}" y="56" width="38" height="7" rx="3.5" fill="${i<=chapter?gold:'#48505c'}"/>`).join('')}`}
    ${(alone?['']:['BEFORE','AFTER']).map((label,i)=>`<g transform="translate(${i*size},${header})">
      <rect width="960" height="960" fill="url(#wall)"/><rect width="960" height="960" fill="url(#pool)"/>
      ${label?`<rect x="36" y="34" width="${i?148:174}" height="57" rx="10" fill="${i?gold:ink}"/>
        <text x="${i?110:123}" y="72" text-anchor="middle" letter-spacing="2.6" font-size="26" font-weight="700" fill="${i?ink:'#ffffff'}">${label}</text>`:''}
    </g>`).join('')}</g></svg>`;
  return sharp(Buffer.from(svg)).ensureAlpha().raw().toBuffer();
}

function encoder(file,width) {
  return spawn('ffmpeg',['-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgba',
    '-video_size',width+'x1080','-framerate','24','-i','-','-an','-vf','scale=out_color_matrix=bt709,format=yuv420p',
    '-c:v','libx264','-crf','14','-preset','medium','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
    '-movflags','+faststart',file],{stdio:['pipe','ignore','inherit'],windowsHide:true});
}

function contact(frame,w,panel,pixels){
  // Locate each sole on the rendered silhouette, including foreshortening.
  for (let foot=0;foot<2;foot++) {
    const x0=foot*480;
    let y=959;
    while(y>680) {
      let found=false;
      for(let x=x0;x<x0+480;x++) if(pixels[(y*960+x)*4+3]>200) {found=true;break;}
      if(found)break;
      y--;
    }
    if(y<=680||y>953)continue;
    let min=x0+480,max=x0;
    for(let k=y-18;k<=y;k++)for(let x=x0;x<x0+480;x++){
      if(pixels[(k*960+x)*4+3]>200){min=Math.min(min,x);max=Math.max(max,x);}
    }
    let radius=(max-min)*.6+10;
    for(let k=y-47;k<=Math.min(959,y+47);k++)for(let x=0;x<960;x++){
      const d=Math.pow((x-(min+max)/2)/radius,2)+Math.pow((k-y+1)/9,2);
      const gain=1-.31*Math.exp(-d)-.19*Math.exp(-d*.12);
      const i=((k+header)*w+panel*size+x)*4;
      for(let c=0;c<3;c++)frame[i+c]=Math.round(frame[i+c]*gain);
    }
  }
}

function composite(frame, w, panel, pixels) {
  for(let y=0;y<size;y++){
    let j = ((y+header)*w+panel*size)*4;
    for(let k=y*size*4;k<(y+1)*size*4;k+=4,j+=4){
      const inv=1-pixels[k+3]/255;
      if(inv===1) continue;
      for(let c=0;c<3;c++) frame[j+c]=Math.min(255,Math.round(pixels[k+2-c]+inv*frame[j+c]));
    }
  }
}

async function encode(who) {
  const base=join(work,'demo',who);
  const name=who==='mr-color'?'Mr Color':'Ms Color';
  const files=['before','after'].map(tag=>openSync(join(base,tag+'.bgra'),'r'));
  const preview=process.argv.includes('--preview');
  const streams=preview?[]:[encoder(join(output,name+' - Before and After.mp4'),1920),encoder(join(output,name+' - Updated.mp4'),960)];
  const endings=streams.map(p=>once(p,'close'));
  const input=Buffer.alloc(src);
  const shots=[];
  for(let c=0;c<chapters.length;c++){
    const backgrounds=await Promise.all([studio(name,c),studio(name,c,true)]);
    for(let f=c*48;f<(c+1)*48;f++){
      if(preview&&f%48!==0&&f%48!==25) continue;
      const [pair,solo]=backgrounds.map(v=>Buffer.from(v));
      for(let i=0;i<2;i++){
        if(readSync(files[i],input,0,src,f*src)!==src) throw Error('Incomplete comparison');
        // Native pixels are already premultiplied. Resize RGB and coverage together.
        const pixels=await sharp(input,{raw:{...raw,premultiplied:true}}).resize(size,size,{kernel:'lanczos3'})
          .raw().toBuffer();
        for(let k=0;k<pixels.length;k+=4){
          if(pixels[k+3]===255)continue;
          for(let c=0;c<3;c++)pixels[k+c]=Math.round(pixels[k+c]*pixels[k+3]/255);
        }
        if(c===4){
          contact(pair,1920,i,pixels);
          if(i)contact(solo,960,0,pixels);
        }
        composite(pair,1920,i,pixels);
        if(i) composite(solo,960,0,pixels);
      }
      // Keep the caption above the silhouette through overhead poses.
      for (let i=0;i<2;i++) for(let y=34;y<91;y++) {
        const dy=Math.max(0,43.5-y,y-80.5);
        const cut=Math.round(10-Math.sqrt(100-dy*dy));
        const start=((header+y)*1920+i*size+36+cut)*4;
        backgrounds[0].copy(pair,start,start,start+4*((i?148:174)-cut*2));
      }
      for(let y=header;y<1080;y++)pair.writeUInt32LE(0xff211914,(y*1920+959)*4);
      if(f%48===0||f%48===25){
        const image=sharp(pair,{raw:{width:1920,height:1080,channels:4}});
        await image.clone().png().toFile(join(base,'compare-'+f+'.png'));
        if((c===0&&f===0)||(c>0&&f%48===25)) shots.push(await image.resize(1152,648).png().toBuffer());
      }
      for(const [i,p] of streams.entries()) if(!p.stdin.write(i?solo:pair))await once(p.stdin,'drain');
    }
  }
  files.forEach(closeSync);
  for(const p of streams)p.stdin.end();
  for(const [code] of await Promise.all(endings)) if(code)throw Error('Video encoder failed');
  await sharp({create:{width:1152,height:648*5,channels:3,background:ink}}).composite(
    shots.map((input,i)=>({input,left:0,top:648*i}))).jpeg({quality:96,chromaSubsampling:'4:4:4'})
    .toFile(join(output,name+' - Comparison.jpg'));
  console.log(name,'complete');
}
for(const who of ['mr-color','ms-color']) await encode(who);
