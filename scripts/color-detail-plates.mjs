// Lay out the Cycles material study with the same header as the motion comparison.
import sharp from 'sharp';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const folder = 'assets/characters/exports/Color review';
const mark = readFileSync('assets/characters/shared/brand/justgains-mark.svg','utf8').match(/ d="([^"]+)"/)[1];
for (const who of ['mr-color', 'ms-color']) {
  const name = who === 'mr-color' ? 'Mr Color' : 'Ms Color';
  const layers = [];
  const cols = ['BEFORE','AFTER'];
  const rows = who === 'mr-color' ? ['Headband and hairline','Waistband and hems'] : ['Face and skin','Fabric and stitching'];
  for (let r = 0; r < 2; r++) {
    const header = `<svg xmlns="http://www.w3.org/2000/svg" width="2564" height="132">
        <path fill="#ffcf39" fill-rule="evenodd" transform="translate(48,34) scale(1.72)" d="${mark}"/>
        <g font-family="Segoe UI, sans-serif">
          <text x="132" y="84" font-weight="700" font-size="54" fill="#fafbf9">${name}</text>
          <path stroke="#545d68" stroke-width="2" d="M402,41 v52"/>
          <text x="450" y="82" font-weight="500" font-size="43" fill="#d9dee5">${rows[r]}</text>
          ${cols.map((cap,i)=>`<g transform="translate(${1006+i*1284},32)">
            <rect width="226" height="68" rx="10" fill="${i?'#ffcf39':'#353f4b'}"/>
            <text x="113" y="45" text-anchor="middle" letter-spacing="2.8" font-size="31" font-weight="700" fill="${i?'#141921':'#ffffff'}">${cap}</text>
          </g>`).join('')}
        </g></svg>`;
    layers.push({input:Buffer.from(header),left:0,top:r*1032});
    for (const [i, tag] of ['before','after'].entries()) {
      const input = join('artifacts/color-finish/review',tag+'-'+who+(r?'-fabric.png':'-portrait.png'));
      layers.push({input, left:i*1284, top:r*1032+132});
    }
  }
  const out = join(folder,name+' - Texture detail.jpg');
  await sharp({create:{width:2564,height:2064,channels:3,background:'#141921'}}).composite(layers)
      .jpeg({quality:98,chromaSubsampling:'4:4:4'}).toFile(out);
  await sharp(out).resize(800).toFile('artifacts/color-finish/review/'+who+'-texture-proof.png');
}

