// Build-time translation of the original pure GLSL backdrop. No JS is shipped.
import {readFile,writeFile} from 'node:fs/promises';
const source=await readFile(new URL('../src/spectacle.ts',import.meta.url),'utf8');
let body=source.split('export const environmentShader = `')[1].split('`;')[0];
body=body.slice(body.indexOf('float line('),body.indexOf('void main()'));
body=body.replace(/mat2\(([^)]+)\)\*q/g,'mul(q,float2x2($1))').replace(/\bvec2\b/g,'float2').replace(/\bvec3\b/g,'float3').replace(/\bvec4\b/g,'float4').replace(/\bfract\(/g,'frac(').replace(/\bmix\(/g,'lerp(').replace(/\bmod\(/g,'glslMod(').replace(/atan\(p.y,p.x\)/g,'atan2(p.y,p.x)').replace(/uBands\[int\(column\)\]/g,'BandData[(int)column/4][(int)column%4]').replace('float3(0.)','float3(0.,0.,0.)').replace('float2(1e-4)','float2(1e-4,1e-4)');
const header=`// Generated from src/spectacle.ts by export-shaders.mjs\n#define uTime EyeTime.w\n#define uEnergy Light.y\n#define uTension Art.w\n#define uAspect (Screen.x/Screen.y)\n#define uBeat Screen.w\n#define uKick Art.z\n#define uA PaletteA.rgb\n#define uB PaletteB.rgb\nfloat2 glslMod(float2 x,float y){return x-y*floor(x/y);}\n`;
body=body.replace(/\bline\(/g,'glowLine(');
await writeFile(new URL('./Afterglow.Rendering/Shaders/Worlds.hlsl',import.meta.url),header+body);
