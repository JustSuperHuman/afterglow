// The app icon: the dancer in the portal's ring of light. Writes assets/icon/afterglow.ico and a large PNG.
import sharp from 'sharp';
import { mkdir, writeFile } from 'node:fs/promises';

/** Small sizes drop the figure's detail and thicken the ring, so the taskbar still reads as a glowing portal. */
const art = size => {
  const small = size <= 24, ring = small ? 30 : 15, limb = small ? 26 : 17;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="0 0 256 256">
  <defs>
    <linearGradient id="night" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#1b1440"/><stop offset="1" stop-color="#07060f"/></linearGradient>
    <linearGradient id="light" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#6ff3ff"/><stop offset=".5" stop-color="#a079ff"/><stop offset="1" stop-color="#ff5fb8"/></linearGradient>
    <radialGradient id="within"><stop offset="0" stop-color="#7a4dff" stop-opacity=".55"/><stop offset="1" stop-color="#7a4dff" stop-opacity="0"/></radialGradient>
    <filter id="glow" x="-40%" y="-40%" width="180%" height="180%"><feGaussianBlur stdDeviation="11"/></filter>
  </defs>
  <rect x="8" y="8" width="240" height="240" rx="56" fill="url(#night)"/>
  <circle cx="128" cy="128" r="84" fill="url(#within)"/>
  <circle cx="128" cy="128" r="80" fill="none" stroke="url(#light)" stroke-width="${ring + 9}" opacity=".75" filter="url(#glow)"/>
  <circle cx="128" cy="128" r="80" fill="none" stroke="url(#light)" stroke-width="${ring}"/>
  <g fill="none" stroke="#fff" stroke-width="${limb}" stroke-linecap="round" stroke-linejoin="round">
    ${small ? '<path d="M128 104v44"/>' : '<path d="M126 108 122 150"/><path d="M92 82 124 112 162 98 176 70"/><path d="M122 150 146 172 138 206"/><path d="M122 150 98 172 80 196"/>'}
  </g>
  ${small ? '' : '<circle cx="131" cy="80" r="14" fill="#fff"/>'}
</svg>`;
};
const sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256], images = await Promise.all(sizes.map(size => sharp(Buffer.from(art(size)), { density: 72 }).resize(size, size).png().toBuffer()));
// An .ico is a small table of contents followed by the pictures themselves.
const head = Buffer.alloc(6 + 16 * sizes.length); head.writeUInt16LE(1, 2); head.writeUInt16LE(sizes.length, 4);
let at = head.length;
sizes.forEach((size, i) => { const entry = 6 + 16 * i; head[entry] = head[entry + 1] = size % 256; head.writeUInt16LE(1, entry + 4); head.writeUInt16LE(32, entry + 6); head.writeUInt32LE(images[i].length, entry + 8); head.writeUInt32LE(at, entry + 12); at += images[i].length; });
await mkdir('assets/icon', { recursive: true });
await writeFile('assets/icon/afterglow.ico', Buffer.concat([head, ...images])); await writeFile('assets/icon/afterglow.png', images.at(-1));
console.log('assets/icon/afterglow.ico');
