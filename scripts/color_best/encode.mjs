// Encodes the pictures slim.py hands over: [{in, raw, out, q, png}] as JSON.
import sharp from 'sharp';
import { readFile, writeFile } from 'node:fs/promises';
sharp.concurrency(2);
const jobs = JSON.parse(process.argv[2]), next = async () => {
  for (let j; (j = jobs.shift());) {
    const image = j.raw ? sharp(await readFile(j.in), { raw: { width: j.raw[0], height: j.raw[1], channels: 3 }, limitInputPixels: false }) : sharp(j.in, { limitInputPixels: false });
    await writeFile(j.out, await (j.png ? image.png({ compressionLevel: 9, adaptiveFiltering: true, palette: false }) : image.jpeg({ quality: j.q, chromaSubsampling: '4:4:4', mozjpeg: true })).toBuffer());
  }
};
await Promise.all([next(), next(), next(), next()]);
