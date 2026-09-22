import { packager } from '@electron/packager';
import { cp, mkdir } from 'node:fs/promises';
import path from 'node:path';
const paths = await packager({ dir: '.', name: 'Afterglow', platform: 'win32', arch: 'x64', out: process.env.AFTERGLOW_PACKAGE_OUT || 'release', overwrite: true, asar: true, prune: true, ignore: [/^\/(assets|reference|release|tests|scripts|src|public|artifacts|MP3s|\.git|\.cache)(\/|$)/, /^\/node_modules\/playwright/] });
await mkdir('assets/MP3s', { recursive: true });
for (const output of paths) await cp('assets/MP3s', path.join(output, 'MP3s'), { recursive: true });
console.log(paths.join('\n'));
