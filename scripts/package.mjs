import { packager } from '@electron/packager';
import { cp, mkdir } from 'node:fs/promises';
import path from 'node:path';
// The page is already bundled into dist, so this is all the app runs on. Naming what goes in keeps
// everything else in the project folder (gigabytes of source art) out of it.
const needed = /^\/(package\.json|electron|dist)(\/|$)/;
const paths = await packager({ dir: '.', name: 'Afterglow', platform: 'win32', arch: 'x64', out: process.env.AFTERGLOW_PACKAGE_OUT || 'release', overwrite: true, asar: true, prune: false, icon: 'assets/icon/afterglow.ico',
  win32metadata: { ProductName: 'Afterglow', FileDescription: 'Afterglow' }, ignore: file => !!file && !needed.test(file) });
await mkdir('assets/MP3s', { recursive: true });
for (const output of paths) await cp('assets/MP3s', path.join(output, 'MP3s'), { recursive: true });
console.log(paths.join('\n'));
