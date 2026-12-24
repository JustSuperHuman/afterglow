// Preserve the shared motion clips and their exact rest spaces without source meshes.
// Run against a built desktop app that loads the motion library alone. The studio also loads the styles
// keyed in Blender (scripts/dances), and stops here before anything is overwritten.
import { _electron as electron } from 'playwright';
import { dancerWindow } from './app-windows.mjs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { gzipSync } from 'node:zlib';
import { createHash } from 'node:crypto';
import { motionCatalog } from '../src/motions.mjs';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE; delete env.AFTERGLOW_DEV_URL;
const app = await electron.launch({ args: ['.', '--verify'], env, timeout: 60000 });
try {
  const page = await dancerWindow(app);
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 120000 });
  const library = await page.evaluate(async () => {
    const stage = window.__afterglow.stage; await stage.ready;
    return stage.danceSources.map(({ clip, rig }) => ({
      clip: clip.toJSON(),
      rig: [...rig].map(([key, bone]) => ({ key, name: bone.node.name, world: bone.world.toArray(), parent: bone.parent.toArray(), position: bone.position.toArray(), rotation: bone.rotation.toArray() })),
    }));
  });
  if (library.length !== motionCatalog.length) throw new Error(`This app has ${library.length} dances loaded, not the ${motionCatalog.length} of the motion library. Nothing was written.`);
  await mkdir('assets/public/motions', { recursive: true });
  const bytes = gzipSync(JSON.stringify(library), { level: 9 });
  await writeFile('assets/public/motions/library.json.gz', bytes);
  const sources = JSON.parse(await readFile('assets/reference/motions/sources.json', 'utf8').catch(() => readFile('assets/public/motions/sources.json', 'utf8')));
  await writeFile('assets/public/motions/sources.json', JSON.stringify(library.map(({ clip }, index) => ({
    ...sources.find(source => source.id === motionCatalog[index].id), id: motionCatalog[index].id,
    duration: clip.duration, bundledSha256: createHash('sha256').update(JSON.stringify(clip)).digest('hex'),
  })), null, 2) + '\n');
  console.log(`${library.length} motions, ${bytes.length} compressed bytes`);
} finally { await app.close(); }
