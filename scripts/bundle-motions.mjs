// Preserve the shared motion clips and their exact rest spaces without source meshes.
// Run against a built desktop app after changing the motion library.
import { _electron as electron } from 'playwright';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { gzipSync } from 'node:zlib';
import { createHash } from 'node:crypto';
import { motionCatalog } from '../src/motions.mjs';
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE; delete env.AFTERGLOW_DEV_URL;
const app = await electron.launch({ args: ['.', '--verify'], env, timeout: 60000 });
try {
  const page = await app.firstWindow();
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 120000 });
  const library = await page.evaluate(async () => {
    const stage = window.__afterglow.stage; await stage.ready;
    return stage.danceSources.map(({ clip, rig }) => ({
      clip: clip.toJSON(),
      rig: [...rig].map(([key, bone]) => ({ key, name: bone.node.name, world: bone.world.toArray(), parent: bone.parent.toArray(), position: bone.position.toArray(), rotation: bone.rotation.toArray() })),
    }));
  });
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
