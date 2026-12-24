// The exercise demos as a web page: the characters repeat the library clips and the visitor moves the camera.
//   node scripts/mocap/exercise-web.mjs [--out artifacts/exercise-web] [--only slug,slug] [--skip bake,models,videos,page]
//        [--ratio 0.3] [--fps 30]
// then publish the folder it wrote with scripts/mocap/exercise-web-publish.mjs.
//
// The page is thin because nothing is solved in the browser. Every exercise is posed here, frame by frame, by the
// same review player the film is rendered with (review.ts `bake`), and the page replays what was drawn: joints,
// pose correctives, equipment. What it needs of the studio is one file, the skin shader (src/dual-quaternion-skinning.ts).
//   clips/   one baked loop per exercise and performer (joints as 16-bit quaternions; 0.1 to 0.3 MB)
//   models/  each performer once, cut down for a phone: only the shape keys the clips move (the resting face is
//            baked in), the body simplified, textures as WebP at 2K/1K/512, geometry meshopt-compressed
//   videos/  the library clips, small, for the inset
//   manifest.json, index.html and the page's script
// Files carry a hash of their content in their names, so a publish only uploads what changed and browsers may keep
// them for good. Exercises come from exercise-program.mjs; their clips are made by the film (exercise-demo.mjs).
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { findTool } from './beats.mjs';
import { exercises } from './exercise-program.mjs';
import { prepareReviewApp, serveReview, launchBrowser } from './review.mjs';

const here = path.dirname(fileURLToPath(import.meta.url)), root = path.resolve(here, '../..');
const flag = (name, fallback) => { const i = process.argv.indexOf(`--${name}`); return i > 0 ? process.argv[i + 1] : fallback; };
const out = path.resolve(flag('out', 'artifacts/exercise-web')), site = path.join(out, 'site'), work = path.join(out, 'work');
const only = flag('only', '').split(',').filter(Boolean), skip = new Set(flag('skip', '').split(',').filter(Boolean));
const fps = Number(flag('fps', 30)), ratio = Number(flag('ratio', .3));
const program = exercises.filter(entry => !only.length || only.includes(entry.slug));
const clips = path.join(root, 'assets/reference/motions/exercises/clips'), videos = path.join(root, 'assets/reference/exercise-videos');
for (const folder of [site, work, path.join(site, 'clips'), path.join(site, 'models'), path.join(site, 'videos')]) mkdirSync(folder, { recursive: true });
const hashed = (bytes, name, ext) => `${name}.${createHash('sha256').update(bytes).digest('hex').slice(0, 10)}.${ext}`;
/** Write a file under the site with its content's hash in its name; older versions of the same file are removed. */
const emit = (folder, name, ext, bytes) => {
  const file = hashed(bytes, name, ext);
  for (const old of readdirSync(path.join(site, folder))) if (old.startsWith(`${name}.`) && old.endsWith(`.${ext}`) && old !== file) rmSync(path.join(site, folder, old));
  writeFileSync(path.join(site, folder, file), bytes); return `${folder}/${file}`;
};
const kb = bytes => `${(bytes / 1024).toFixed(0)} KB`;

// ---------------------------------------------------------------- clips: every frame as the review player draws it
/** One baked loop as bytes: a JSON header, then the moving channels (positions as floats, rotations and weights as 16-bit). */
function packClip(baked) {
  const { frames } = baked, floats = [], shorts = [], moves = (rows, at, size, tolerance) => rows.some(row => { for (let k = 0; k < size; k++) if (Math.abs(row[at + k] - rows[0][at + k]) > tolerance) return true; return false; });
  const round = values => values.map(value => Math.round(value * 1e6) / 1e6);
  const track = (rows, at) => {            // a joint, a prop or the performer: [x y z, qx qy qz qw, sx sy sz] per frame
    const rest = round(rows[0].slice(at, at + 10)); let p = -1, q = -1;
    if (moves(rows, at, 3, 1e-6)) { p = floats.length; for (const row of rows) floats.push(row[at], row[at + 1], row[at + 2]); }
    if (moves(rows, at + 3, 4, 1e-6)) {
      q = shorts.length; let last = null;
      for (const row of rows) {            // neighbouring frames on the same side of the sphere, so the page may blend them plainly
        let value = row.slice(at + 3, at + 7); if (last && value[0] * last[0] + value[1] * last[1] + value[2] * last[2] + value[3] * last[3] < 0) value = value.map(v => -v);
        last = value; shorts.push(...value.map(v => Math.round(Math.max(-1, Math.min(1, v)) * 32767)));
      }
    }
    if (moves(rows, at + 7, 3, 1e-5)) throw new Error('a joint changes its scale during the clip: the page does not replay that');
    return { rest, p, q };
  };
  const header = { fps: baked.fps, frames, seconds: baked.seconds, fit: round(baked.fit), root: track(baked.root, 0),
    bones: baked.bones.map((name, i) => ({ name, ...track(baked.bone, i * 10) })),
    morphs: baked.morphs.map((name, i) => {
      const rest = Math.round(baked.morph[0][i] * 1e4) / 1e4; let w = -1;
      if (baked.morph.some(row => Math.abs(row[i] - baked.morph[0][i]) > 1e-4)) { w = shorts.length; for (const row of baked.morph) shorts.push(Math.round(Math.max(-1, Math.min(1, row[i])) * 32767)); }
      return { name, rest, w };
    }),
    props: baked.props.map((object, i) => ({ object, ...track(baked.prop, i * 10) })) };
  header.floats = floats.length; header.shorts = shorts.length;
  const text = Buffer.from(JSON.stringify(header)), pad = (4 - (4 + text.length) % 4) % 4;
  const bytes = Buffer.concat([Buffer.alloc(4), text, Buffer.alloc(pad, 32), Buffer.from(new Float32Array(floats).buffer), Buffer.from(new Int16Array(shorts).buffer)]);
  bytes.writeUInt32LE(text.length + pad, 0); return { bytes, header };
}

const baked = new Map();                     // `${slug} ${model}` -> { file, header }
const cache = entry => path.join(work, `${entry.slug}.${entry.model}.clip`);
if (!skip.has('bake')) {
  await prepareReviewApp();
  const server = await serveReview(), browser = await launchBrowser();
  try {
    for (const entry of program) {
      const clip = path.join(clips, `${entry.slug}.json`);
      if (!existsSync(clip)) throw new Error(`${clip} is missing: render the film first (node scripts/mocap/exercise-demo.mjs)`);
      const page = await browser.newPage({ viewport: { width: 96, height: 96 } });
      page.on('pageerror', error => console.error('page error:', error.message));
      const query = new URLSearchParams({ clip: `/clip?path=${encodeURIComponent(clip)}`, w: 96, h: 96, model: entry.model, mode: 'raw', planted: '1', theme: 'light', pulse: '0', ...(entry.prop ? { prop: entry.prop } : {}) });
      await page.goto(`http://127.0.0.1:${server.address().port}/review.html?${query}`);
      await page.waitForFunction(() => window.ready, null, { timeout: 180000 });
      const { bytes, header } = packClip(await page.evaluate(rate => window.bake(rate), fps));
      await page.close(); writeFileSync(cache(entry), bytes);
      console.log(`baked ${entry.name} on ${entry.performer}: ${header.frames} frames, ${header.bones.filter(b => b.q >= 0).length} of ${header.bones.length} joints turn, ${header.morphs.filter(m => m.w >= 0).length} shape keys move, ${kb(bytes.length)}`);
    }
  } finally { await browser.close(); server.close(); }
}
const headerOf = bytes => JSON.parse(bytes.subarray(4, 4 + bytes.readUInt32LE(0)).toString());
for (const entry of program) {
  if (!existsSync(cache(entry))) throw new Error(`${cache(entry)} is missing: run without --skip bake`);
  const bytes = readFileSync(cache(entry)); baked.set(`${entry.slug} ${entry.model}`, { file: emit('clips', `${entry.slug}.${entry.model}`, 'clip', bytes), header: headerOf(bytes) });
}

// ---------------------------------------------------------------- models: each performer once, cut down for a phone
async function thin(model) {
  const { NodeIO } = await import('@gltf-transform/core'), { ALL_EXTENSIONS } = await import('@gltf-transform/extensions');
  const { dedup, meshopt, prune, simplifyPrimitive, textureCompress } = await import('@gltf-transform/functions');
  const { MeshoptDecoder, MeshoptEncoder, MeshoptSimplifier } = await import('meshoptimizer'), sharp = (await import('sharp')).default;
  await Promise.all([MeshoptDecoder.ready, MeshoptEncoder.ready, MeshoptSimplifier.ready]);
  const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.decoder': MeshoptDecoder, 'meshopt.encoder': MeshoptEncoder });
  const source = path.join(root, 'assets/public/models', `${model}.glb`), doc = await io.read(source), report = { before: statSync(source).size };
  // Which shape keys the clips move, and where the others rest.
  const moving = new Set(), rests = new Map();
  for (const [key, { header }] of baked) if (key.endsWith(` ${model}`)) for (const morph of header.morphs) {
    if (morph.w >= 0 || (rests.has(morph.name) && Math.abs(rests.get(morph.name) - morph.rest) > 1e-3)) moving.add(morph.name);   // (held at different weights in two clips: the page sets it per clip)
    else rests.set(morph.name, morph.rest);
  }
  for (const name of moving) rests.delete(name);
  let kept = 0, dropped = 0, folded = 0, before = 0, after = 0;
  for (const node of doc.getRoot().listNodes()) {
    node.setExtras({});                                                  // the studio's settings: the page reads none of them
    const mesh = node.getMesh(); if (!mesh) continue;
    const names = mesh.getExtras().targetNames ?? [], prims = mesh.listPrimitives();
    for (const [index, prim] of prims.entries()) {
      // A shape key that holds still is part of the shape: fold it into the vertices. One no clip moves is dropped.
      const targets = prim.listTargets(), keep = [];
      for (const [slot, target] of targets.entries()) {
        const name = names[slot], weight = rests.get(name) ?? 0;
        if (moving.has(name)) {
          const delta = target.getAttribute('POSITION')?.getArray();
          if (delta && delta.some(value => Math.abs(value) > 1e-7)) { keep.push([name, target]); continue; }
        } else if (Math.abs(weight) > 1e-4) for (const semantic of ['POSITION', 'NORMAL']) {
          const base = prim.getAttribute(semantic), delta = target.getAttribute(semantic); if (!base || !delta) continue;
          const values = base.getArray().slice(), offsets = delta.getArray(); for (let i = 0; i < values.length; i++) values[i] += weight * offsets[i];
          if (semantic === 'NORMAL') for (let i = 0; i < values.length; i += 3) { const length = Math.hypot(values[i], values[i + 1], values[i + 2]) || 1; values[i] /= length; values[i + 1] /= length; values[i + 2] /= length; }
          base.setArray(values); folded++;
        }
        prim.removeTarget(target); dropped++;
      }
      kept += keep.length;
      // The body is drawn as six tiles of one mesh, and glTF gives every tile of a mesh the same shape keys: a knee's
      // key would cost the arm's tile its memory too. Each tile becomes a mesh of its own with the keys that move it.
      const own = index === 0 ? mesh : doc.createMesh(`${mesh.getName()} ${index}`);
      if (own !== mesh) {
        mesh.removePrimitive(prim); own.addPrimitive(prim);
        const twin = doc.createNode(`${node.getName()} ${index}`).setMesh(own).setSkin(node.getSkin()).setMatrix(node.getMatrix());
        const parent = node.getParentNode(); if (parent) parent.addChild(twin); else for (const scene of doc.getRoot().listScenes()) if (scene.listChildren().includes(node)) scene.addChild(twin);
      }
      own.setExtras(keep.length ? { targetNames: keep.map(([name]) => name) } : {}); own.setWeights(keep.map(() => 0));
      // The body's tiles are a quarter of a million vertices, more than a phone should carry: simplified, with the
      // tiles' shared edges left as they are so no seam opens between them.
      const count = prim.getAttribute('POSITION').getCount(); before += count;
      if (count > 20000) simplifyPrimitive(prim, { simplifier: MeshoptSimplifier, ratio, error: 6e-4, lockBorder: true });
      after += prim.getAttribute('POSITION').getCount();
    }
  }
  const resize = (slots, size, quality, pattern) => textureCompress({ encoder: sharp, targetFormat: 'webp', resize: [size, size], slots, quality, ...(pattern ? { pattern } : {}) });
  // Skin colour at 2K, its relief at 1K, roughness at 512; hair, scalp and lashes are soft cards and read the same at 1K.
  await doc.transform(prune(), dedup(), resize(/baseColor/i, 1024, 82, /hair|scalp|lash/i), resize(/baseColor|emissive/i, 2048, 82), resize(/normal/i, 1024, 88), resize(/metallicRoughness|occlusion/i, 512, 80), meshopt({ encoder: MeshoptEncoder, level: 'medium' }));
  const bytes = Buffer.from(await io.writeBinary(doc));
  console.log(`thinned ${model}: ${(report.before / 1e6).toFixed(0)} MB -> ${(bytes.length / 1e6).toFixed(1)} MB; ${before} -> ${after} vertices; shape keys kept ${kept} (per tile), folded into the shape ${folded}, dropped ${dropped}`);
  return emit('models', model, 'glb', bytes);
}
const models = new Map();
for (const model of new Set(program.map(entry => entry.model))) {
  if (skip.has('models')) { const have = readdirSync(path.join(site, 'models')).find(name => name.startsWith(`${model}.`)); if (!have) throw new Error(`no thinned ${model} yet: run without --skip models`); models.set(model, `models/${have}`); }
  else models.set(model, await thin(model));
}

// ---------------------------------------------------------------- videos: the library clips, small, for the inset
const films = new Map();
for (const slug of new Set(program.map(entry => entry.slug))) {
  const target = path.join(work, `${slug}.mp4`);
  if (!skip.has('videos') || !existsSync(target)) {
    const result = spawnSync(findTool('ffmpeg'), ['-v', 'error', '-y', '-i', path.join(videos, slug, 'video.mp4'), '-an', '-vf', 'scale=-2:360:flags=lanczos', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-profile:v', 'main', '-crf', '30', '-preset', 'slow', '-movflags', '+faststart', target], { encoding: 'utf8' });
    if (result.status !== 0) throw new Error(result.stderr);
  }
  films.set(slug, emit('videos', slug, 'mp4', readFileSync(target)));
}

// ---------------------------------------------------------------- the page
if (!skip.has('page')) {
  const { build } = await import('vite');
  for (const name of readdirSync(site)) if (!['clips', 'models', 'videos', 'manifest.json'].includes(name)) rmSync(path.join(site, name), { recursive: true, force: true });
  await build({ configFile: false, root: path.join(here, 'exercise-web'), base: './', publicDir: false, logLevel: 'warn',
    build: { outDir: site, emptyOutDir: false, target: 'es2022', assetsDir: 'page', chunkSizeWarningLimit: 4000 } });
}
const manifest = { exercises: program.map(entry => ({ name: entry.name, performer: entry.performer, equipment: entry.prop ?? '', top: entry.top ?? 2.8,
  model: models.get(entry.model), clip: baked.get(`${entry.slug} ${entry.model}`).file, video: films.get(entry.slug) })) };
writeFileSync(path.join(site, 'manifest.json'), JSON.stringify(manifest));
const sizes = {}; const walk = folder => { for (const name of readdirSync(folder)) { const file = path.join(folder, name); if (statSync(file).isDirectory()) walk(file); else { const key = path.relative(site, folder).split(path.sep)[0] || 'page'; sizes[key] = (sizes[key] ?? 0) + statSync(file).size; } } };
walk(site);
console.log(`site ${site}: ` + Object.entries(sizes).map(([key, bytes]) => `${key} ${(bytes / 1e6).toFixed(2)} MB`).join(', '));
