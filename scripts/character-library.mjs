import { promises as fs } from 'node:fs';
import path from 'node:path';
import { randomUUID } from 'node:crypto';

const modelDir = 'assets/public/models';
const dataDir = 'assets/character-review';
const colorDir = 'assets/characters';
const exists = async file => { try { await fs.access(file); return true; } catch { return false; } };
const slash = value => value.split(path.sep).join('/');
const title = value => value.replace(/[-_]/g, ' ').replace(/\b\w/g, x => x.toUpperCase());
const mediaUrl = relative => `/media?path=${encodeURIComponent(relative)}`;
export const sourceFolders = {
  'spider-man-bnd': 'franchise-rigs/spider-man-bnd', samus: 'franchise-rigs/samus',
  mario: 'franchise-rigs/mario', hornet: 'franchise-rigs/hornet', debbie: 'debbie',
  leon: 'leon-blender', grace: 'grace-textures',
};

export async function safePath(root, relative, { missing = false } = {}) {
  if (typeof relative !== 'string' || !relative || path.isAbsolute(relative) || relative.includes('\\') || relative.includes('\0')) throw new Error('Invalid asset path');
  const base = path.resolve(root);
  const absolute = path.resolve(base, relative);
  if (!absolute.startsWith(base + path.sep)) throw new Error('Asset is outside the workspace');
  let probe = absolute;
  while (!(await exists(probe))) {
    if (!missing || probe === base) throw new Error('Asset no longer exists');
    probe = path.dirname(probe);
  }
  // Resolve junctions and links before moving or serving a file.
  const realBase = await fs.realpath(base);
  const realProbe = await fs.realpath(probe);
  if (realProbe !== realBase && !realProbe.startsWith(realBase + path.sep)) throw new Error('Asset resolves outside the workspace');
  if ((await fs.lstat(probe)).isSymbolicLink()) throw new Error('Linked assets cannot be removed');
  return absolute;
}

async function readJson(file, fallback) {
  try { return JSON.parse(await fs.readFile(file, 'utf8')); }
  catch (error) { if (error.code === 'ENOENT') return fallback; throw error; }
}

async function writeJson(file, value) {
  await fs.mkdir(path.dirname(file), { recursive: true });
  const temp = file + '.' + randomUUID() + '.tmp';
  await fs.writeFile(temp, JSON.stringify(value, null, 2) + '\n');
  await fs.rename(temp, file);
}

async function firstFile(root, relatives) {
  for (const file of relatives) if (await exists(path.join(root, file))) return file;
  return null;
}

/** Dressed / base / final, with the superseded Mr. Color v2 sources marked as such. */
const variantLabel = (id, file) => (file.includes('_acc') ? 'Dressed' : id === 'mr-color' ? 'Base' : 'Final') + (/_v2[._]/.test(file) ? ' v2' : '');

export async function listCharacters(root) {
  const catalog = await readJson(path.join(root, 'native/Afterglow.Core/Data/catalog.json'), { characters: [] });
  const state = await readJson(path.join(root, dataDir, 'state.json'), { kept: [] });
  const entries = [];
  const names = await fs.readdir(path.join(root, modelDir)).catch(error => { if (error.code === 'ENOENT') return []; throw error; });
  for (const file of names.filter(file => file.toLowerCase().endsWith('.glb')).sort()) {
    const metadata = catalog.characters.find(c => (c.file ?? c.id + '.glb') === file);
    const id = metadata?.id ?? (file === 'chibi-idle.glb' ? 'chibi-original' : path.parse(file).name);
    const thumbnail = await firstFile(root, [metadata?.thumbnail && `${modelDir}/thumbs/${metadata.thumbnail}`,
      ...['png', 'jpg', 'jpeg', 'webp'].map(ext => `${modelDir}/thumbs/${id}.${ext}`),
      ...(file === 'chibi-idle.glb' ? [`${modelDir}/thumbs/chibi-idle.jpg`] : [])].filter(Boolean));
    const source = ['claudia', 'claudia-vote-for-bro'].includes(id) ? `${colorDir}/${id}` : sourceFolders[id] && `assets/reference/${sourceFolders[id]}`;
    entries.push({ id, name: metadata?.name ?? (id === 'chibi-original' ? 'Chibi original' : title(id)),
      style: metadata?.style ?? (id === 'chibi-original' ? 'Alternate Chibi model' : 'Local character'),
      group: metadata?.franchise?.split(' · ')[0] ?? (id.startsWith('marshmallow-') ? 'JustGains' : 'Studio collection'),
      format: 'GLB', file: `${modelDir}/${file}`, modelUrl: mediaUrl(`${modelDir}/${file}`),
      previewFiles: thumbnail ? [thumbnail] : [], ownedFiles: [`${modelDir}/${file}`, ...(thumbnail ? [thumbnail] : [])],
      folder: modelDir, sourceFolder: source && await exists(path.join(root, source)) ? source : null });
  }
  for (const spec of [
    { id: 'mr-color', name: 'Mr. Color', style: 'Dressed v3 · muscle highlights', files: ['mrcolor_v3_acc.blend', 'mrcolor_v3.blend', 'mrcolor_v2_acc.blend', 'mrcolor_v2.blend'] },
    { id: 'ms-color', name: 'Ms. Color', style: 'Final build · muscle highlights', files: ['mscolor.blend'] },
  ]) {
    const folder = `${colorDir}/${spec.id}`;
    const files = [];
    for (const file of spec.files) if (await exists(path.join(root, folder, 'model', file))) files.push(`${folder}/model/${file}`);
    if (!files.length) continue;
    const previews = [];
    for (const name of ['front', 'back', 'face']) if (await exists(path.join(root, folder, 'review', `${name}.png`))) previews.push(`${folder}/review/${name}.png`);
    const fallback = spec.id === 'mr-color' ? `${folder}/model/Mr Color v2 - model sheet.jpg` : `${folder}/look/final/f_0.0.jpg`;
    if (!previews.length && await exists(path.join(root, fallback))) previews.push(fallback);
    const dancer = entries.find(entry => entry.id === spec.id);
    if (dancer) {
      dancer.format = 'GLB + Blender';
      dancer.variants = files.map(file => ({ label: `${variantLabel(spec.id, file)} source`, file }));
      dancer.ownedFiles.push(...files, ...previews.filter(file => file.includes('/review/')));
      dancer.sourceFolder = folder;
      continue;
    }
    entries.push({ id: spec.id, name: spec.name, style: spec.style, group: 'JustGains', format: 'Blender', file: files[0],
      variants: files.map(file => ({ label: variantLabel(spec.id, file), file })),
      previewFiles: previews, ownedFiles: [...files, ...previews.filter(file => file.includes('/review/'))], folder, sourceFolder: folder });
  }
  const preparation = 'assets/reference/white-swimwear';
  const scan = await firstFile(root, [`${preparation}/original.glb`, `${preparation}/unfinished-dance.glb`]);
  if (scan) {
    const thumbnail = await firstFile(root, [`${modelDir}/thumbs/white-swimwear.jpg`]);
    const files = (await fs.readdir(path.join(root, preparation))).filter(file => /\.(glb|blend)$/i.test(file)).map(file => `${preparation}/${file}`);
    entries.push({ id: 'white-swimwear', name: 'White swimwear', style: 'Source scan · needs preparation', group: 'In progress',
      format: 'GLB + Blender', file: scan, modelUrl: mediaUrl(scan), previewFiles: thumbnail ? [thumbnail] : [],
      ownedFiles: [...files, ...(thumbnail ? [thumbnail] : [])], folder: preparation, sourceFolder: preparation });
  }
  // A shared thumbnail must survive when only one of its models is removed.
  const usage = new Map();
  for (const entry of entries) for (const file of entry.ownedFiles) usage.set(file, (usage.get(file) ?? 0) + 1);
  for (const entry of entries) {
    entry.removalFiles = entry.ownedFiles.filter(file => usage.get(file) === 1);
    entry.bytes = (await Promise.all(entry.removalFiles.map(file => fs.stat(path.join(root, file))))).reduce((sum, stat) => sum + stat.size, 0);
    entry.kept = state.kept.includes(entry.id);
    entry.previews = entry.previewFiles.map((file, index) => ({ url: mediaUrl(file), label: entry.format === 'Blender' ? ['Front', 'Back', 'Face'][index] : 'Preview' }));
  }
  return entries.sort((a, b) => (a.id === 'mr-color' ? -2 : a.id === 'ms-color' ? -1 : 0) - (b.id === 'mr-color' ? -2 : b.id === 'ms-color' ? -1 : 0) || a.name.localeCompare(b.name));
}

export async function listRemoved(root) {
  const directory = path.join(root, dataDir, 'removed');
  const folders = await fs.readdir(directory).catch(error => { if (error.code === 'ENOENT') return []; throw error; });
  const batches = [];
  for (const folder of folders) {
    const manifest = await readJson(path.join(directory, folder, 'manifest.json'), null);
    if (manifest?.status === 'removed') batches.push(manifest);
  }
  return batches.sort((a, b) => b.created.localeCompare(a.created));
}

export async function setKept(root, ids, kept) {
  const inventory = await listCharacters(root);
  validateIds(inventory, ids);
  const file = path.join(root, dataDir, 'state.json');
  const state = await readJson(file, { kept: [] });
  const values = new Set(state.kept);
  for (const id of ids) kept ? values.add(id) : values.delete(id);
  await writeJson(file, { ...state, kept: [...values] });
}

function validateIds(inventory, ids) {
  if (!Array.isArray(ids) || !ids.length || ids.length > 200 || new Set(ids).size !== ids.length || ids.some(id => typeof id !== 'string' || !inventory.some(entry => entry.id === id))) throw new Error('Select characters that are still in the library');
}

export async function removeCharacters(root, ids) {
  const inventory = await listCharacters(root);
  validateIds(inventory, ids);
  const selected = inventory.filter(entry => ids.includes(entry.id));
  const files = [...new Set(selected.flatMap(entry => entry.removalFiles))];
  const id = new Date().toISOString().replace(/[:.]/g, '-') + '-' + randomUUID();
  const batch = `${dataDir}/removed/${id}`;
  const moves = [];
  // Finish the full preflight before moving the first file.
  for (const relative of files) {
    const source = await safePath(root, relative);
    if (!(await fs.stat(source)).isFile()) throw new Error('Only model and preview files can be removed');
    moves.push({ original: relative, stored: `${batch}/files/${relative}` });
  }
  const manifest = { id, created: new Date().toISOString(), status: 'pending', characters: selected.map(({ id, name, style, format, bytes, kept }) => ({ id, name, style, format, bytes, kept })), files: moves };
  const manifestPath = path.join(root, batch, 'manifest.json');
  await safePath(root, batch, { missing: true });
  await writeJson(manifestPath, manifest);
  const completed = [];
  try {
    for (const move of moves) {
      const source = await safePath(root, move.original);
      const target = await safePath(root, move.stored, { missing: true });
      await fs.mkdir(path.dirname(target), { recursive: true });
      await fs.rename(source, target);
      completed.push(move);
    }
    manifest.status = 'removed';
    await writeJson(manifestPath, manifest);
  } catch (error) {
    for (const move of completed.reverse()) await fs.rename(path.join(root, move.stored), path.join(root, move.original));
    manifest.status = 'rolled-back';
    await writeJson(manifestPath, manifest);
    throw error;
  }
  return manifest;
}

export async function restoreCharacters(root, id) {
  const batches = await listRemoved(root);
  const batch = batches.find(batch => batch.id === id);
  if (!batch) throw new Error('This removal is no longer available');
  for (const move of batch.files) {
    if (!move.stored.startsWith(`${dataDir}/removed/${batch.id}/files/`) || !move.stored.endsWith('/' + move.original)) throw new Error('Invalid removal record');
    await safePath(root, move.stored);
    const target = await safePath(root, move.original, { missing: true });
    if (await exists(target)) throw new Error(`Restore would overwrite ${path.basename(target)}. Move the new file first.`);
  }
  const completed = [];
  try {
    for (const move of batch.files) {
      const target = await safePath(root, move.original, { missing: true });
      await fs.mkdir(path.dirname(target), { recursive: true });
      await fs.rename(await safePath(root, move.stored), target);
      completed.push(move);
    }
    batch.status = 'restored';
    await writeJson(path.join(root, dataDir, 'removed', batch.id, 'manifest.json'), batch);
  } catch (error) {
    for (const move of completed.reverse()) await fs.rename(path.join(root, move.original), path.join(root, move.stored));
    throw error;
  }
  return batch;
}

export async function allowedMedia(root, relative) {
  const inventory = await listCharacters(root);
  const allowed = inventory.some(entry => entry.ownedFiles.includes(relative) || entry.previewFiles.includes(relative));
  if (!allowed) throw new Error('This file is not in the character library');
  return safePath(root, relative);
}
