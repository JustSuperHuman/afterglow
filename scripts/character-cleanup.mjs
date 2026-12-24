import { promises as fs } from 'node:fs';
import path from 'node:path';
import { randomUUID, createHash } from 'node:crypto';
import { listCharacters, listRemoved, safePath, sourceFolders } from './character-library.mjs';

const store = 'assets/character-review';
const exists = async file => { try { await fs.access(file); return true; } catch { return false; } };
const relative = (root, file) => path.relative(root, file).split(path.sep).join('/');
const inside = (file, directory) => file === directory || file.startsWith(directory + '/');
const historicalBuilds = ['Afterglow-win32-x64', 'choreography-v2', 'debbie-v3', 'portable-build-20260920-161326', 'share-20260920-161326', 'show-renderer-20260920', 'song-update-20260920', 'Afterglow-Windows-Portable-20260920.zip'];

async function walk(root, directory, { exclude = [] } = {}) {
  if (!(await exists(path.join(root, directory)))) return [];
  const absolute = await safePath(root, directory);
  const stat = await fs.lstat(absolute);
  if (stat.isFile()) return [directory];
  const files = [];
  for (const entry of await fs.readdir(absolute, { withFileTypes: true })) {
    const file = directory ? `${directory}/${entry.name}` : entry.name;
    if (exclude.some(folder => inside(file, folder)) || ['node_modules', '.git'].includes(entry.name)) continue;
    if (entry.isSymbolicLink()) throw new Error(`Linked asset needs separate review: ${file}`);
    if (entry.isDirectory()) files.push(...await walk(root, file, { exclude }));
    else { await safePath(root, file); files.push(file); }
  }
  return files;
}

async function digest(file) { return createHash('sha256').update(await fs.readFile(file)).digest('hex'); }

export async function listDeleted(root) {
  const folder = path.join(root, store, 'deleted');
  const names = await fs.readdir(folder).catch(error => { if (error.code === 'ENOENT') return []; throw error; });
  const reports = [];
  for (const name of names.filter(name => name.endsWith('.json'))) {
    const report = JSON.parse(await fs.readFile(path.join(folder, name), 'utf8'));
    if (report.status === 'complete') reports.push(report);
  }
  return reports.sort((a, b) => b.created.localeCompare(a.created));
}

export async function planDeletion(root, { ids = [], removed = false, olderBuilds = false } = {}) {
  root = path.resolve(root);
  const inventory = await listCharacters(root);
  const batches = removed ? await listRemoved(root) : [];
  if (!Array.isArray(ids) || new Set(ids).size !== ids.length || ids.some(id => !inventory.some(c => c.id === id))) throw new Error('Select characters that are still in the library');
  const selected = inventory.filter(c => ids.includes(c.id));
  const characters = [...selected, ...batches.flatMap(batch => batch.characters)].map(({ id, name, style, format, bytes }) => ({ id, name, style, format, bytes }));
  if (!characters.length && !olderBuilds) throw new Error('No characters selected for deletion');
  const deletedIds = new Set(characters.map(c => c.id));
  const keepers = inventory.filter(c => !deletedIds.has(c.id));
  if (batches.some(batch => batch.characters.some(c => inventory.some(live => live.id === c.id)))) throw new Error('A removed character was re-added. Review its files before deleting it.');
  const protectedFiles = new Set(keepers.flatMap(c => c.ownedFiles));
  protectedFiles.add('assets/public/motions/library.json.gz');
  protectedFiles.add('assets/public/motions/styles.json.gz');
  protectedFiles.add('assets/public/motions/captured.bin.gz');
  protectedFiles.add('assets/public/motions/sources.json');
  protectedFiles.add('assets/public/motions/group.json.gz');
  const protectedFolders = keepers.flatMap(c => c.sourceFolder ? [c.sourceFolder] : []);
  protectedFolders.push('assets/public/motions', 'assets/reference/motions');
  if (keepers.some(c => c.id === 'ms-color') && deletedIds.has('mr-color')) {
    protectedFolders.push('assets/characters/mr-color/scripts', 'assets/characters/mr-color/hybrid/dan_tex', 'assets/characters/mr-color/tools');
  }
  const protectedNames = new Set(keepers.flatMap(c => c.ownedFiles.map(file => path.basename(file).toLowerCase())));
  const sourceRoots = new Set(selected.flatMap(c => c.sourceFolder ? [c.sourceFolder] : []));
  for (const c of characters) {
    if (sourceFolders[c.id]) sourceRoots.add(`assets/reference/${sourceFolders[c.id]}`);
    if (['mr-color', 'ms-color'].includes(c.id)) sourceRoots.add(`assets/characters/${c.id}`);
    if (c.id === 'white-swimwear') sourceRoots.add('assets/reference/white-swimwear');
    // Convention for per-character editable inputs and separate texture folders.
    sourceRoots.add(`assets/reference/${c.id}`);
    sourceRoots.add(`assets/public/models/textures/${c.id}`);
    sourceRoots.add(`assets/public/models/tex/${c.id}`);
  }
  if (deletedIds.has('mr-color') || deletedIds.has('ms-color')) {
    if (!keepers.some(c => ['mr-color', 'ms-color'].includes(c.id))) sourceRoots.add('assets/characters/shared');
  }
  const cleanupRoots = [];
  if (olderBuilds) {
    for (const name of historicalBuilds) cleanupRoots.push(`release/${name}`);
  }
  const files = new Set();
  const directories = new Set();
  for (const batch of batches) {
    const prefix = `${store}/removed/${batch.id}`;
    if (!/^[a-zA-Z0-9-]+$/.test(batch.id)) throw new Error('Invalid removal record');
    for (const move of batch.files) {
      if (!move.stored.startsWith(prefix + '/files/') || !move.stored.endsWith('/' + move.original)) throw new Error('Invalid removal record');
      await safePath(root, move.stored);
    }
    sourceRoots.add(prefix);
  }
  for (const folder of [...sourceRoots, ...cleanupRoots]) {
    if (!(await exists(path.join(root, folder)))) continue;
    const excluded = protectedFolders.filter(p => inside(p, folder));
    const contents = await walk(root, folder, { exclude: excluded });
    if (contents.some(file => protectedFiles.has(file))) throw new Error(`Cleanup contains a kept asset: ${folder}`);
    for (const file of contents) files.add(file);
    if (!excluded.length && (await fs.stat(path.join(root, folder))).isDirectory()) directories.add(folder);
  }
  for (const entry of selected) for (const file of entry.removalFiles) files.add(file);
  // Catch unpacked copies in current build outputs and reference thumbnails.
  const modelNames = new Set([...selected.map(c => c.file), ...batches.flatMap(b => b.files.map(f => f.original))]
    .filter(file => /(^|\/)models\/[^/]+\.glb$/i.test(file)).map(file => path.basename(file).toLowerCase()));
  const stems = new Set([...deletedIds].filter(id => id !== 'chibi-original'));
  const isDeletedAsset = file => {
    const name = path.basename(file).toLowerCase();
    if (protectedNames.has(name)) return false;
    if (modelNames.has(name)) return true;
    const stem = name.replace(/\.(?:glb|fbx|blend\d*|obj|mtl|png|jpg|jpeg|webp|svg|zip|rar)$/i, '');
    return stem !== name && stems.has(stem) || [...stems].some(id => name === `${id}-metadata.json`);
  };
  const exclude = [...protectedFolders, 'assets/characters', `${store}/deleted`, ...cleanupRoots, ...sourceRoots];
  for (const folder of ['assets/public/models', 'assets/reference', 'dist', 'public', 'native', 'release']) {
    for (const file of await walk(root, folder, { exclude })) if (isDeletedAsset(file)) files.add(file);
  }
  // Full preflight: no link traversal, kept asset, or outside-workspace target.
  const targets = [];
  for (const file of [...files].sort()) {
    if (protectedFiles.has(file) || protectedFolders.some(folder => inside(file, folder))) throw new Error(`A kept character uses ${file}`);
    const absolute = await safePath(root, file);
    const stat = await fs.lstat(absolute);
    if (!stat.isFile()) throw new Error(`Expected a file: ${file}`);
    targets.push({ path: file, bytes: stat.size });
  }
  for (const folder of directories) await safePath(root, folder);
  return { root, id: new Date().toISOString().replace(/[:.]/g, '-') + '-' + randomUUID(), created: new Date().toISOString(),
    status: 'planned', characters, files: targets, directories: [...directories].sort((a, b) => b.length - a.length),
    bytes: targets.reduce((sum, file) => sum + file.bytes, 0), olderBuilds: cleanupRoots.filter(folder => targets.some(file => inside(file.path, folder))),
    keepers: keepers.map(c => ({ id: c.id, name: c.name })), protectedFiles: [...protectedFiles] };
}

export async function executeDeletion(plan) {
  const root = path.resolve(plan.root);
  const preserved = new Map();
  for (const file of plan.protectedFiles) if (await exists(path.join(root, file))) preserved.set(file, await digest(await safePath(root, file)));
  // Recheck all targets before making the first irreversible change.
  for (const file of plan.files) {
    const stat = await fs.stat(await safePath(root, file.path));
    if (stat.size !== file.bytes) throw new Error(`Asset changed after planning: ${file.path}`);
  }
  for (const folder of plan.directories) await safePath(root, folder);
  for (const file of plan.files) await fs.unlink(await safePath(root, file.path));
  for (const folder of plan.directories) {
    const absolute = await safePath(root, folder);
    // Every child file has been inspected and deleted; remove only empty folders.
    const clearEmpty = async directory => {
      for (const entry of await fs.readdir(directory, { withFileTypes: true })) {
        if (!entry.isDirectory() || entry.isSymbolicLink()) throw new Error(`Cleanup folder changed: ${directory}`);
        const child = path.join(directory, entry.name);
        await safePath(root, relative(root, child));
        await clearEmpty(child);
      }
      await fs.rmdir(directory);
    };
    await clearEmpty(absolute);
  }
  for (const [file, before] of preserved) if (await digest(await safePath(root, file)) !== before) throw new Error(`Kept asset changed: ${file}`);
  const statePath = path.join(root, store, 'state.json');
  const state = await fs.readFile(statePath, 'utf8').then(JSON.parse).catch(error => { if (error.code === 'ENOENT') return { kept: [] }; throw error; });
  state.kept = state.kept.filter(id => !plan.characters.some(c => c.id === id));
  await fs.mkdir(path.dirname(statePath), { recursive: true });
  await fs.writeFile(statePath, JSON.stringify(state, null, 2) + '\n');
  const report = { ...plan, status: 'complete', verifiedKeptFiles: preserved.size };
  delete report.protectedFiles;
  await fs.mkdir(path.join(root, store, 'deleted'), { recursive: true });
  await fs.writeFile(path.join(root, store, 'deleted', plan.id + '.json'), JSON.stringify(report, null, 2) + '\n');
  return report;
}

export async function deleteCharacters(root, ids) { return executeDeletion(await planDeletion(root, { ids })); }
