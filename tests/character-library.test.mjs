import test from 'node:test';
import assert from 'node:assert/strict';
import { promises as fs } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { listCharacters, listRemoved, removeCharacters, restoreCharacters, setKept, allowedMedia, safePath } from '../scripts/character-library.mjs';

async function fixture(t) {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'character-library-test-'));
  t.after(() => fs.rm(root, { recursive: true, force: true }));
  const put = async (relative, content) => { const file = path.join(root, relative); await fs.mkdir(path.dirname(file), { recursive: true }); await fs.writeFile(file, content); };
  await put('assets/public/models/alpha.glb', 'alpha-model');
  await put('assets/public/models/beta.glb', 'beta-model');
  await put('assets/public/models/thumbs/alpha.png', 'alpha-preview');
  await put('assets/reference/alpha/source.blend', 'editable-source');
  return { root, put };
}

test('remove and restore move the real files, preserve source files and saved keeper decisions', async t => {
  const { root } = await fixture(t);
  await setKept(root, ['alpha'], true);
  const batch = await removeCharacters(root, ['alpha']);
  assert.deepEqual((await listCharacters(root)).map(c => c.id), ['beta']);
  assert.equal((await listRemoved(root)).length, 1);
  assert.equal(await fs.readFile(path.join(root, 'assets/reference/alpha/source.blend'), 'utf8'), 'editable-source');
  await restoreCharacters(root, batch.id);
  assert.equal((await listCharacters(root)).find(c => c.id === 'alpha').kept, true);
  assert.equal(await fs.readFile(path.join(root, 'assets/public/models/alpha.glb'), 'utf8'), 'alpha-model');
  assert.equal(await fs.readFile(path.join(root, 'assets/public/models/thumbs/alpha.png'), 'utf8'), 'alpha-preview');
  assert.deepEqual(await listRemoved(root), []);
});

test('unknown IDs and paths are rejected before any file moves', async t => {
  const { root } = await fixture(t);
  await assert.rejects(removeCharacters(root, ['alpha', '../../elsewhere']));
  assert.equal((await listCharacters(root)).length, 2);
  await assert.rejects(allowedMedia(root, 'assets/reference/alpha/source.blend'));
  await assert.rejects(safePath(root, '../outside.glb', { missing: true }));
  await assert.rejects(removeCharacters(root, []));
});

test('a Color dancer and its editable models share one review entry', async t => {
  const { root, put } = await fixture(t);
  await put('assets/public/models/mr-color.glb', 'dance-export');
  await put('assets/characters/mr-color/model/mrcolor_v2_acc.blend', 'dressed-source');
  await put('assets/characters/mr-color/model/mrcolor_v2.blend', 'base-source');
  const entries = (await listCharacters(root)).filter(c => c.id === 'mr-color');
  assert.equal(entries.length, 1);
  assert.equal(entries[0].format, 'GLB + Blender');
  assert.equal(entries[0].variants.length, 2);
  assert.equal(entries[0].file, 'assets/public/models/mr-color.glb');
  assert.equal(entries[0].ownedFiles.filter(file => file.endsWith('.blend')).length, 2);
});

test('Mr. Color lists the v3 sources ahead of the superseded v2 sources', async t => {
  const { root, put } = await fixture(t);
  await put('assets/public/models/mr-color.glb', 'dance-export');
  for (const file of ['mrcolor_v3_acc.blend', 'mrcolor_v3.blend', 'mrcolor_v2_acc.blend', 'mrcolor_v2.blend']) await put(`assets/characters/mr-color/model/${file}`, file);
  const [entry] = (await listCharacters(root)).filter(c => c.id === 'mr-color');
  assert.deepEqual(entry.variants.map(v => v.label), ['Dressed source', 'Base source', 'Dressed v2 source', 'Base v2 source']);
  assert.ok(entry.variants[0].file.endsWith('mrcolor_v3_acc.blend'));
});

test('restore refuses collisions without partially restoring the batch', async t => {
  const { root, put } = await fixture(t);
  const batch = await removeCharacters(root, ['alpha', 'beta']);
  await put('assets/public/models/beta.glb', 'new-beta');
  await assert.rejects(restoreCharacters(root, batch.id), /overwrite/);
  await assert.rejects(fs.access(path.join(root, 'assets/public/models/alpha.glb')));
  assert.equal(await fs.readFile(path.join(root, 'assets/public/models/beta.glb'), 'utf8'), 'new-beta');
  assert.equal((await listRemoved(root)).length, 1);
});

test('shared Chibi preview survives removal of either alternate model', async t => {
  const { root, put } = await fixture(t);
  await put('assets/public/models/chibi-dance.glb', 'dance');
  await put('assets/public/models/chibi-idle.glb', 'alternate');
  await put('assets/public/models/thumbs/chibi-idle.jpg', 'shared-preview');
  await put('native/Afterglow.Core/Data/catalog.json', JSON.stringify({ characters: [{ id: 'chibi-idle', name: 'Chibi', file: 'chibi-dance.glb', thumbnail: 'chibi-idle.jpg' }] }));
  await removeCharacters(root, ['chibi-original']);
  assert.equal(await fs.readFile(path.join(root, 'assets/public/models/thumbs/chibi-idle.jpg'), 'utf8'), 'shared-preview');
});

test('a symlink to a file outside the workspace cannot be served or removed', async t => {
  const { root } = await fixture(t);
  const outside = await fs.mkdtemp(path.join(os.tmpdir(), 'character-library-outside-'));
  t.after(() => fs.rm(outside, { recursive: true, force: true }));
  const file = path.join(outside, 'outside.glb'); await fs.writeFile(file, 'outside');
  await fs.symlink(file, path.join(root, 'assets/public/models/linked.glb'));
  await assert.rejects(removeCharacters(root, ['linked']), /outside|Linked/);
  assert.equal(await fs.readFile(file, 'utf8'), 'outside');
});
