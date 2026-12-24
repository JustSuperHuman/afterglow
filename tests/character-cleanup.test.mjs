import test from 'node:test';
import assert from 'node:assert/strict';
import { promises as fs } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { removeCharacters, listCharacters, listRemoved } from '../scripts/character-library.mjs';
import { planDeletion, executeDeletion, deleteCharacters, listDeleted } from '../scripts/character-cleanup.mjs';

async function fixture(t) {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'character-cleanup-test-'));
  t.after(() => fs.rm(root, { recursive: true, force: true }));
  const put = async (relative, data) => { const file = path.join(root, relative); await fs.mkdir(path.dirname(file), { recursive: true }); await fs.writeFile(file, data); };
  await put('assets/public/models/alpha.glb', 'alpha');
  await put('assets/public/models/beta.glb', 'beta');
  await put('assets/public/models/thumbs/alpha.png', 'alpha-preview');
  await put('assets/reference/alpha/skin.png', 'alpha-texture');
  await put('assets/reference/beta/skin.png', 'beta-texture');
  await put('assets/public/motions/library.json.gz', 'shared-motions');
  await put('assets/character-review/state.json', JSON.stringify({ kept: ['alpha', 'beta'] }));
  return { root, put };
}

test('permanent deletion clears model, textures and build copies and preserves the kept collection', async t => {
  const { root, put } = await fixture(t);
  await put('dist/models/alpha.glb', 'old-alpha-copy');
  await put('native/publish/Assets/models/alpha.glb', 'published-alpha-copy');
  await put('native/publish/Assets/models/beta.glb', 'published-beta-copy');
  const report = await deleteCharacters(root, ['alpha']);
  for (const file of ['assets/public/models/alpha.glb', 'assets/public/models/thumbs/alpha.png', 'assets/reference/alpha', 'dist/models/alpha.glb', 'native/publish/Assets/models/alpha.glb']) await assert.rejects(fs.access(path.join(root, file)));
  assert.equal(await fs.readFile(path.join(root, 'assets/reference/beta/skin.png'), 'utf8'), 'beta-texture');
  assert.equal(await fs.readFile(path.join(root, 'native/publish/Assets/models/beta.glb'), 'utf8'), 'published-beta-copy');
  assert.equal(await fs.readFile(path.join(root, 'assets/public/motions/library.json.gz'), 'utf8'), 'shared-motions');
  assert.deepEqual(JSON.parse(await fs.readFile(path.join(root, 'assets/character-review/state.json'))).kept, ['beta']);
  assert.equal(report.status, 'complete');
  assert.equal((await listDeleted(root)).length, 1);
  assert.deepEqual(await listRemoved(root), []);
});

test('purging prior removals erases the recovery payload and dedicated source folder', async t => {
  const { root } = await fixture(t);
  await removeCharacters(root, ['alpha']);
  const plan = await planDeletion(root, { removed: true });
  assert.equal(plan.characters[0].id, 'alpha');
  await executeDeletion(plan);
  assert.deepEqual(await listRemoved(root), []);
  await assert.rejects(fs.access(path.join(root, 'assets/reference/alpha')));
  assert.deepEqual((await listCharacters(root)).map(c => c.id), ['beta']);
});

test('older application builds are removed while the current native publish is preserved', async t => {
  const { root, put } = await fixture(t);
  await put('release/debbie-v3/resources/app.asar', 'obsolete');
  await put('native/publish/Afterglow.exe', 'current-app');
  const plan = await planDeletion(root, { olderBuilds: true });
  assert.deepEqual(plan.olderBuilds, ['release/debbie-v3']);
  await executeDeletion(plan);
  await assert.rejects(fs.access(path.join(root, 'release/debbie-v3')));
  assert.equal(await fs.readFile(path.join(root, 'native/publish/Afterglow.exe'), 'utf8'), 'current-app');
});

test('shared Chibi thumbnail survives permanent removal of the alternate model', async t => {
  const { root, put } = await fixture(t);
  await put('assets/public/models/chibi-dance.glb', 'dance');
  await put('assets/public/models/chibi-idle.glb', 'alternate');
  await put('assets/public/models/thumbs/chibi-idle.jpg', 'shared');
  await put('native/Afterglow.Core/Data/catalog.json', JSON.stringify({ characters: [{ id: 'chibi-idle', file: 'chibi-dance.glb', thumbnail: 'chibi-idle.jpg' }] }));
  await deleteCharacters(root, ['chibi-original']);
  assert.equal(await fs.readFile(path.join(root, 'assets/public/models/chibi-dance.glb'), 'utf8'), 'dance');
  assert.equal(await fs.readFile(path.join(root, 'assets/public/models/thumbs/chibi-idle.jpg'), 'utf8'), 'shared');
});

test('unknown IDs and linked texture folders fail before deleting any assets', async t => {
  const { root, put } = await fixture(t);
  await assert.rejects(deleteCharacters(root, ['alpha', '../elsewhere']));
  await put('private/foreign.png', 'foreign');
  await fs.symlink(path.join(root, 'private'), path.join(root, 'assets/reference/alpha/linked'), 'junction');
  await assert.rejects(deleteCharacters(root, ['alpha']), /Linked/);
  assert.equal(await fs.readFile(path.join(root, 'assets/public/models/alpha.glb'), 'utf8'), 'alpha');
  assert.equal(await fs.readFile(path.join(root, 'private/foreign.png'), 'utf8'), 'foreign');
});
