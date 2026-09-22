import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, writeFile, mkdir, rename, unlink, open, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { musicLibrary } from '../electron/music-library.cjs';

test('folder discovery and reads follow added, renamed and removed audio files', async t => {
  const root = await mkdtemp(path.join(os.tmpdir(), 'afterglow-music-test-'));
  t.after(async () => { assert.ok(root.startsWith(path.join(os.tmpdir(), 'afterglow-music-test-'))); await rm(root, { recursive: true, force: true }); });
  const library = musicLibrary(path.join(root, 'MP3s'));
  assert.deepEqual((await library.list()).tracks, []);
  await writeFile(path.join(library.folder, 'Rock & Roll.MP3'), 'audio-one');
  await writeFile(path.join(library.folder, 'Song 2.wav'), 'audio-two');
  await writeFile(path.join(library.folder, 'copy.mp3.part'), 'unfinished');
  await writeFile(path.join(library.folder, 'empty.mp3'), '');
  await writeFile(path.join(library.folder, 'notes.txt'), 'notes');
  await mkdir(path.join(library.folder, 'subfolder.mp3'));
  assert.deepEqual((await library.list()).tracks.map(t => t.id), ['Rock & Roll.MP3', 'Song 2.wav']);
  const track = await library.read('Rock & Roll.MP3');
  assert.equal(track.name, 'Rock & Roll'); assert.equal(track.bytes.toString(), 'audio-one');
  await rename(path.join(library.folder, 'Song 2.wav'), path.join(library.folder, 'New title.wav'));
  assert.ok((await library.list()).tracks.some(t => t.id === 'New title.wav'));
  await unlink(path.join(library.folder, 'Rock & Roll.MP3'));
  await assert.rejects(library.read('Rock & Roll.MP3'), /moved or removed/);
});

test('library rejects arbitrary paths, empty files and oversized audio before reading bytes', async t => {
  const root = await mkdtemp(path.join(os.tmpdir(), 'afterglow-music-test-'));
  t.after(async () => { assert.ok(root.startsWith(path.join(os.tmpdir(), 'afterglow-music-test-'))); await rm(root, { recursive: true, force: true }); });
  const library = musicLibrary(root);
  for (const id of ['../outside.mp3', '..\\outside.mp3', 'C:\\outside.mp3', '/outside.mp3', 'file.mp3:stream', 'notes.txt', {}, null]) await assert.rejects(library.read(id), /Choose an audio file/);
  await writeFile(path.join(root, 'empty.mp3'), '');
  await assert.rejects(library.read('empty.mp3'), /not ready/);
  const large = await open(path.join(root, 'large.mp3'), 'w');
  await large.truncate(250 * 1024 * 1024 + 1); await large.close();
  await assert.rejects(library.read('large.mp3'), /under 250 MB/);
});
