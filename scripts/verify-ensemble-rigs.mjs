import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { readFile, writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
import { captureRig } from '../src/retarget.ts';
import { settle, finalePair } from '../src/ensemble.ts';

// Real geometry/skeletons, without uploading their large textures to the GPU.
globalThis.ProgressEvent ??= class { constructor(type, props) { Object.assign(this, { type }, props); } };
async function actor(id) {
  const bytes = await readFile(`assets/public/models/${id}.glb`), size = bytes.readUInt32LE(12);
  const json = JSON.parse(bytes.subarray(20, 20 + size));
  delete json.images; delete json.textures; delete json.samplers;
  json.materials = (json.materials ?? []).map(() => ({}));
  const text = Buffer.from(JSON.stringify(json)), padded = Buffer.alloc(Math.ceil(text.length / 4) * 4, 32); text.copy(padded);
  const tail = bytes.subarray(20 + size), glb = Buffer.alloc(20 + padded.length + tail.length);
  bytes.copy(glb, 0, 0, 12); glb.writeUInt32LE(glb.length, 8); glb.writeUInt32LE(padded.length, 12); glb.writeUInt32LE(0x4e4f534a, 16); padded.copy(glb, 20); tail.copy(glb, 20 + padded.length);
  const model = (await new GLTFLoader().parseAsync(glb.buffer.slice(glb.byteOffset, glb.byteOffset + glb.length), '')).scene;
  const box = new THREE.Box3().setFromObject(model), center = box.getCenter(new THREE.Vector3()), scale = 2.5 / box.getSize(new THREE.Vector3()).y;
  model.scale.multiplyScalar(scale); model.position.set(-center.x * scale, -box.min.y * scale, -center.z * scale);
  const performer = new THREE.Group(); performer.add(model); performer.updateMatrixWorld(true);
  return { performer, rig: captureRig(model) };
}
const palm = (rig, side) => {
  const hand = rig.get(`${side}hand`).node, middle = rig.get(`${side}handmiddle1`).node;
  return hand.getWorldPosition(new THREE.Vector3()).lerp(middle.getWorldPosition(new THREE.Vector3()), .55);
};
const lead = await actor('spider-man-bnd'), results = [];
for (const id of ['spider-man-bnd', 'x-bot', 'mario', 'hornet', 'samus']) {
  const backup = await actor(id), stand = new THREE.Group(); stand.add(backup.performer);
  for (const sign of [-1, 1]) {
    stand.position.x = sign * 1.05; stand.updateMatrixWorld(true);
    settle(lead, 1); settle(backup, 1); finalePair(lead, backup, sign, 1);
    let side = sign < 0 ? 'left' : 'right';
    if (!backup.rig.has(`${side}handmiddle1`)) side = side === 'left' ? 'right' : 'left';
    const gap = palm(lead.rig, sign < 0 ? 'right' : 'left').distanceTo(palm(backup.rig, side));
    assert.ok(gap < .055, `${id} ${sign}: palms miss (${gap}m)`);
    results.push({ character: id, side: sign, gap });
  }
  console.log(`${id}: both high-fives meet`);
}
await writeFile('artifacts/backups/rig-contacts.json', JSON.stringify(results, null, 2));
