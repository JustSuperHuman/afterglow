import { readFile, writeFile } from 'node:fs/promises';
const bytes = await readFile('assets/reference/motion-candidates/canonical-rig.glb');
const gltf = JSON.parse(bytes.subarray(20, 20 + bytes.readUInt32LE(12)));
const bones = new Set(gltf.skins.flatMap(skin => skin.joints));
const parents = new Map(); gltf.nodes.forEach((node, i) => node.children?.forEach(child => parents.set(child, i)));
const keep = new Set(bones);
for (const bone of bones) { let index = bone; while (parents.has(index)) { index = parents.get(index); keep.add(index); } }
const indices = [...keep].sort((a, b) => a - b), remap = new Map(indices.map((index, i) => [index, i]));
const nodes = indices.map(index => {
  const node = gltf.nodes[index];
  return { name: node.name, bone: bones.has(index), children: (node.children ?? []).filter(i => keep.has(i)).map(i => remap.get(i)), translation: node.translation, rotation: node.rotation, scale: node.scale, matrix: node.matrix };
});
await writeFile('assets/reference/motions/canonical-rig.json', JSON.stringify({ nodes, roots: indices.filter(i => !keep.has(parents.get(i))).map(i => remap.get(i)) }));
console.log(`${bones.size} canonical bones, no meshes or textures required`);
