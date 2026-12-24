// The web app's loader on the CPU only: pictures are stubbed, everything else is real.
import { readFileSync } from 'node:fs'; import * as THREE from 'three'; import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
globalThis.self = globalThis; let warned = 0; console.warn = () => { warned++; }; const out = {};
for (const file of process.argv.slice(2)) {
  const b = readFileSync(file), t = performance.now(), loader = new GLTFLoader(); loader.register(() => ({ name: 'stub', loadTexture: async () => new THREE.Texture() }));
  const g = await loader.parseAsync(b.buffer.slice(b.byteOffset, b.byteOffset + b.length), ''); const ms = performance.now() - t; let live = 0, bytes = 0, bad = 0; const parts = [];
  g.scene.updateMatrixWorld(true);
  g.scene.traverse(o => { if (!o.isMesh) return; const m = o.geometry.morphAttributes, n = o.geometry.attributes.position.count, seen = new Map(); let k = 0;
    for (let i = 0; i < (m.position?.length ?? 0); i++) { const on = [m.position[i], m.normal?.[i]].some(a => a && (seen.has(a) ? seen.get(a) : (seen.set(a, a.array.some(v => v !== 0)), seen.get(a)))); if (on) k++; }
    live += k; const w = Math.min(n, 16384), h = Math.ceil(n * 2 / w); bytes += k * Math.ceil(n * 2 / 16384) * 16384 * 16; for (const a of Object.values(o.geometry.attributes)) for (let i = 0; i < Math.min(a.count, 5000); i++) if (!Number.isFinite(a.getX(i))) bad++; parts.push(`${o.material.name}:${k}`); });
  const v = new THREE.Vector3(), pts = []; g.scene.traverse(o => { if (!o.isSkinnedMesh || !o.morphTargetInfluences) return; o.morphTargetInfluences.fill(0); for (const [n, w] of [['ArmPoseLeftUp60', .9], ['ArmPoseRightUp60', .9], ['ResponseLeftShoulderRoll', -.8], ['Smile', .5]]) if (n in o.morphTargetDictionary) o.morphTargetInfluences[o.morphTargetDictionary[n]] = w; if (/head$/.test(o.material.name) && /Ms/.test(o.material.name)) return; for (let i = 0; i < o.geometry.attributes.position.count; i += 97) { o.getVertexPosition(i, v); pts.push(v.x, v.y, v.z); } });
  out[file] = pts; console.log(file.split(/[\\/]/).slice(-2).join('/'), `parsed in ${(ms / 1000).toFixed(1)} s, live shapes ${live}, shape memory on the graphics card ~${(bytes / 1e6).toFixed(0)} MB, bad numbers ${bad}, loader warnings ${warned}`); warned = 0; void (``);
}
const [a, b] = Object.values(out); const tall = a.reduce((m, x, i) => i % 3 === 1 ? Math.max(m, x) : m, 0) / 1.8; let far = 0; for (let i = 0; i < a.length; i++) far = Math.max(far, Math.abs(a[i] - b[i])); console.log(`  posed points: ${a.length / 3} vs ${b.length / 3}, furthest apart ${(far / tall * 1000).toFixed(3)} mm`);
