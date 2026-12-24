// The exercise page: a performer repeats a library clip and the visitor moves the camera.
// Nothing is solved here. scripts/mocap/exercise-web.mjs bakes every frame as the studio's review player draws it
// (joints, pose correctives, equipment); this page blends neighbouring frames and puts them on the model. The one
// piece of the studio it carries is the skin shader, because the correctives were shaped for that skin.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { installDualQuaternionSkinning } from '../../../src/dual-quaternion-skinning.ts';

type Track = { rest: number[]; p: number; q: number };
type Clip = { fps: number; frames: number; seconds: number; fit: number[]; root: Track; floats: Float32Array; shorts: Int16Array;
  bones: (Track & { name: string })[]; morphs: { name: string; rest: number; w: number }[]; props: (Track & { object: unknown })[] };
type Exercise = { name: string; performer: string; equipment: string; top: number; model: string; clip: string; video: string };
type Character = { url: string; model: THREE.Object3D; bones: Map<string, THREE.Object3D>; slots: Map<string, { mesh: THREE.Mesh; index: number }[]> };

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const stage = $('stage'), canvas = $<HTMLCanvasElement>('view'), film = $<HTMLVideoElement>('film');
const sentence = (text: string) => text.charAt(0) + text.slice(1).toLowerCase();
const equipment: Record<string, string> = { barbell: 'Barbell', dumbbells: 'Dumbbells', '': 'Bodyweight' };
const megabytes = (bytes: number) => `${(bytes / 1048576).toFixed(1)} MB`;
const icon = (paths: string) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths}</svg>`;
const icons = { play: icon('<polygon points="6 3 20 12 6 21 6 3"/>'), pause: icon('<rect x="14" y="4" width="4" height="16" rx="1"/><rect x="6" y="4" width="4" height="16" rx="1"/>') };

// ---------------------------------------------------------------- the stage: the review player's white studio
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
const touch = matchMedia('(pointer: coarse)').matches;
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.05;
const scene = new THREE.Scene();
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), .04).texture;
const camera = new THREE.PerspectiveCamera(34, 1, .1, 60);
const key = new THREE.DirectionalLight(0xffffff, 2.1); key.position.set(2.5, 6, 4.5); key.castShadow = true;
key.shadow.mapSize.set(touch ? 1024 : 2048, touch ? 1024 : 2048); Object.assign(key.shadow.camera, { left: -4, right: 4, top: 5, bottom: -2, near: 1, far: 16 }); key.shadow.bias = -.0004;
const rim = new THREE.DirectionalLight(0xffffff, .7); rim.position.set(-4, 3, -4);
scene.add(key, rim, new THREE.HemisphereLight(0xffffff, 0xd9dde3, 1.15));
const floor = new THREE.Mesh(new THREE.CircleGeometry(12, 48), new THREE.ShadowMaterial({ opacity: .2 }));
floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);
const performer = new THREE.Group(); scene.add(performer);
const controls = new OrbitControls(camera, canvas);
Object.assign(controls, { enableDamping: true, dampingFactor: .08, minDistance: 1.6, maxDistance: 16, maxPolarAngle: Math.PI * .5, zoomToCursor: true });

/** Stand back far enough to see the floor, the performer and `top` (stage units; a performer is 2.5 tall), a little to one side. */
function frame(top: number) {
  const aspect = camera.aspect, half = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  const distance = Math.max(top * 1.3 / 2 / half, 2.3 / 2 / (half * aspect));
  controls.target.set(0, top * .43, 0);
  camera.position.set(Math.sin(.5) * distance, top * .43 + distance * .12, Math.cos(.5) * distance); controls.update();
}
/** A link may fix the moment and the camera: ?at=<seconds> holds that moment, ?orbit=<turn>,<tilt>,<distance>[,<x>,<y>,<z>] in degrees and stage units. */
function linked() {
  const query = new URLSearchParams(location.search), at = query.get('at'), orbit = query.get('orbit')?.split(',').map(Number);
  if (at !== null && playing) { time = Number(at) || 0; setPaused(true); }
  if (orbit && orbit.length >= 3 && orbit.every(Number.isFinite)) {
    if (orbit.length >= 6) controls.target.set(orbit[3], orbit[4], orbit[5]);
    const turn = THREE.MathUtils.degToRad(orbit[0]), tilt = THREE.MathUtils.degToRad(orbit[1]);
    camera.position.set(Math.sin(turn) * Math.cos(tilt), Math.sin(tilt), Math.cos(turn) * Math.cos(tilt)).multiplyScalar(orbit[2]).add(controls.target); controls.update();
  }
}
function resize() {
  const width = stage.clientWidth, height = stage.clientHeight; if (!width || !height) return;
  renderer.setSize(width, height, false); camera.aspect = width / height; camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(stage); resize();

// ---------------------------------------------------------------- loading
const wait = $('wait'), waitText = $('wait-text'), waitBar = $('wait-bar'), waitSize = $('wait-size'), fail = $('fail');
const progress = (text: string, loaded = 0, total = 0) => {
  wait.hidden = false; fail.hidden = true; stage.setAttribute('aria-busy', 'true'); waitText.textContent = text;
  waitBar.style.width = total ? `${Math.min(100, loaded / total * 100).toFixed(1)}%` : '0';
  waitSize.textContent = total ? `${megabytes(loaded)} of ${megabytes(total)}` : ' ';
};
async function download(url: string, text: string) {
  const response = await fetch(url); if (!response.ok || !response.body) throw new Error(`${url}: ${response.status}`);
  const total = Number(response.headers.get('content-length')) || 0, reader = response.body.getReader(), parts: Uint8Array[] = []; let loaded = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); loaded += value.length; progress(text, loaded, total); }
  const bytes = new Uint8Array(loaded); let at = 0; for (const part of parts) { bytes.set(part, at); at += part.length; }
  return bytes.buffer;
}

const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
let character: Character | null = null;
/** One performer on the stage at a time: a phone has room for one. */
async function cast(url: string, name: string) {
  if (character?.url === url) return character;
  const gltf = await loader.parseAsync(await download(url, `Loading ${name}…`), '');
  if (character) {
    performer.remove(character.model);
    character.model.traverse(object => {
      const mesh = object as THREE.Mesh; if (!mesh.isMesh) return;
      mesh.geometry.dispose();
      for (const material of [mesh.material].flat() as THREE.MeshStandardMaterial[]) { for (const value of Object.values(material)) if ((value as THREE.Texture)?.isTexture) (value as THREE.Texture).dispose(); material.dispose(); }
    });
  }
  const model = gltf.scene, parser = gltf.parser as any, bones = new Map<string, THREE.Object3D>(), slots: Character['slots'] = new Map();
  model.traverse(object => {
    // Joints by the names the model file gives them: the loader renames a node that shares its name with a mesh.
    if ((object as THREE.Bone).isBone) bones.set(parser.json.nodes[parser.associations.get(object)?.nodes]?.name ?? object.name, object);
    const mesh = object as THREE.Mesh; if (!mesh.isMesh) return;
    mesh.frustumCulled = false; mesh.castShadow = true; mesh.receiveShadow = true;
    for (const [shape, index] of Object.entries(mesh.morphTargetDictionary ?? {})) slots.set(shape, [...(slots.get(shape) ?? []), { mesh, index }]);
  });
  installDualQuaternionSkinning(model);
  performer.add(model);
  return character = { url, model, bones, slots };
}
async function loadClip(url: string): Promise<Clip> {
  const buffer = await (await fetch(url)).arrayBuffer(), length = new DataView(buffer).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length))), at = 4 + length;
  return { ...header, floats: new Float32Array(buffer, at, header.floats), shorts: new Int16Array(buffer, at + header.floats * 4, header.shorts) };
}

// ---------------------------------------------------------------- playback: blend two baked frames
const place = (object: THREE.Object3D, rest: number[]) => { object.position.fromArray(rest, 0); object.quaternion.fromArray(rest, 3); object.scale.fromArray(rest, 7); };
type Mover = { object: THREE.Object3D; track: Track };
let playing: { clip: Clip; movers: Mover[]; shapes: { w: number; slots: { mesh: THREE.Mesh; index: number }[] }[]; held: THREE.Object3D[] } | null = null;
let time = 0, rate = 1, paused = false;
const before = new THREE.Quaternion(), after = new THREE.Quaternion();
function pose(seconds: number) {
  if (!playing) return;
  const { clip, movers, shapes } = playing, at = seconds * clip.fps, low = Math.floor(at) % clip.frames, high = (low + 1) % clip.frames, mix = at - Math.floor(at);
  for (const { object, track } of movers) {
    if (track.p >= 0) { const a = track.p + low * 3, b = track.p + high * 3, f = clip.floats; object.position.set(f[a] + (f[b] - f[a]) * mix, f[a + 1] + (f[b + 1] - f[a + 1]) * mix, f[a + 2] + (f[b + 2] - f[a + 2]) * mix); }
    if (track.q >= 0) object.quaternion.copy(before.fromArray(clip.shorts, track.q + low * 4).normalize()).slerp(after.fromArray(clip.shorts, track.q + high * 4).normalize(), mix);
  }
  for (const { w, slots } of shapes) { const value = (clip.shorts[w + low] + (clip.shorts[w + high] - clip.shorts[w + low]) * mix) / 32767; for (const slot of slots) slot.mesh.morphTargetInfluences![slot.index] = value; }
}
function start(clip: Clip, onto: Character) {
  for (const object of playing?.held ?? []) { scene.remove(object); object.traverse(part => { const mesh = part as THREE.Mesh; if (mesh.isMesh) { mesh.geometry.dispose(); ([mesh.material].flat() as THREE.Material[]).forEach(material => material.dispose()); } }); }
  place(onto.model, clip.fit); place(performer, clip.root.rest);
  const movers: Mover[] = [{ object: performer, track: clip.root }];
  for (const bone of clip.bones) { const object = onto.bones.get(bone.name); if (!object) continue; place(object, bone.rest); if (bone.p >= 0 || bone.q >= 0) movers.push({ object, track: bone }); }
  for (const slots of onto.slots.values()) for (const slot of slots) slot.mesh.morphTargetInfluences![slot.index] = 0;
  for (const morph of clip.morphs) if (morph.w < 0 && morph.rest) for (const slot of onto.slots.get(morph.name) ?? []) slot.mesh.morphTargetInfluences![slot.index] = morph.rest;   // a key this clip holds still
  const shapes = clip.morphs.filter(morph => morph.w >= 0 && onto.slots.has(morph.name)).map(morph => ({ w: morph.w, slots: onto.slots.get(morph.name)! }));
  const held = clip.props.map(prop => {
    const object = new THREE.ObjectLoader().parse(prop.object); object.matrixAutoUpdate = true; place(object, prop.rest);
    object.traverse(part => { part.castShadow = true; }); scene.add(object); movers.push({ object, track: prop }); return object;
  });
  playing = { clip, movers, shapes, held }; time = 0; pose(0);
}

// ---------------------------------------------------------------- the page
let exercises: Exercise[] = [], current = -1, request = 0, opened = false;
const list = $('list'), play = $('play'), clipBox = $('clip'), clipToggle = $('clip-toggle'), hint = $('hint');
async function show(index: number) {
  const exercise = exercises[index], mine = ++request; current = index;
  for (const [i, item] of [...list.children].entries()) item.setAttribute('aria-current', String(i === index));
  list.children[index]?.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'smooth' });
  $('name').textContent = sentence(exercise.name); $('performer').textContent = `Performed by ${exercise.performer}`;
  const pill = $('equipment'); pill.textContent = equipment[exercise.equipment] ?? exercise.equipment; pill.hidden = false;
  document.title = `${sentence(exercise.name)} · JustGains exercise library in 3D`;
  try {
    progress(character?.url === exercise.model ? `Loading ${sentence(exercise.name).toLowerCase()}…` : `Loading ${exercise.performer}…`);
    const [onto, clip] = await Promise.all([cast(exercise.model, exercise.performer), loadClip(exercise.clip)]);
    if (mine !== request) return;
    start(clip, onto); frame(exercise.top); if (!opened) { opened = true; linked(); }
    film.src = exercise.video; film.playbackRate = rate; if (!paused && !clipBox.hidden) film.play().catch(() => {});
    wait.hidden = true; stage.setAttribute('aria-busy', 'false');
    if (!sessionStorage.getItem('xd-moved')) hint.removeAttribute('data-seen');
  } catch (error) {
    if (mine !== request) return;
    console.error(error); wait.hidden = true; fail.hidden = false; stage.setAttribute('aria-busy', 'false');
    $('fail-text').textContent = `${sentence(exercise.name)} didn’t load. Check your connection, then try again.`;
  }
}
$('retry').addEventListener('click', () => { if (current >= 0) show(current); else boot(); });
function setPaused(value: boolean) {
  paused = value; play.innerHTML = paused ? icons.play : icons.pause;
  const label = paused ? 'Play' : 'Pause'; play.setAttribute('aria-label', label); play.title = label;
  if (paused) film.pause(); else if (!clipBox.hidden) film.play().catch(() => {});
}
play.addEventListener('click', () => setPaused(!paused)); setPaused(false);
for (const button of document.querySelectorAll<HTMLButtonElement>('[data-rate]')) button.addEventListener('click', () => {
  rate = Number(button.dataset.rate); film.playbackRate = rate;
  for (const other of document.querySelectorAll('[data-rate]')) other.setAttribute('aria-pressed', String(other === button));
});
clipToggle.addEventListener('click', () => {
  const on = clipBox.hidden; clipBox.hidden = !on; clipToggle.setAttribute('aria-pressed', String(on));
  if (on && playing) { film.currentTime = time % playing.clip.seconds; if (!paused) film.play().catch(() => {}); } else film.pause();
});
$('reset').addEventListener('click', () => { if (current >= 0) frame(exercises[current].top); });
$('hint-turn').textContent = 'Drag to look around';
$('hint-zoom').textContent = touch ? 'Pinch to zoom' : 'Scroll to zoom';
$('hint-move').textContent = touch ? 'Two fingers to move' : 'Right-drag to move';
controls.addEventListener('start', () => { hint.setAttribute('data-seen', ''); sessionStorage.setItem('xd-moved', '1'); });
addEventListener('keydown', event => {
  if ((event.target as HTMLElement).closest('button, a, input') && event.key === ' ') return;
  if (event.key === ' ') { event.preventDefault(); setPaused(!paused); }
  else if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') { if (!exercises.length) return; show((current + (event.key === 'ArrowRight' ? 1 : exercises.length - 1)) % exercises.length); }
});

let last = performance.now();
renderer.setAnimationLoop(now => {
  const step = Math.min(.1, (now - last) / 1000); last = now;
  if (playing && !paused) {
    time += step * rate;
    // The clip beside the performer keeps the performer's time, not its own.
    if (!clipBox.hidden && film.readyState > 1 && Math.abs((film.currentTime - time % playing.clip.seconds + playing.clip.seconds * 1.5) % playing.clip.seconds - playing.clip.seconds / 2) > .12) film.currentTime = time % playing.clip.seconds;
  }
  pose(time); controls.update(); renderer.render(scene, camera);
});

async function boot() {
  try {
    progress('Loading the exercises…');
    const manifest = await (await fetch('./manifest.json', { cache: 'no-cache' })).json(); exercises = manifest.exercises;
    list.replaceChildren(...exercises.map((exercise, index) => {
      const item = document.createElement('button'); item.type = 'button'; item.className = 'xd-item';
      const name = document.createElement('b'), who = document.createElement('span');
      name.textContent = sentence(exercise.name); who.textContent = `${exercise.performer} · ${equipment[exercise.equipment] ?? exercise.equipment}`;
      item.append(name, who); item.addEventListener('click', () => show(index)); return item;
    }));
    const asked = Number(new URLSearchParams(location.search).get('exercise')); await show(asked >= 1 && asked <= exercises.length ? asked - 1 : 0);
  } catch (error) {
    console.error(error); wait.hidden = true; fail.hidden = false; stage.setAttribute('aria-busy', 'false');
    $('fail-text').textContent = 'The exercises didn’t load. Check your connection, then try again.';
  }
}
if (!renderer.capabilities.isWebGL2) { wait.hidden = true; fail.hidden = false; $('retry').hidden = true; $('fail-text').textContent = 'This page needs 3D graphics (WebGL 2), which this browser has turned off.'; }
else boot();
