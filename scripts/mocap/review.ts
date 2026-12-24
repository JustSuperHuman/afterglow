// Review stage for captured dances. It plays a clip through the app's own
// retargeter and Choreographer (seam blend, grounding, foot IK), so a review
// frame shows what the studio will show. Driven frame by frame by review.mjs.
//
// Exercise clips (exercise_clip.py) use mode=raw with: planted=1 (planted feet are pinned to the
// floor and their toes bend at the ball), theme=light (a white studio), pulse=0 (no count ring),
// prop=barbell|dumbbells (equipment held in hands closed round its handle; prop=handles draws the
// bare handles) and top=<units> (frame the floor and that height, e.g. 3.4 for arms overhead; a
// performer is 2.5). Either of planted and prop also repairs fingers whose last joint sits at the
// fingertip (exercise.ts); fingers=1 asks for that alone and fingers=0 shows the rig as it is.
//
// For close inspection (review-still.mjs): glb=<path> loads a model file from anywhere in the
// project, camera=x,y,z with target=x,y,z places the camera freely, follow=<bone> makes both
// relative to that bone, fov=<degrees> narrows the lens, mode=rest shows the character's rest pose
// (to judge a grip with the arm out of the way), marks=<bone>,<bone> puts a dot on each named
// joint and paint=1 colours the skin by the bone that moves it most. After a rendered frame,
// window.probe(bones) returns world positions and rotations and window.skinStats(bone) where the
// skin that bone moves lies relative to its joint.
// For the pose correctives of the Color dancers: window.morphs() gives their weights in the frame just
// rendered, window.correctivesOff = true draws without them (compare-correctives.mjs), window.poseDump()
// returns every joint's skin matrix for replaying the pose on the model file (pose-dump.mjs,
// scripts/audit-color-poses.py), and twist=a,b tries other shares of the arm's roll for the two
// upper-arm twist joints.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { captureRig, retarget, type RigRest } from '../../src/retarget.ts';
import { Choreographer } from '../../src/choreographer.ts';
import { holdEquipment, plantFeet, repairFingers, restHands } from './exercise.ts';

const params = new URLSearchParams(location.search);
const width = Number(params.get('w') ?? 720), height = Number(params.get('h') ?? 720);
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(1); renderer.setSize(width, height);
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.05;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d1016);
scene.fog = new THREE.Fog(0x0d1016, 9, 22);
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), .04).texture;
const camera = new THREE.PerspectiveCamera(34, width / height, .1, 60);
const view = params.get('view') ?? 'front';
if (view === 'side') camera.position.set(7.2, 1.5, .4); else if (view === 'three-quarter') camera.position.set(4.4, 1.7, 5.6); else camera.position.set(0, 1.45, 7.6);
camera.lookAt(0, 1.2, 0);
if (params.get('top')) {
  // Leave the upper 15% of the picture for a title: `top` sits at 16% of its height and the floor at 89%,
  // with room below for equipment that rests on the floor nearer the camera.
  const top = Number(params.get('top')), span = .89 - .16, visible = top / span, centre = top * (.89 - .5) / span;
  camera.position.set(0, centre + .3, visible / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)))); camera.lookAt(0, centre, 0);
}
// yaw=<degrees> swings the framed camera round the vertical axis through the performer (positive: anticlockwise seen from above,
// so a side-on lift like a bent-over row can be seen three-quarter on, as its library clip shows it).
if (params.get('yaw')) { const a = THREE.MathUtils.degToRad(Number(params.get('yaw'))), up = new THREE.Vector3(0, 1, 0); camera.position.applyAxisAngle(up, a); camera.rotateOnWorldAxis(up, a); }
const triple = (name: string, fallback: number[]) => (params.get(name)?.split(',').map(Number) ?? fallback) as [number, number, number];
const free = params.get('camera') ? { camera: new THREE.Vector3(...triple('camera', [0, 1.45, 7.6])), target: new THREE.Vector3(...triple('target', [0, 0, 0])) } : null;
if (free && !params.get('follow')) { camera.position.copy(free.camera); camera.lookAt(free.target); }
if (params.get('fov')) { camera.fov = Number(params.get('fov')); camera.updateProjectionMatrix(); }
const key = new THREE.DirectionalLight(0xffffff, 2.4); key.position.set(2.5, 6, 4.5); key.castShadow = true;
key.shadow.mapSize.set(2048, 2048); Object.assign(key.shadow.camera, { left: -4, right: 4, top: 5, bottom: -2, near: 1, far: 16 }); key.shadow.bias = -.0004;
scene.add(key, new THREE.HemisphereLight(0x9fb4ff, 0x20242c, .55));
const rim = new THREE.DirectionalLight(0x7aa2ff, 1.2); rim.position.set(-4, 3, -4); scene.add(rim);
const floor = new THREE.Mesh(new THREE.CircleGeometry(12, 64), new THREE.MeshStandardMaterial({ color: 0x181c24, roughness: .82, metalness: .1 }));
floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);
const grid = new THREE.GridHelper(12, 24, 0x39424f, 0x242a33); grid.position.y = .002; scene.add(grid);
// A ring that flashes on every count and brighter on count one.
const pulse = new THREE.Mesh(new THREE.RingGeometry(1.5, 1.56, 96), new THREE.MeshBasicMaterial({ color: 0x6ea8ff, transparent: true, opacity: 0 }));
pulse.rotation.x = -Math.PI / 2; pulse.position.y = .004; scene.add(pulse);

const performer = new THREE.Group(); scene.add(performer);
// glb=<path> loads a model file from anywhere in the project (an earlier build, an export waiting to be installed).
const gltf = await new GLTFLoader().loadAsync(params.get('glb') ? `/clip?path=${encodeURIComponent(params.get('glb')!)}` : `/models/${params.get('model') ?? 'aj'}.glb`);
const model = gltf.scene;
{
  const box = new THREE.Box3().setFromObject(model), size = box.getSize(new THREE.Vector3()), center = box.getCenter(new THREE.Vector3());
  const scale = 2.5 / Math.max(size.y, .001); model.scale.multiplyScalar(scale); model.position.set(-center.x * scale, -box.min.y * scale, -center.z * scale);
  model.traverse(object => { if (object instanceof THREE.Mesh) { object.frustumCulled = false; object.castShadow = true; object.receiveShadow = true; } });
}
performer.add(model); performer.updateMatrixWorld(true);
// twist=a,b: try other shares of the arm's roll for the two upper-arm twist joints (see src/cc4-deformation.ts).
if (params.get('twist')) model.traverse(object => { if (object.userData?.afterglow_anatomy === 'cc4-dance-v2') object.userData.afterglow_upperarm_twist = params.get('twist')!.split(',').map(Number); });
const rig = captureRig(model);
// Exercise clips close the hands: fingers must bend at their creases (exercise.ts). fingers=0 shows the rig as it is.
if ((params.get('planted') || params.get('prop') || params.get('fingers')) && params.get('fingers') !== '0') { const repaired = repairFingers(model, rig); if (Object.keys(repaired).length) console.log(`[review] fingers ${JSON.stringify(repaired)}`); }

const rest = await (await fetch('/rig.json')).json();
const source: RigRest = new Map(rest.bones.map((bone: any) => {
  const node = new THREE.Bone(); node.name = bone.name;
  return [bone.key, { node, world: new THREE.Quaternion().fromArray(bone.world), parent: new THREE.Quaternion().fromArray(bone.parentWorld), position: new THREE.Vector3().fromArray(bone.position), rotation: new THREE.Quaternion().fromArray(bone.rotation) }];
}));
const clipData = await (await fetch(params.get('clip')!)).json();
const clip = THREE.AnimationClip.parse(clipData);
const mapped = retarget(clip, source, rig);
const director = new Choreographer(performer, rig, [mapped], [{ id: 'review', label: 'Review', family: 'footwork', energy: .8, routine: true, fullBody: true }] as any);
const profile = director.profiles[0], options = { style: 'cinematic', complexity: 0, fluidity: .8, pace: 'auto', jointSync: 0 };
director.plan({ bpm: 120, offset: 0, duration: 600, cues: [], phrases: [{ start: 0, end: 600, kind: 'groove', energy: .6, pace: 1 }] }, options);
director.sequence = [{ index: 0, motion: 0, upper: 0, upperPhase: 0, upperWeight: 0, phase: 0, startBeat: 0, endBeat: 1e6, nativeBeats: profile.beats, upperBeats: profile.beats, rate: 1, groove: 0, hold: 0, facing: 0, role: 'drive', pace: 1, label: 'Review', combo: 'Review', routine: true }];
const raw = params.get('mode') === 'raw';
const pose = { q: new Float32Array(rig.size * 4), p: new Float32Array(rig.size * 3) };


// A white studio: the floor only catches the shadow.
if (params.get('theme') === 'light') {
  scene.background = new THREE.Color(0xf1f2f4); scene.fog = null; grid.visible = false;
  floor.material = new THREE.ShadowMaterial({ opacity: .2 });
  for (const light of scene.children) if (light instanceof THREE.HemisphereLight) { light.color.set(0xffffff); light.groundColor.set(0xd9dde3); light.intensity = 1.15; }
  rim.color.set(0xffffff); rim.intensity = .7; key.intensity = 2.1;
}
if (params.get('pulse') === '0') pulse.visible = false;
const show = (time: number) => {
  profile.sampler.exact(Math.min(time, clip.duration), pose); (director as any).apply(pose);
  performer.position.set(0, profile.ground, 0); performer.rotation.y = 0;
};

// Exercise clips: planted feet with working toes, and equipment held in closed hands (exercise.ts).
const planted = params.get('planted') && clipData.contacts?.length ? plantFeet(performer, rig, show, clipData.contacts, Boolean(clipData.loop)) : null;
const held = holdEquipment(scene, performer, rig, params.get('prop') ?? '');
for (const grip of held?.grips ?? []) console.log(`[review] grip ${JSON.stringify(grip.report)}`);
if (planted) console.log(`[review] feet ${JSON.stringify(planted.stands)}`);
// Exercise clips: empty hands that come to the body (hands on hips) rest on its skin instead of sinking into it.
// contact=0 leaves them as captured; contact=log prints, for every rendered frame, what was done, how deep the drawn
// skin of each hand and forearm still lies under the body's (with contact=0: how deep the captured pose puts them) and
// how far every finger joint is bent toward the palm (a negative angle would be a finger bent backwards).
const resting = raw && !held && (params.get('planted') || params.get('contact')) ? restHands(performer, rig) : null;
const period = Number(params.get('period') ?? (clipData.loop ? clip.duration : 0));
if (held && 'settle' in held && params.get('mode') === 'raw') {
  // Walk the clip once to find how low the bar goes, so its plates rest on the floor there instead of sinking in.
  let lowest = Infinity;
  for (let time = 0; time < (period || clip.duration); time += 1 / 30) { if (planted) planted.apply(time); else show(time); held.update(); lowest = Math.min(lowest, held.lowest()); }
  console.log(`[review] plates ${held.settle(lowest).toFixed(2)} m across (the bar comes down to ${(lowest / 2.5 * 1.75).toFixed(2)} m); hands ${held.width().toFixed(2)} m apart on the bar`);
}

// paint=1: colour the skin by the bone that moves it most (finger and toe segments red, green, blue from the base).
if (params.get('paint')) model.traverse(object => {
  if (!(object instanceof THREE.SkinnedMesh)) return;
  const index = object.geometry.attributes.skinIndex, weights = object.geometry.attributes.skinWeight, count = object.geometry.attributes.position.count, colours = new Float32Array(count * 3);
  const tint = object.skeleton.bones.map(bone => { const name = bone.name.toLowerCase(); return /thumb1/.test(name) ? [1, .2, 1] : /thumb2/.test(name) ? [1, .85, 0] : /thumb3/.test(name) ? [0, .9, .9] : /(index|middle|mid|ring|pinky|big)(toe)?1/.test(name) ? [1, .15, .1] : /(index|middle|mid|ring|pinky)(toe)?2/.test(name) ? [.1, .8, .2] : /(index|middle|ring|pinky)3/.test(name) ? [.1, .35, 1] : /toebase/.test(name) ? [1, .6, 0] : /hand$|foot$/.test(name) ? [.55, .55, .6] : [.85, .85, .85]; });
  for (let v = 0; v < count; v++) { let best = 0; for (let k = 1; k < 4; k++) if (weights.getComponent(v, k) > weights.getComponent(v, best)) best = k; colours.set(tint[index.getComponent(v, best)] ?? [1, 1, 1], v * 3); }
  object.geometry.setAttribute('color', new THREE.BufferAttribute(colours, 3));
  object.material = new THREE.MeshLambertMaterial({ vertexColors: true });
});
// marks=<bone>,<bone>: a dot on each named joint, drawn through the skin.
const marks = (params.get('marks') ?? '').split(',').filter(Boolean).map((key, index) => {
  const dot = new THREE.Mesh(new THREE.SphereGeometry(.006, 12, 8), new THREE.MeshBasicMaterial({ color: [0xff3b30, 0x34c759, 0x0a84ff, 0xffcc00][index % 4], depthTest: false }));
  dot.renderOrder = 10; scene.add(dot); return { dot, node: rig.get(key)?.node };
});
(window as any).info = { beats: profile.beats, duration: clip.duration, cycle: profile.sampler.cycle };
(window as any).renderAt = (time: number) => {
  if (period) time %= period;
  if (params.get('mode') === 'rest') { (director as any).apply((director as any).rest); performer.position.set(0, 0, 0); performer.rotation.y = 0; }
  else if (raw) {
    if (planted) planted.apply(time); else show(time);
    const touch = params.get('contact') === '0' ? null : resting?.update();
    if (resting && (params.get('contact') === 'log' || params.get('measure'))) console.log(`[review] contact ${time.toFixed(3)} ${JSON.stringify({ solved: touch, under_mm: resting.measure(), fingerBends_deg: resting.bends() })}`);
  }
  else director.update(time, { beatPosition: time * 2, motionEnergy: 1, bass: 0, treble: 0 }, options);
  if (params.get('still')) performer.rotation.y = 0;
  held?.update();
  if (marks.length) { performer.updateMatrixWorld(true); for (const mark of marks) if (mark.node) mark.node.getWorldPosition(mark.dot.position); }
  const followed = free && rig.get(params.get('follow') ?? '')?.node;
  if (followed) { performer.updateMatrixWorld(true); const at = followed.getWorldPosition(new THREE.Vector3()).add(free!.target); camera.position.copy(at).add(free!.camera); camera.lookAt(at); }
  const beat = time * 2, since = beat - Math.floor(beat), one = Math.floor(beat) % 8 === 0;
  (pulse.material as THREE.MeshBasicMaterial).opacity = Math.exp(-since * 7) * (one ? 1 : .45);
  (pulse.material as THREE.MeshBasicMaterial).color.set(one ? 0xffd166 : 0x6ea8ff);
  renderer.render(scene, camera);
  return renderer.domElement.toDataURL('image/jpeg', .9);
};
(window as any).skinStats = (key: string) => {
  performer.updateMatrixWorld(true);
  const bone = rig.get(key)!.node, joint = bone.getWorldPosition(new THREE.Vector3()), before = bone.parent!.getWorldPosition(new THREE.Vector3());
  const along = joint.clone().sub(before).normalize(), handUp = new THREE.Vector3(0, 1, 0).applyQuaternion(rig.get(key.replace(/hand.*/, 'hand'))!.node.getWorldQuaternion(new THREE.Quaternion()).multiply(rig.get(key.replace(/hand.*/, 'hand'))!.world.clone().invert()));
  const dorsal = handUp.clone().addScaledVector(along, -handUp.dot(along)).normalize();
  const rows: number[][] = [];
  model.traverse(object => {
    if (!(object instanceof THREE.SkinnedMesh)) return;
    const id = object.skeleton.bones.indexOf(bone as any), index = object.geometry.attributes.skinIndex, weights = object.geometry.attributes.skinWeight;
    if (id < 0) return;
    for (let v = 0; v < object.geometry.attributes.position.count; v++) for (let k = 0; k < 4; k++) if (index.getComponent(v, k) === id && weights.getComponent(v, k) > .8) { const r = object.getVertexPosition(v, new THREE.Vector3()).applyMatrix4(object.matrixWorld).sub(joint); rows.push([r.dot(along) * 744, r.dot(dorsal) * 744]); }
  });
  const stat = (k: number) => { const values = rows.map(r => r[k]).sort((a, b) => a - b); return [values[0], values[Math.floor(values.length / 2)], values.at(-1)!].map(v => Math.round(v)); };
  return { key, vertices: rows.length, aheadOfJoint_mm: stat(0), dorsal_mm: stat(1), segmentBefore_mm: Math.round(joint.distanceTo(before) * 744) };
};
// The skin matrix of every joint of the body (bone.matrixWorld * boneInverse, column-major) in the frame just
// rendered, for replaying the pose on the model outside the renderer (scripts/replay-color-pose.py).
(window as any).poseDump = () => {
  let mesh: THREE.SkinnedMesh | undefined;
  model.traverse(object => { if (object instanceof THREE.SkinnedMesh && object.geometry.getAttribute('_dqs') && !mesh) mesh = object; });
  if (!mesh) return null;
  const skeleton = mesh.skeleton;
  return { joints: Object.fromEntries(skeleton.bones.map((bone, i) => [bone.name, new THREE.Matrix4().multiplyMatrices(bone.matrixWorld, skeleton.boneInverses[i]).elements.slice()])),
    morphs: Object.fromEntries(Object.entries(mesh.morphTargetDictionary ?? {}).map(([name, index]) => [name, mesh!.morphTargetInfluences![index]])), meshWorld: mesh.matrixWorld.elements.slice(), bindMatrix: mesh.bindMatrix.elements.slice() };
};
// Baking an exercise clip for the web page (scripts/mocap/exercise-web.mjs). The page replays poses, it does not
// solve them: every frame of the loop is posed and drawn here exactly as a review frame is (planted feet, grip,
// hands on the body, helper joints, pose correctives), and what the drawn frame used is written down:
//   bone   every joint's place relative to its parent, taken from the matrices the skin was drawn with. CC4's helper
//          joints get their world matrices set as the skeleton uploads them; measured against the parent's drawn
//          matrix, a plain joint hierarchy reproduces all of them, so the page needs no helper solver;
//   morph  the weight of every shape key (pose correctives move, the resting face holds still);
//   prop   where the equipment is, with the equipment itself as three.js JSON;
//   root   where the performer stands; `fit` is how the model file sits inside the performer.
// Joints are named as the model file names them (the loader may rename nodes that share a name with a mesh).
(window as any).bake = (fps: number) => {
  if (!raw) throw new Error('bake is for exercise clips (mode=raw)');
  const seconds = period || clip.duration, frames = Math.max(1, Math.round(seconds * fps));
  const parser = gltf.parser as any, named = (object: THREE.Object3D) => parser.json.nodes[parser.associations.get(object)?.nodes]?.name ?? object.name;
  const bones: THREE.Bone[] = []; model.traverse(object => { if ((object as THREE.Bone).isBone) bones.push(object as THREE.Bone); });
  const shaped: THREE.Mesh[] = []; model.traverse(object => { const mesh = object as THREE.Mesh; if (mesh.isMesh && mesh.morphTargetDictionary && mesh.morphTargetInfluences) shaped.push(mesh); });
  const morphs = [...new Set(shaped.flatMap(mesh => Object.keys(mesh.morphTargetDictionary!)))];
  const stage = new Set<THREE.Object3D>([performer, floor, grid, pulse, ...marks.map(mark => mark.dot)]);
  const props = scene.children.filter(object => !stage.has(object) && !(object as THREE.Light).isLight);
  const local = new THREE.Matrix4(), p = new THREE.Vector3(), q = new THREE.Quaternion(), s = new THREE.Vector3();
  const place = (matrix: THREE.Matrix4, into: number[]) => { matrix.decompose(p, q, s); into.push(p.x, p.y, p.z, q.x, q.y, q.z, q.w, s.x, s.y, s.z); };
  const out = { fps, frames, seconds, bones: bones.map(named), morphs, props: [] as unknown[], fit: [] as number[], bone: [] as number[][], morph: [] as number[][], prop: [] as number[][], root: [] as number[][] };
  for (let frame = 0; frame < frames; frame++) {
    const time = frame / fps;
    if (planted) planted.apply(time); else show(time);
    if (params.get('contact') !== '0') resting?.update();
    held?.update(); renderer.render(scene, camera);
    const row: number[] = []; for (const bone of bones) place(local.copy(bone.parent!.matrixWorld).invert().multiply(bone.matrixWorld), row);
    out.bone.push(row); out.morph.push(morphs.map(name => { const mesh = shaped.find(m => name in m.morphTargetDictionary!)!; return mesh.morphTargetInfluences![mesh.morphTargetDictionary![name]]; }));
    const held_: number[] = []; for (const prop of props) { prop.updateMatrixWorld(true); place(prop.matrixWorld, held_); } out.prop.push(held_);
    const stand: number[] = []; place(performer.matrix, stand); out.root.push(stand);
    if (!frame) { out.props = props.map(prop => prop.toJSON()); model.updateMatrix(); place(model.matrix, out.fit); }
  }
  return out;
};
// window.correctivesOff = true draws the next frames without the pose correctives, to compare (scripts/mocap/compare-correctives.mjs).
model.traverse(object => {
  const mesh = object as THREE.Mesh; if (!mesh.morphTargetDictionary || !mesh.morphTargetInfluences) return;
  const slots = Object.entries(mesh.morphTargetDictionary).filter(([name]) => /^(ArmPose|Bend)/.test(name)).map(([, index]) => index), before = mesh.onBeforeRender;
  if (slots.length) mesh.onBeforeRender = (...args) => { before.apply(mesh, args); if ((window as any).correctivesOff) for (const slot of slots) mesh.morphTargetInfluences![slot] = 0; };
});
// Weights of the pose correctives (shape keys named ArmPose... and Bend...) in the frame just rendered.
(window as any).morphs = () => {
  const out: Record<string, number> = {};
  model.traverse(object => { const mesh = object as THREE.Mesh; if (mesh.morphTargetDictionary && mesh.morphTargetInfluences) for (const [name, index] of Object.entries(mesh.morphTargetDictionary)) if (/^(ArmPose|Bend)/.test(name)) out[name] = Math.round(mesh.morphTargetInfluences[index] * 1000) / 1000; });
  return out;
};
(window as any).probe = (keys: string[]) => {
  performer.updateMatrixWorld(true);
  return Object.fromEntries(keys.map(key => { const node = rig.get(key)?.node; return [key, node ? [...node.getWorldPosition(new THREE.Vector3()).toArray(), ...node.getWorldQuaternion(new THREE.Quaternion()).toArray()].map(value => Math.round(value * 1e5) / 1e5) : null]; }));
};
(window as any).ready = true;
