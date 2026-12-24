import * as THREE from 'three';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';
import { Pipeline, lightOnly } from './pipeline';
import { Scenery, portalAt } from './scenery';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { sampleAt } from './analysis.mjs';
import { captureRig, retarget, type RigRest } from './retarget';
import { setMotionContact } from './shoulder-contact';
import { ModelLibrary, modelLoader, separateMaterials } from './model-library';
import { Moments } from './moment-effects';
import { sampleScenery } from './moments.mjs';
import { characters, defaultCharacter } from './characters';
import { prepareCelMaterial } from './cel-materials';
import { Choreographer } from './choreographer';
import { ensembleCue, coupleCue, coupleDances, settle, finalePair, type CoupleTake } from './ensemble';
import { crew as marshmallowCrew, crewSchedule, crewPose, crewActivity, ensembleCue as crewEnsembleCue } from './marshmallow.mjs';
import { unpack } from './dance-pack.mjs';
import { motionCatalog } from './motions.mjs';
import { keyedMoves, moveCatalog } from './moves.mjs';
import { castable } from './styles.mjs';
import { Spectacle } from './spectacle';
import { retroWorlds, retroClock, barAnchor, finishState } from './retro.mjs';
import { palettes, sampleColors, mixColors, silkEase } from './colors.mjs';

export { palettes };
type Palette = keyof typeof palettes;
type Frame = ReturnType<typeof sampleAt>;
type Actor = { stand: THREE.Group; performer: THREE.Group; model: THREE.Object3D; rig: RigRest; director: Choreographer };
type Backup = Actor & { slot: number; adopted?: any[] };
// A marshmallow-mode dancer: `index` is its place in the crew (marshmallow.mjs); `planned` is the analysis it planned for.
type CrewActor = Actor & { index: number; planned?: any };
// Backup formation: upstage left and right, angled slightly toward the lead.
const backupMarks = [{ x: -1.75, z: -1.05, turn: .2 }, { x: 1.75, z: -1.05, turn: -.2 }];
// The same two-beat step used to stagger the second dancer's effects.
export const staggerBeats = 2;
export const backupEntranceDrop = 3;
/** How far effects reach on the desktop, against the stage. */
const nearReach = .6;
const glow = (color: THREE.ColorRepresentation, opacity = 1) => new THREE.MeshBasicMaterial({ color, transparent: opacity < 1, opacity, blending: THREE.AdditiveBlending, depthWrite: false });
/** A dance take on stage. The choreographer poses the rig; this only names what is loaded. */
type Take = { getClip(): THREE.AnimationClip; time: number };
/** A model with its dances ready, prepared off stage. */
type Fitting = { rig: RigRest; clips: THREE.AnimationClip[]; director: Choreographer; version: number };
type TrailSample = { time: number; point: THREE.Vector3 };
/** A centripetal Catmull-Rom curve through the samples, evenly divided over `out` (x, y, z per vertex). */
function smoothTrail(samples: TrailSample[], out: Float32Array) {
  const last = samples.length - 1, count = out.length / 3;
  for (let j = 0; j < count; j++) {
    const at = j / (count - 1) * last, k = Math.min(last - 1, Math.floor(at)), w = at - k;
    const p1 = samples[k].point, p2 = samples[k + 1].point, p0 = samples[k - 1]?.point, p3 = samples[k + 2]?.point;
    // The curve's ends continue in a straight line.
    const ax = p0 ? p0.x : 2 * p1.x - p2.x, ay = p0 ? p0.y : 2 * p1.y - p2.y, az = p0 ? p0.z : 2 * p1.z - p2.z;
    const bx = p3 ? p3.x : 2 * p2.x - p1.x, by = p3 ? p3.y : 2 * p2.y - p1.y, bz = p3 ? p3.z : 2 * p2.z - p1.z;
    let d1 = Math.sqrt(Math.hypot(p2.x - p1.x, p2.y - p1.y, p2.z - p1.z)); if (d1 < 1e-4) d1 = 1;
    let d0 = Math.sqrt(Math.hypot(p1.x - ax, p1.y - ay, p1.z - az)); if (d0 < 1e-4) d0 = d1;
    let d2 = Math.sqrt(Math.hypot(bx - p2.x, by - p2.y, bz - p2.z)); if (d2 < 1e-4) d2 = d1;
    out[j * 3] = spline(ax, p1.x, p2.x, bx, d0, d1, d2, w); out[j * 3 + 1] = spline(ay, p1.y, p2.y, by, d0, d1, d2, w); out[j * 3 + 2] = spline(az, p1.z, p2.z, bz, d0, d1, d2, w);
  }
}
function spline(x0: number, x1: number, x2: number, x3: number, d0: number, d1: number, d2: number, t: number) {
  const m1 = ((x1 - x0) / d0 - (x2 - x0) / (d0 + d1) + (x2 - x1) / d1) * d1, m2 = ((x2 - x1) / d1 - (x3 - x1) / (d1 + d2) + (x3 - x2) / d2) * d1;
  return x1 + m1 * t + (3 * (x2 - x1) - 2 * m1 - m2) * t * t + (2 * (x1 - x2) + m1 + m2) * t * t * t;
}
/** Unpacked inside the page: a Blob this size would tie up the browser process while the character's textures wait for it. */
const unzipped = (bytes: ArrayBuffer) => new Response(new Response(bytes).body!.pipeThrough(new DecompressionStream('gzip')));
const unzip = (bytes: ArrayBuffer) => unzipped(bytes).json();
// FileLoader works in both Vite and Electron's file:// production build.
const fetchBytes = (url: string) => new THREE.FileLoader().setResponseType('arraybuffer').loadAsync(url) as Promise<ArrayBuffer>;
const readRig = (bones: any[]): RigRest => new Map(bones.map(bone => {
  const node = new THREE.Bone(); node.name = bone.name;
  return [bone.key, { node, world: new THREE.Quaternion().fromArray(bone.world), parent: new THREE.Quaternion().fromArray(bone.parent), position: new THREE.Vector3().fromArray(bone.position), rotation: new THREE.Quaternion().fromArray(bone.rotation) }];
}));
/** A take and the rig it was danced on. `keyed` moves start mid-step, so they are measured from the standing rig; `mirror` dances the take on the other side. */
type DanceSource = { clip: THREE.AnimationClip; rig: RigRest; keyed?: boolean; mirror?: boolean };
/** Every move in the catalog, in its order: the styles keyed in Blender (scripts/dances), then the captured dances. */
async function loadDances(): Promise<DanceSource[]> {
  const [keyed, captured] = await Promise.all([
    fetchBytes('./motions/styles.json.gz').then(unzip),
    fetchBytes('./motions/captured.bin.gz').then(async bytes => unpack(await unzipped(bytes).arrayBuffer())),
  ]);
  if (keyed.moves.length !== keyedMoves.length || captured.dances.some((dance, i) => dance.id !== motionCatalog[i]?.id) || captured.dances.length !== motionCatalog.length) throw new Error('The dances do not match the move catalog.');
  const rig = readRig(keyed.rig), rigs = captured.rigs.map(readRig);
  const clips: THREE.AnimationClip[] = keyed.moves.map((move: any) => { const clip = THREE.AnimationClip.parse(move.clip); clip.userData.floor = move.floor; return clip; });
  return [
    ...moveCatalog.filter(move => move.authored).map((move, index) => ({ clip: clips[move.mirrorOf ?? index], rig, keyed: true, mirror: move.mirrorOf !== undefined })),
    ...captured.dances.map(dance => ({ rig: rigs[dance.rig], clip: new THREE.AnimationClip(dance.name, dance.duration, dance.tracks.map(({ name, times, values }) => new (values.length === times.length * 3 ? THREE.VectorKeyframeTrack : THREE.QuaternionKeyframeTrack)(name, times, values))) })),
  ];
}
const ownDances = `${castable.length} styles`;
const fitDance = ({ clip, rig, keyed, mirror }: DanceSource, target: RigRest) => retarget(clip, rig, target, keyed, mirror);

/** A group move: team dance, workout move, or one half of a two-person capture (marshmallow.mjs). */
export type GroupMove = { id: string; label: string; kind: 'team' | 'workout' | 'pair'; duration: number; clip: THREE.AnimationClip; rig: RigRest; pair?: string; role?: 'a' | 'b'; path?: number[]; fps?: number; turn?: number };
let groupLibrary: Promise<GroupMove[]> | undefined;
/** Loaded once, on first use: it only matters in marshmallow mode. */
export function loadGroupLibrary() {
  groupLibrary ??= (async () => {
    const data = await unzip(await fetchBytes('./motions/group.json.gz'));
    return data.map((entry: any) => ({ ...entry, clip: Object.assign(THREE.AnimationClip.parse(entry.clip), { name: entry.id }), rig: readRig(entry.rig) }));
  })();
  groupLibrary.catch(() => { groupLibrary = undefined; });
  return groupLibrary;
}

export class Stage {
  renderer: THREE.WebGLRenderer;
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(39, 1, .05, 150);
  /** Scenery behind the dancers, and the air in front of them; the dancers are in `scene`. */
  back = new THREE.Scene(); front = new THREE.Scene();
  pipeline: Pipeline;
  scenery: Scenery;
  /** The glow of this frame, and whether there is any. */
  bloom = { strength: .6, enabled: true };
  spectacle: Spectacle;
  /** Effects that belong to one part of the song: stardust, confetti, blackout… */
  moments: Moments;
  overlayMode = false;
  overlayFrame?: { x: number; y: number; width: number; height: number };
  overlayPerformerOnly = false;
  overlaySoftExplosions = false;
  /** Bring the worlds to the desktop too, through a portal behind the dancer. Otherwise nothing stands behind them there. */
  overlayPortal = false;
  overlayHandTrails = true;
  overlayEffectDelayBeats = 0;
  portal = new THREE.Group();
  geometryLayer = new THREE.Group();
  /** The part of the geometry layer that circles in front of the dancer. */
  orbitLayer = new THREE.Group();
  atmosphere = new THREE.Group();
  foreground = new THREE.Group();
  handTrailLayer = new THREE.Group();
  performer = new THREE.Group();
  /** Carries the lead off its mark for a couples dance; identity otherwise. */
  leadStand = new THREE.Group();
  backupLayer = new THREE.Group();
  backups: Backup[] = [];
  backupStatus = { state: 'off' as 'off' | 'loading' | 'ready' | 'error', name: '', drops: 0, entrance: undefined as number | undefined, visible: 0, together: 0, finale: 0, couple: '', partner: -1, couples: 'idle' as 'idle' | 'loading' | 'ready' | 'unavailable' };
  private couple?: ReturnType<typeof coupleCue>;
  private coupleTakes?: { moves: GroupMove[]; choice: string; takes: CoupleTake[] };
  private backupKey = 'off';
  crewLayer = new THREE.Group();
  crewActors: CrewActor[] = [];
  crewStatus = { state: 'off' as 'off' | 'loading' | 'ready' | 'error', count: 0, visible: 0, entrance: undefined as number | undefined, gag: '', label: '' };
  private crewKey = 'off';
  groupMoves: GroupMove[] = [];
  /** Group moves retargeted per dancer, prepared shortly before a gag needs them. */
  private routines = new WeakMap<Choreographer, Map<string, ReturnType<Choreographer['sampler']>>>();
  private crewVersion = 0;
  private crewPlan?: { data: any; cues: number; cast: string; schedule: ReturnType<typeof crewSchedule> };
  private backupVersion = 0;
  private libraryVersion = 0;
  private uploaded = new WeakSet<THREE.Texture>();
  shockwaves: THREE.Mesh[] = [];
  handTrails: { line: THREE.Line; samples: TrailSample[]; spare: TrailSample[] }[] = [];
  private lastTrailTime = -1;
  halo = new THREE.Group();
  head?: THREE.Object3D;
  mixer?: THREE.AnimationMixer;
  actions: Take[] = [];
  rig: RigRest = new Map();
  idleAction?: Take;
  private hair: { node: THREE.Object3D; sector: number; segment: number }[] = [];
  private models = new ModelLibrary();
  private dressed = new WeakSet<THREE.Object3D>();
  private lit = false;
  private fittings = new WeakMap<THREE.Object3D, Fitting>();
  private crewPass = 0;
  feet: THREE.Object3D[] = [];
  footClearance = 0;
  jointBase = new Map<THREE.Object3D, THREE.Quaternion>();
  danceState: Choreographer['state'] = { flavor: '', pace: .5, move: 'Sway', accent: 0, combo: 'Breathe & flow', role: 'calm', next: '', tension: 0, release: 0, build: 0, gap: 0, vocal: 0, blended: false, progress: 0 };
  director?: Choreographer;
  private analysis: any;
  private customLibrary = false;
  private nativeCharacterMotion = false;
  model?: THREE.Object3D;
  characterId = defaultCharacter.id;
  motionSource = ownDances;
  private selectionVersion = 0;
  private danceSources: DanceSource[] = [];
  ready: Promise<void>;
  modelError = '';
  rendererName = '';
  drawCalls = 0;
  fps = 0;
  private frames = 0;
  private lastFps = performance.now();
  private impactCache: { cues?: any[]; count: number; list: any[] } = { count: 0, list: [] };
  private amounts = sampleScenery([], 0);
  private box = { x: 0, y: 0, width: 0, height: 0 };
  private look = new THREE.Matrix4();
  private source = new THREE.Vector2(.5, .5);
  private recording = false;
  private ember = new THREE.Color(1, .42, .12);
  private colorA = new THREE.Color(palettes.ultraviolet[0]);
  private colorB = new THREE.Color(palettes.ultraviolet[1]);
  private colorC = new THREE.Color(palettes.ultraviolet[2]);
  private paletteBases = palettes.ultraviolet.map(color => new THREE.Color(color).toArray());
  private colorTransition?: { from: number[][]; start: number };
  private key: THREE.DirectionalLight;
  private fill: THREE.DirectionalLight;
  private ambient: THREE.HemisphereLight;
  private rim: THREE.PointLight;
  private modelLift = { value: 0 };
  private litMaterials = new WeakSet<THREE.Material>();
  private resizeObserver: ResizeObserver;
  private renderSize = '';
  private viewportHeight = 700;
  private frameHeight = -1;
  private hitPoint = new THREE.Vector3();
  private hitParent = new THREE.Vector3();
  settings = { modelLighting: 1, intensity: .75, bloom: .65, effects: .85, environment: 'auto', finish: 'auto', finishStrength: 1, finishScan: true, finishFringe: true, finishTrack: true, finishGrain: true, retroTempo: 'beat', retroPulse: 1, colorMode: 'phrase', colorPace: .75, camera: 'director', quality: 'auto', palette: 'ultraviolet' as Palette, lookahead: 8, motion: 1, jointSync: .7, dancePace: 'auto', fluidity: .85, complexity: .8, danceStyle: 'cinematic', danceSeed: 0, frameRate: '60', moments: {} as Record<string, boolean>, backupDancers: 'off', backupStagger: true, backupCouples: 'auto', marshmallowMode: false, layers: { dancer: true, portal: true, geometry: true, atmosphere: true, foreground: true } };

  constructor(private host: HTMLElement, initialCharacter = defaultCharacter.id) {
    this.renderer = new THREE.WebGLRenderer({ antialias: false, depth: false, stencil: false, alpha: true, premultipliedAlpha: true, powerPreference: 'high-performance', preserveDrawingBuffer: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.75));
    this.renderer.setClearColor(0x05060e);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.info.autoReset = false;
    host.prepend(this.renderer.domElement);
    this.renderer.domElement.setAttribute('aria-label', 'Real-time 3D performance');
    const gl = this.renderer.getContext(), ext = gl.getExtension('WEBGL_debug_renderer_info');
    this.rendererName = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    this.back.add(this.atmosphere, this.portal, this.geometryLayer); this.front.add(this.orbitLayer, this.foreground);
    this.scene.add(this.handTrailLayer, this.leadStand, this.backupLayer, this.crewLayer);
    for (const scene of [this.back, this.front, this.scene]) scene.matrixWorldAutoUpdate = false;
    this.leadStand.add(this.performer);
    this.key = new THREE.DirectionalLight(0xfff3f9, 1.8); this.key.position.set(2, 5, 4); this.scene.add(this.key);
    this.key.target.position.set(0, 1.3, 0); this.scene.add(this.key.target);
    this.key.castShadow = true; this.key.shadow.camera.left = -2.5; this.key.shadow.camera.right = 2.5;
    this.key.shadow.camera.top = 2.5; this.key.shadow.camera.bottom = -2.5; this.key.shadow.camera.near = .1; this.key.shadow.camera.far = 14;
    this.key.shadow.bias = -.0001; this.key.shadow.normalBias = .012;
    this.fill = new THREE.DirectionalLight(0xe4ecff, .65); this.fill.position.set(-3, 2, 2); this.scene.add(this.fill);
    this.rim = new THREE.PointLight(0xd36bff, 14, 12); this.rim.position.set(0, 2, -1.2); this.scene.add(this.rim);
    this.ambient = new THREE.HemisphereLight(0xffffff, 0x393532, .35); this.scene.add(this.ambient);
    const room = new RoomEnvironment(), pmrem = new THREE.PMREMGenerator(this.renderer);
    const environment = pmrem.fromScene(room, .04); room.dispose(); pmrem.dispose();
    this.scene.environment = environment.texture; this.scene.environmentIntensity = .45;

    this.pipeline = new Pipeline(this.renderer);
    this.scenery = new Scenery(this.renderer, this.pipeline, [this.colorA, this.colorB, this.colorC]);
    this.scenery.attach({ portal: this.portal, geometry: this.geometryLayer, atmosphere: this.atmosphere, orbit: this.orbitLayer, foreground: this.foreground });
    for (let i = 0; i < 6; i++) {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(1, .015, 6, 180), glow(this.colorC, 0));
      ring.position.set(0, 1.4, -.7 - i * .4); this.foreground.add(ring); this.shockwaves.push(ring);
    }
    for (let i = 0; i < 2; i++) {
      const geometry = new THREE.BufferGeometry(); geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(48 * 3), 3));
      const line = new THREE.Line(geometry, new THREE.LineBasicMaterial({ color: i ? this.colorB : this.colorC, transparent: true, opacity: .5, blending: THREE.AdditiveBlending, depthWrite: false }));
      line.frustumCulled = false; this.handTrailLayer.add(line); this.handTrails.push({ line, samples: [], spare: [] });
    }
    for (let i = 0; i < 2; i++) {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(.24 + i * .055, .006, 6, 72), glow(i ? this.colorA : this.colorC));
      ring.rotation.x = Math.PI / 2 - .28; this.halo.add(ring);
    }
    this.scene.add(this.halo);
    this.spectacle = new Spectacle(this.geometryLayer, this.foreground, [this.colorA, this.colorB, this.colorC]);
    this.moments = new Moments([this.colorA, this.colorB, this.colorC]); this.front.add(this.moments.group); lightOnly(this.back); lightOnly(this.front);
    this.resizeObserver = new ResizeObserver(() => this.resize()); this.resizeObserver.observe(host); this.resize();
    this.characterId = characters.some(c => c.id === initialCharacter) ? initialCharacter : defaultCharacter.id;
    this.ready = this.loadDefault();
  }

  private async loadDefault() {
    const character = characters.find(c => c.id === this.characterId)!;
    // The empty stage lights up as soon as its own shaders are ready; drawing sooner would freeze the window until they were.
    const first = Number(this.settings.environment); const prepare = (object: THREE.Object3D) => this.compile(object, this.back);
    void Promise.all([this.compile(this.scene), this.compile(this.back, this.back), this.compile(this.front, this.front), this.scenery.prepare(Number.isInteger(first) && first >= 0 && first < 10 ? first : 0, prepare)]).catch(() => {}).then(() => { this.lit = true; return this.ready; }).then(() => this.scenery.prepareRest(prepare, () => this.breathe())).catch(() => {});
    try {
      const [gltf, library] = await Promise.all([
        this.models.take(`./models/${character.file ?? `${character.id}.glb`}`),
        loadDances(),
      ]);
      this.danceSources = library;
      this.fit(gltf.scene); await this.compile(gltf.scene); await this.upload(gltf.scene);
      this.applyCharacter(gltf.scene, gltf.animations, true);
    }
    catch (error) { this.modelError = 'Character could not load. Import a rigged GLB to continue.'; throw error; }
  }

  async loadCharacter(id: string) {
    const character = characters.find(c => c.id === id);
    if (!character) throw new Error('Unknown character.');
    const version = ++this.selectionVersion;
    await this.ready;
    const gltf = await this.models.take(`./models/${character.file ?? `${id}.glb`}`);
    try {
      // The performer keeps dancing while the next one gets ready in the wings.
      if (version === this.selectionVersion) await this.warm(gltf.scene, this.fit(gltf.scene).director);
      if (version !== this.selectionVersion) { this.models.release(gltf.scene); return false; }
      this.applyCharacter(gltf.scene, gltf.animations, true); this.characterId = id; return true;
    }
    catch (error) { this.models.release(gltf.scene); throw error; }
  }

  private applyCharacter(model: THREE.Object3D, clips: THREE.AnimationClip[], requireShared = false) {
    // Validate and retarget BEFORE releasing the currently visible performer.
    let mapped = this.fitting(model)?.clips ?? [];
    if (!mapped.length) {
      let skinned = 0;
      model.traverse(o => { if (o instanceof THREE.SkinnedMesh) skinned++; if (/weapons/i.test(o.name)) o.visible = false; });
      const target = captureRig(model);
      if (!skinned || target.size < 3) throw new Error('This is a static mesh. It needs a weighted skeleton before it can dance.');
      try { mapped = this.danceSources.map(source => fitDance(source, target)); }
      catch (error) { if (requireShared) throw error; }
    }
    const originals = clips.filter(c => c.duration > 0 && !/t.?pose/i.test(c.name));
    if (!mapped.length && !originals.length) throw new Error('The rig does not match the dance library and has no embedded animation.');
    this.nativeCharacterMotion = !mapped.length;
    this.setModel(model, mapped.length ? mapped : originals);
    this.motionSource = mapped.length ? this.customLibrary ? 'Imported mocap' : ownDances : 'Original animation';
    if (mapped.length && originals.length) {
      const idle = (originals.find(c => /idle|breath/i.test(c.name)) ?? originals[0]).clone(); idle.name = 'Rest motion';
      this.idleAction = { getClip: () => idle, time: 0 };
      this.director?.setIdle(idle);
    }
  }

  private setModel(model: THREE.Object3D, clips: THREE.AnimationClip[], stylize = false) {
    const dance = clips.find(c => !/pose|idle/i.test(c.name)) || clips[0];
    if (!dance) throw new Error('This model has no animation. Use a rigged GLB/FBX containing a dance clip.');
    if (this.model) { this.performer.remove(this.model); this.models.release(this.model); }
    this.model = model; this.head = undefined; this.idleAction = undefined; this.feet = []; this.jointBase.clear(); this.performer.position.y = 0; this.performer.rotation.set(0, 0, 0); model.updateMatrixWorld(true);
    this.handTrails.forEach(trail => { trail.samples.length = 0; }); this.lastTrailTime = -1;
    this.dress(model, stylize);
    model.traverse(object => { if (/head$/i.test(object.name)) this.head = object; });
    this.performer.add(model); this.performer.updateMatrixWorld(true); this.mixer = new THREE.AnimationMixer(model);
    this.rig = this.fitting(model)?.rig ?? captureRig(model);
    this.hair = [...this.rig.values()].flatMap(({ node }) => { const name = /^Hair_(\d+)_(\d)$/.exec(node.name); return name ? [{ node, sector: Number(name[1]), segment: Number(name[2]) }] : []; });
    this.feet = ['leftfoot', 'rightfoot', 'lefttoebase', 'righttoebase'].flatMap(key => this.rig.has(key) ? [this.rig.get(key)!.node] : []);
    this.footClearance = this.feet.length ? Math.min(...this.feet.map(foot => foot.getWorldPosition(new THREE.Vector3()).y)) : 0;
    this.installClips(clips); this.modelError = '';
  }

  /** Normalize height and grounding, then prepare materials for this renderer. */
  private dress(model: THREE.Object3D, stylize = false) {
    if (this.dressed.has(model)) return;
    this.dressed.add(model);
    const wardrobe = this.models.wardrobe(model);
    if (!wardrobe.fit) {
      // A skinned body is measured through its bones, so their places must be known first.
      model.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(model), size = box.getSize(new THREE.Vector3()), center = box.getCenter(new THREE.Vector3()), scale = 2.5 / Math.max(size.y, .001);
      wardrobe.fit = { scale, position: new THREE.Vector3(-center.x * scale, -box.min.y * scale, -center.z * scale) };
    }
    model.scale.multiplyScalar(wardrobe.fit.scale); model.position.copy(wardrobe.fit.position);
    model.traverse(object => {
      if (object instanceof THREE.Mesh) {
        object.frustumCulled = false;
        object.castShadow = true; object.receiveShadow = true;
        const materials = Array.isArray(object.material) ? object.material : [object.material];
        for (const material of materials) if (material instanceof THREE.MeshStandardMaterial) {
          if (material.userData.afterglow_surface === 'eye-shell') { object.castShadow = false; object.receiveShadow = false; }
          if (material.userData.afterglow_surface === 'hair') object.receiveShadow = false;
          // Dancers who share a character share its materials, already prepared.
          if (this.litMaterials.has(material)) continue;
          this.litMaterials.add(material);
          if (!material.userData.afterglow_pbr) { material.roughness = .52; material.metalness = .15; }
          material.envMapIntensity = .8;
          if (Array.isArray(material.userData.afterglow_tint)) material.color.fromArray(material.userData.afterglow_tint);
          // A transparent cornea/tear layer must not write an opaque depth
          // silhouette or cast a solid shadow over the iris underneath it.
          if (material.userData.afterglow_surface === 'eye-shell') {
            material.depthWrite = false; material.side = THREE.FrontSide;
            material.envMapIntensity = .35;
          }
          // Filter texture detail at grazing angles, including the tiny hands,
          // hair cards and fabric seen in a desktop overlay.
          for (const value of Object.values(material)) if (value instanceof THREE.Texture) {
            value.anisotropy = this.renderer.capabilities.getMaxAnisotropy(); value.needsUpdate = true;
          }
          // Alpha-to-coverage squares alpha when the transparent multisample
          // target resolves. Supersampling filters cutout edges without that loss.
          if (material.alphaTest > 0) material.alphaToCoverage = false;
          if (material.userData.afterglow_surface === 'hair') material.envMapIntensity = .45;
          if (stylize) {
            material.onBeforeCompile = shader => {
              shader.fragmentShader = shader.fragmentShader.replace('#include <map_fragment>', `#include <map_fragment>
                float neonMask=step(diffuseColor.r*1.6,diffuseColor.b)*step(.13,diffuseColor.b);
                float suitMask=step(diffuseColor.b*1.9,diffuseColor.g)*step(.19,diffuseColor.g)*step(diffuseColor.r*.5,diffuseColor.g);
                diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.075,.026,.13)*(.4+diffuseColor.r),suitMask);`);
              shader.fragmentShader = shader.fragmentShader.replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\ntotalEmissiveRadiance += vec3(.13,.8,1.2)*neonMask*.7;');
            };
          }
          const prepare = material.onBeforeCompile.bind(material), key = material.customProgramCacheKey();
          material.onBeforeCompile = (shader, renderer) => {
            prepare(shader, renderer);
            shader.uniforms.afterglowModelLift = this.modelLift;
            shader.fragmentShader = 'uniform float afterglowModelLift;\n' + shader.fragmentShader;
            // Neutral, soft frontal fill in view space, restricted to model
            // materials. Scene exposure and environment geometry stay intact.
            shader.fragmentShader = shader.fragmentShader.replace('#include <lights_fragment_end>', `#include <lights_fragment_end>
              reflectedLight.indirectDiffuse += material.diffuseColor * afterglowModelLift *
                (0.2 + 0.45 * max(0.0, dot(normal, normalize(vec3(0.2, 0.5, 1.0)))));`);
          };
          material.customProgramCacheKey = () => `${key}/afterglow-model-lighting-v1`;
          material.needsUpdate = true;
          prepareCelMaterial(material, this.modelLift);
        }
      }
    });
  }

  /** Keep vertical footwork but remove horizontal root travel. Retargeted takes arrive that way; a model's own clips do not. */
  private anchorRoot(source: THREE.AnimationClip, model?: THREE.Object3D) {
    const clip = source.clone();
    for (const track of clip.tracks) if (/hips.*position/i.test(track.name)) {
      const bone = model?.getObjectByName(track.name.slice(0, track.name.lastIndexOf('.')));
      const parentRotation = bone?.parent?.getWorldQuaternion(new THREE.Quaternion()) ?? new THREE.Quaternion();
      const up = new THREE.Vector3(0, 1, 0).applyQuaternion(parentRotation.invert());
      const origin = new THREE.Vector3().fromArray(track.values);
      for (let i = 0; i < track.values.length; i += 3) {
        const value = new THREE.Vector3().fromArray(track.values, i);
        const height = value.sub(origin).dot(up); value.copy(origin).addScaledVector(up, height); value.toArray(track.values, i);
      }
    }
    return clip;
  }

  private installClips(clips: THREE.AnimationClip[]) {
    if (!this.mixer) return;
    this.actions = [];
    for (const bone of this.rig.values()) { bone.node.quaternion.copy(bone.rotation); bone.node.position.copy(bone.position); }
    this.performer.position.set(0, 0, 0); this.performer.rotation.set(0, 0, 0); this.performer.updateMatrixWorld(true);
    for (const source of clips) {
      const clip = this.nativeCharacterMotion ? this.anchorRoot(source, this.model) : source;
      const totalFrames = Math.floor(clip.duration * 30), pieces = clips.length === 1 && clip.duration > 8 ? 4 : 1;
      for (let i = 0; i < pieces; i++) {
        const part = pieces > 1 ? THREE.AnimationUtils.subclip(clip, `Phrase ${i + 1}`, Math.floor(i * totalFrames / pieces), Math.floor((i + 1) * totalFrames / pieces), 30) : clip;
        if (part.duration <= 0) continue;
        this.actions.push({ getClip: () => part, time: 0 });
      }
    }
    const installed = this.actions.map(a => a.getClip());
    const ready = this.model && this.fitting(this.model);
    if (ready && ready.clips.length === installed.length && ready.clips.every((clip, i) => clip === installed[i])) { this.director = ready.director; this.director.stepIn(this.performer); }
    else this.director = new Choreographer(this.performer, this.rig, installed, this.customLibrary || this.nativeCharacterMotion ? [] : moveCatalog);
    if (this.idleAction) this.director.setIdle(this.idleAction.getClip());
    this.planChoreography(this.analysis);
  }

  private directorOptions() { return { style: this.settings.danceStyle, complexity: this.settings.complexity, fluidity: this.settings.fluidity, pace: this.settings.dancePace, jointSync: this.settings.jointSync, seed: this.settings.danceSeed }; }
  planChoreography(data?: any) {
    const track = data !== this.analysis;
    this.analysis = data; this.impactCache.cues = undefined; this.spectacle.setAnalysis(data);
    const sequence = this.director?.plan(data, this.directorOptions()) ?? [];
    for (const backup of this.backups) backup.adopted = undefined;
    // A new track: plan the crew now, with the lead. A dance setting changed: each
    // marshmallow re-plans lazily, so dragging a slider stays responsive.
    if (track) void this.planCrewDances(); else for (const actor of this.crewActors) actor.planned = undefined;
    return sequence;
  }

  /** Delay, in beats, between the lead and a backup's performance and entrance. */
  backupDelay(slot: number) { return this.settings.backupStagger ? staggerBeats * (slot + 1) : 0; }

  // Backups load as soon as they are chosen, never at the drop itself. The key
  // follows the lead when "same as lead" is selected, in either window.
  private syncBackups() {
    const choice = this.settings.backupDancers;
    const id = choice === 'lead' ? (characters.some(c => c.id === this.characterId) ? this.characterId : defaultCharacter.id) : choice;
    const key = choice === 'off' || !this.danceSources.length || !characters.some(c => c.id === id) ? 'off' : `${id}/${this.libraryVersion}`;
    if (key === this.backupKey) return;
    this.backupKey = key;
    void this.loadBackups(key === 'off' ? undefined : id);
  }

  private async loadBackups(id?: string) {
    const version = ++this.backupVersion;
    for (const backup of this.backups) { this.backupLayer.remove(backup.stand); this.models.release(backup.model); }
    this.backups = [];
    const character = characters.find(c => c.id === id);
    if (!character) { this.backupStatus.state = 'off'; this.backupStatus.name = ''; return; }
    this.backupStatus.state = 'loading'; this.backupStatus.name = character.name;
    const loaded: THREE.Object3D[] = [];
    try {
      const url = `./models/${character.file ?? `${character.id}.glb`}`;
      for (const _ of backupMarks) {
        loaded.push((await this.models.take(url)).scene);
        if (version !== this.backupVersion) throw new Error('superseded');
      }
      const built = loaded.map((model, slot) => this.buildBackup(model, slot));
      await Promise.all(built.map(backup => this.warm(backup.model, backup.director)));
      if (version !== this.backupVersion) { built.forEach(backup => this.backupLayer.remove(backup.stand)); throw new Error('superseded'); }
      this.backups = built; this.backupStatus.state = 'ready';
    } catch (error) {
      loaded.forEach(model => this.models.release(model));
      if (version === this.backupVersion) { this.backupStatus.state = 'error'; console.error(error); }
    }
  }

  private buildBackup(model: THREE.Object3D, slot: number): Backup {
    return { slot, ...this.buildActor(model, this.backupLayer) };
  }

  private buildActor(model: THREE.Object3D, layer: THREE.Group): Actor {
    // Built at the origin, the same way as the lead; the formation offset is applied afterwards.
    const stand = new THREE.Group(), performer = new THREE.Group();
    stand.add(performer); stand.visible = false;
    const { rig, director } = this.fit(model, performer);
    director.publishes = false;
    layer.add(stand);
    return { stand, performer, model, rig, director };
  }

  private fitting(model: THREE.Object3D) { const ready = this.fittings.get(model); return ready?.version === this.libraryVersion ? ready : undefined; }

  /** Size a model, prepare its materials and retarget the library to it, away from the stage. */
  private fit(model: THREE.Object3D, performer: THREE.Object3D = new THREE.Group()): Fitting {
    let skinned = 0;
    model.traverse(o => { if (o instanceof THREE.SkinnedMesh) skinned++; if (/weapons/i.test(o.name)) o.visible = false; });
    this.dress(model); performer.add(model); performer.updateMatrixWorld(true);
    const rig = captureRig(model), wardrobe = this.models.wardrobe(model);
    if (!skinned || rig.size < 3) throw new Error('This character needs a weighted skeleton before it can dance.');
    // Dancers in the same character have the same bones, so one set of retargeted takes serves them all.
    if (!wardrobe.clips || wardrobe.version !== this.libraryVersion) { wardrobe.clips = this.danceSources.map(source => fitDance(source, rig)); wardrobe.measures = new Map(); wardrobe.version = this.libraryVersion; }
    else setMotionContact(rig.get('spine2')?.node, true);
    const director = new Choreographer(performer, rig, wardrobe.clips, this.customLibrary ? [] : moveCatalog, wardrobe.measures);
    const ready = { rig, clips: wardrobe.clips, director, version: this.libraryVersion };
    this.fittings.set(model, ready);
    return ready;
  }

  /** Let the frame on screen finish before doing more. Hidden windows get no animation frames, so a timer backs it up. */
  private breathe() { return new Promise<void>(resolve => { const timer = setTimeout(resolve, 50); requestAnimationFrame(() => { clearTimeout(timer); resolve(); }); }); }

  /** Compile shaders on the driver's own threads. Programs depend on where they draw, so aim at the targets they will draw to. */
  private compile(object: THREE.Object3D, scene = this.scene) {
    const target = this.renderer.getRenderTarget();
    this.renderer.setRenderTarget(this.pipeline.hero);
    try { return this.renderer.compileAsync(object, this.camera, scene); } finally { this.renderer.setRenderTarget(target); }
  }

  /** Everything a dancer's first frame would otherwise wait for, spread over the frames before it. */
  private async warm(model: THREE.Object3D, director: Choreographer) {
    const breathe = () => this.breathe(), compiled = this.compile(model);
    await director.warm(breathe); await compiled; await this.upload(model);
  }

  /** Send a model's textures to the graphics card one per frame. */
  private async upload(model: THREE.Object3D) {
    const textures = new Set<THREE.Texture>();
    model.traverse(o => { if (o instanceof THREE.Mesh) for (const material of Array.isArray(o.material) ? o.material : [o.material]) for (const value of Object.values(material)) if (value instanceof THREE.Texture) textures.add(value); });
    for (const texture of textures) if (!this.uploaded.has(texture)) { this.uploaded.add(texture); this.renderer.initTexture(texture); await this.breathe(); }
  }

  // Marshmallow mode: the crew loads when switched on (never at the drop) and
  // skips whichever marshmallow is already the lead.
  private syncCrew() {
    const ids = this.settings.marshmallowMode && this.danceSources.length ? marshmallowCrew.map(m => m.id).filter(id => id !== this.characterId && characters.some(c => c.id === id)) : [];
    const key = ids.length ? `${ids.join()}/${this.libraryVersion}` : 'off';
    if (key === this.crewKey) return;
    this.crewKey = key;
    void this.loadCrew(ids);
  }

  private async loadCrew(ids: string[]) {
    const version = ++this.crewVersion;
    for (const actor of this.crewActors) { this.crewLayer.remove(actor.stand); this.models.release(actor.model); }
    this.crewActors = []; this.crewStatus.count = 0;
    if (!ids.length) { this.crewStatus.state = 'off'; return; }
    this.crewStatus.state = 'loading';
    const loaded: THREE.Object3D[] = [];
    try {
      const [moves] = await Promise.all([loadGroupLibrary(), ...ids.map(async (id, i) => { loaded[i] = (await this.models.take(`./models/${characters.find(c => c.id === id)!.file ?? `${id}.glb`}`)).scene; })]);
      this.groupMoves = moves;
      if (version !== this.crewVersion) throw new Error('superseded');
      const actors: CrewActor[] = ids.map((id, i) => ({ index: marshmallowCrew.findIndex(m => m.id === id), ...this.buildActor(loaded[i], this.crewLayer) }));
      // Ready the crew now, a little between frames, not on the frame they first burst on stage.
      const compiled = actors.map(actor => this.compile(actor.model));
      for (const actor of actors) await this.warm(actor.model, actor.director);
      await Promise.all(compiled); await this.planCrewDances(actors);
      if (version !== this.crewVersion) { actors.forEach(actor => this.crewLayer.remove(actor.stand)); throw new Error('superseded'); }
      this.crewActors = actors;
      this.crewStatus.state = 'ready'; this.crewStatus.count = ids.length;
    } catch (error) {
      loaded.forEach(model => model && this.models.release(model));
      if (version === this.crewVersion) { this.crewStatus.state = 'error'; console.error(error); }
    }
  }

  /** Cue a group move on one dancer; no cue (or weight 0) hands it back to its own dance. */
  private cue(director: Choreographer, rig: RigRest, cue?: { id: string; time: number; loop: boolean; weight: number }) {
    const move = cue && cue.weight > 0 ? this.groupMoves.find(m => m.id === cue.id) : undefined;
    if (!cue || !move) { director.routine = undefined; return; }
    let cache = this.routines.get(director);
    if (!cache) this.routines.set(director, cache = new Map());
    let sampler = cache.get(move.id);
    if (!sampler) cache.set(move.id, sampler = director.sampler(retarget(move.clip, move.rig, rig, true)));
    director.routine = { sampler, time: cue.time, loop: cue.loop, weight: cue.weight };
  }

  /**
   * Plan every marshmallow's whole-song dance up front, alongside the lead's, when a track
   * or the crew loads, one dancer a frame. Planning on the frame one bursts on stage would stall that frame.
   */
  private async planCrewDances(actors = this.crewActors) {
    const pass = ++this.crewPass;
    for (const actor of actors) actor.planned = undefined;
    for (const actor of actors) {
      const data = this.analysis;
      if (!data || pass !== this.crewPass) return;
      if (actor.planned !== data) { actor.director.plan(data, { ...this.directorOptions(), style: marshmallowCrew[actor.index].style }); actor.planned = data; }
      await this.breathe();
    }
  }

  /** The crew's schedule for the current analysis and loaded cast (cached), or undefined. */
  private planCrew() {
    const data = this.analysis;
    if (!data || !this.crewActors.length) return undefined;
    const available = this.crewActors.map(actor => actor.index), cast = available.join();
    if (!this.crewPlan || this.crewPlan.data !== data || this.crewPlan.cues !== data.cues?.length || this.crewPlan.cast !== cast) this.crewPlan = { data, cues: data.cues?.length, cast, schedule: crewSchedule(data, available, this.groupMoves) };
    return this.crewPlan.schedule;
  }

  /** Team routines and group workouts pull the lead and any backups into the crew's routine. */
  private cueEnsemble(time: number) {
    const schedule = this.settings.marshmallowMode ? this.planCrew() : undefined, cue = schedule ? crewEnsembleCue(time, schedule) : undefined;
    const couple = this.couple = this.planCouple(time, schedule);
    const partnered = (id: string) => couple && { id, time: couple.time, loop: false, weight: couple.weight };
    if (this.director && this.model) this.cue(this.director, this.rig, couple ? partnered(couple.lead.id) : cue);
    for (const backup of this.backups) this.cue(backup.director, backup.rig, couple?.slot === backup.slot ? partnered(couple.partner.id) : cue);
  }

  /** The partner dances on offer for the couples-dance setting, from the group-move library. */
  private couplesOnOffer() {
    const choice = this.settings.backupCouples, moves = this.groupMoves;
    if (this.coupleTakes?.moves !== moves || this.coupleTakes.choice !== choice) {
      const takes = coupleDances.filter(d => choice === 'auto' || choice === d.id).flatMap(d => {
        const a = moves.find(m => m.pair === d.id && m.role === 'a'), b = moves.find(m => m.pair === d.id && m.role === 'b');
        return a?.path && b?.path ? [{ pair: d.id, label: a.label, duration: Math.min(a.duration, b.duration), fps: a.fps ?? 30, turn: a.turn ?? 0, a: { path: a.path }, b: { path: b.path } }] : [];
      });
      this.coupleTakes = { moves, choice, takes };
    }
    return this.coupleTakes.takes;
  }

  /**
   * Between the backups' group phrases, the lead and one backup dance a two-person
   * capture together. Needs both backups on stage and the group-move library, which
   * loads on demand; a crew team routine or workout takes precedence.
   */
  private planCouple(time: number, schedule?: ReturnType<typeof crewSchedule>) {
    const data = this.analysis;
    if (!data || this.settings.backupCouples === 'off' || this.backupStatus.state !== 'ready' || this.backups.length < backupMarks.length) return undefined;
    if (!this.groupMoves.length) {
      if (this.backupStatus.couples === 'idle') {
        this.backupStatus.couples = 'loading';
        loadGroupLibrary().then(moves => { if (!this.groupMoves.length) this.groupMoves = moves; this.backupStatus.couples = 'ready'; }, () => { this.backupStatus.couples = 'unavailable'; });
      }
      return undefined;
    }
    this.backupStatus.couples = 'ready';
    const drop = this.impacts()[backupEntranceDrop - 1];
    if (!drop) return undefined;
    const blocked = schedule && ((start: number, end: number) => schedule.windows.some(w => (w.kind === 'team' || w.kind === 'workout') && w.start - 4 * schedule.period < end && w.end + 4 * schedule.period > start));
    return coupleCue(time, data.live ? time + 3600 : data.duration, drop.time, 60 / data.bpm, this.couplesOnOffer(), backupMarks, blocked || undefined);
  }

  private updateCrew(time: number, frame?: Frame) {
    this.syncCrew();
    const data = this.analysis;
    this.crewLayer.visible = this.settings.layers.dancer;
    this.crewStatus.visible = 0; this.crewStatus.gag = ''; this.crewStatus.label = '';
    if (!data || !this.crewActors.length) { for (const actor of this.crewActors) actor.stand.visible = false; this.crewStatus.entrance = undefined; return; }
    const schedule = this.planCrew()!;
    // The lead and any backups on stage are obstacles: marshmallows step around them and square up for dance-offs.
    const floor = (object: THREE.Object3D, r: number, backup = false) => { const at = object.getWorldPosition(new THREE.Vector3()); return { x: at.x, z: at.z, r, backup }; };
    const obstacles = [floor(this.performer, .6), ...this.backups.filter(b => b.stand.visible).map(b => floor(b.performer, .55, true))];
    const poses = crewPose(time, schedule, frame, obstacles);
    const activity = crewActivity(time, schedule);
    let replans = 1;
    this.crewStatus.entrance = Number.isFinite(schedule.entrance) ? schedule.entrance : undefined; this.crewStatus.gag = activity?.kind ?? ''; this.crewStatus.label = activity?.label ?? '';
    for (const actor of this.crewActors) {
      const member = marshmallowCrew[actor.index], pose = poses[actor.index], stand = actor.stand;
      stand.visible = pose.visible;
      if (!pose.visible) continue;
      // Each marshmallow keeps its own style and a few beats of lag, so the crew never moves as clones.
      const options = { ...this.directorOptions(), style: member.style };
      // A changed setting or a live replan reaches one dancer a frame; the others keep to the plan they have.
      if (actor.planned !== data && (actor.director.data !== data || replans-- > 0)) { actor.director.plan(data, options); actor.planned = data; }
      const local = Math.max(0, time - member.lag * schedule.period);
      stand.position.set(0, 0, 0); stand.rotation.set(0, 0, 0); stand.scale.setScalar(1); stand.updateMatrixWorld(true);
      this.cue(actor.director, actor.rig, pose.routine);
      actor.director.update(local, sampleAt(data, local, this.settings.lookahead), options);
      // Stage placement: shrink to crew size, squash, and rotate about the pose's pivot height.
      const size = pose.height / 2.5, pivot = new THREE.Vector3(0, pose.pivot, 0);
      stand.scale.set(size * pose.sx, size * pose.sy, size * pose.sz);
      stand.rotation.set(pose.pitch, pose.yaw, pose.roll, 'YXZ');
      stand.position.set(pose.x, pose.y, pose.z).add(pivot).sub(pivot.clone().applyEuler(stand.rotation));
      stand.updateMatrixWorld(true);
      this.crewStatus.visible++;
    }
  }

  /** The track's drops. Live input replaces its cue list as it hears more. */
  private impacts() {
    const cues = this.analysis?.cues, cache = this.impactCache;
    if (cache.cues !== cues || cache.count !== (cues?.length ?? 0)) { cache.cues = cues; cache.count = cues?.length ?? 0; cache.list = cues?.filter((cue: any) => cue.type === 'impact') ?? []; }
    return cache.list;
  }

  private updateBackups(time: number) {
    this.syncBackups();
    const data = this.analysis, lead = this.director;
    const impacts = this.impacts();
    const drop = impacts[backupEntranceDrop - 1];
    this.backupStatus.drops = impacts.length; this.backupStatus.entrance = drop?.time; this.backupStatus.visible = 0;
    // Live input has no known ending, so no finale: group phrases only.
    const cue = data && drop ? ensembleCue(time, data.live ? time + 3600 : data.duration, drop.time, 60 / data.bpm) : { together: 0, finale: 0, progress: 0 };
    this.backupStatus.together = 0; this.backupStatus.finale = 0;
    this.backupStatus.couple = this.couple?.label ?? ''; this.backupStatus.partner = this.couple?.slot ?? -1;
    this.backupLayer.visible = this.settings.layers.dancer;
    for (const backup of this.backups) {
      backup.stand.visible = false;
      if (!drop || !lead || !data) continue;
      const period = 60 / data.bpm, delay = this.backupDelay(backup.slot) * period;
      // A staggered backup reaches the drop on its own, delayed count.
      const options = this.directorOptions();
      // Prepare transitions as soon as the plan exists, not on the drop frame.
      if (backup.adopted !== lead.sequence) {
        // Mocap takes are shared in the same order; a lead with its own native
        // clips has a different library, so the backups plan for themselves.
        if (backup.director.profiles.length === lead.profiles.length) backup.director.adopt(lead.sequence, data, options);
        else backup.director.plan(data, options);
        backup.adopted = lead.sequence;
      }
      const entrance = (time - drop.time - delay) / period / 1.5;
      if (entrance <= 0) continue;
      const local = Math.max(0, time - delay * (1 - cue.together));
      backup.stand.position.set(0, 0, 0); backup.stand.rotation.set(0, 0, 0); backup.stand.updateMatrixWorld(true);
      backup.director.update(local, sampleAt(data, local, this.settings.lookahead), options);
      // Slide in from the wings over a beat and a half, then hold the mark.
      const mark = backupMarks[backup.slot], u = Math.min(1, entrance), ease = 1 - (1 - u) ** 3;
      backup.stand.position.set(THREE.MathUtils.lerp(Math.sign(mark.x) * 5.5, mark.x, ease), 0, mark.z);
      backup.stand.rotation.y = mark.turn * ease;
      // Couples dance: the partner leaves its mark for the lead; the other backup steps wide.
      const couple = this.couple, place = couple && (couple.slot === backup.slot ? couple.partner : couple.aside);
      if (place && u >= 1) { backup.stand.position.set(place.x, 0, place.z); backup.stand.rotation.y = place.yaw; }
      backup.stand.visible = true; backup.stand.updateMatrixWorld(true);
      this.backupStatus.visible++;
    }
    if (this.backupStatus.visible === backupMarks.length) {
      this.backupStatus.together = cue.together; this.backupStatus.finale = cue.progress;
      if (cue.finale > 0) {
        const leadActor = { rig: this.rig, performer: this.performer };
        settle(leadActor, cue.finale);
        for (const backup of this.backups) {
          const sign = Math.sign(backupMarks[backup.slot].x);
          backup.stand.position.lerp(new THREE.Vector3(sign * 1.05, 0, 0), cue.finale);
          backup.stand.rotation.y *= 1 - cue.finale;
          backup.stand.updateMatrixWorld(true);
          settle(backup, cue.finale);
          finalePair(leadActor, backup, sign, cue.progress);
        }
      }
    }
  }

  async importModel(file: File) {
    const version = ++this.selectionVersion;
    const url = URL.createObjectURL(file);
    let model: THREE.Object3D | undefined;
    try {
      let clips: THREE.AnimationClip[];
      if (/\.fbx$/i.test(file.name)) { const fbx = await new FBXLoader().loadAsync(url); model = fbx; clips = fbx.animations; }
      else { const gltf = await modelLoader().loadAsync(url); model = gltf.scene; clips = gltf.animations; }
      separateMaterials(model);
      if (version !== this.selectionVersion) return false;
      this.applyCharacter(model, clips); this.characterId = ''; return true;
    } finally { URL.revokeObjectURL(url); if (model && model !== this.model) this.models.release(model); }
  }

  async importDance(file: File) {
    if (!this.model) throw new Error('Load a character first.');
    const url = URL.createObjectURL(file);
    let source: THREE.Object3D | undefined;
    try {
      let clips: THREE.AnimationClip[];
      if (/\.fbx$/i.test(file.name)) { const fbx = await new FBXLoader().loadAsync(url); source = fbx; clips = fbx.animations; }
      else { const gltf = await modelLoader().loadAsync(url); source = gltf.scene; clips = gltf.animations; }
      const sourceRig = captureRig(source);
      const mapped = clips.filter(c => !/tpose/i.test(c.name)).map(c => retarget(c, sourceRig, this.rig));
      if (!mapped.length) throw new Error('No compatible dance rig found. Use a Mixamo animation with matching bone names.');
      this.customLibrary = true; this.libraryVersion++; this.installClips(mapped);
      this.danceSources = clips.filter(c => !/tpose/i.test(c.name)).map(clip => ({ clip, rig: sourceRig }));
      this.motionSource = 'Imported mocap';
      return mapped.length;
    } finally { URL.revokeObjectURL(url); if (source) this.models.release(source); }
  }

  private fadeColors() { this.colorTransition = { from: [this.colorA, this.colorB, this.colorC].map(color => color.toArray()), start: performance.now() }; }
  setPalette(name: Palette) { this.fadeColors(); this.settings.palette = name; this.paletteBases = palettes[name].map(color => new THREE.Color(color).toArray()); }
  setColorMode(mode: string) { this.fadeColors(); this.settings.colorMode = mode; }
  setColorPace(pace: number) { this.fadeColors(); this.settings.colorPace = pace; }
  setOverlay(enabled: boolean) {
    this.overlayMode = enabled;
    this.scenery.setOverlay(enabled); this.renderSize = '';
    this.resize();
  }

  resize() {
    const width = this.host.clientWidth, height = this.host.clientHeight; if (!width || !height) return;
    // The window is drawn at the screen's own resolution and the dancers above
    // it (pipeline.ts). A recording leaves at up to twice the size instead.
    const quality = this.settings.quality, output = this.recording ? this.recordingRatio(width, height) : devicePixelRatio, frameHeight = Math.round((this.overlayMode && this.overlayFrame?.height || 0) / 64);
    const sizeKey = `${width}:${height}:${devicePixelRatio}:${output}:${quality}`;
    // Moving the dancer changes its camera framing, not its full-display GPU
    // surface. Reallocating every render target on each pointer move stutters.
    if (sizeKey !== this.renderSize) {
      this.renderSize = sizeKey; this.viewportHeight = height; this.frameHeight = -1;
      this.pipeline.resize(width, height, quality, devicePixelRatio, output);
      this.renderer.shadowMap.enabled = quality !== 'balanced';
      const shadowSize = quality === 'high' ? 2048 : 4096;
      if (this.key.shadow.mapSize.x !== shadowSize) { this.key.shadow.map?.dispose(); this.key.shadow.map = null; this.key.shadow.mapSize.setScalar(shadowSize); }
    }
    if (this.frameHeight !== frameHeight) { this.frameHeight = frameHeight; this.scenery.resize(width, height, quality, this.overlayMode ? this.overlayFrame : undefined); }
    const frame = this.overlayMode ? this.overlayFrame : undefined;
    if (frame) {
      // Extend the dancer's original frustum over the desktop, rather than
      // scaling its image to fit the larger effects surface.
      this.camera.setViewOffset(frame.width, frame.height, -frame.x, -frame.y, width, height);
    } else {
      this.camera.clearViewOffset(); this.camera.aspect = width / height;
    }
    this.camera.updateProjectionMatrix();
  }

  private recordingRatio(width: number, height: number) { return Math.min(Math.max(2, devicePixelRatio), 3, Math.sqrt(16_000_000 / (width * height)), this.renderer.capabilities.maxTextureSize / Math.max(width, height)); }
  /** The size a recording of this window comes out at. */
  recordingSize() { const width = this.host.clientWidth, height = this.host.clientHeight, ratio = this.recordingRatio(width, height); return [Math.floor(width * ratio), Math.floor(height * ratio)]; }
  /** Who and what is on stage. When this changes, a resting picture has something new to show. */
  get cast() { return [this.model?.id, ...this.backups.map(b => b.model.id), ...this.crewActors.map(a => a.model.id), this.backupStatus.state, this.backupStatus.couples, this.crewStatus.state, this.libraryVersion, this.scenery.prepared, this.lit].join(); }
  /** The dancers alone, from any camera, drawn straight away: for close inspection. */
  portrait(camera: THREE.PerspectiveCamera) { camera.updateMatrixWorld(); this.scene.updateMatrixWorld(); this.pipeline.portrait(this.scene, camera, this.renderer.toneMappingExposure); }
  setRecording(on: boolean) { this.recording = on; this.resize(); }

  /** The dancers' place on screen, from their bones. Only this part of the picture is drawn at full detail. */
  private dancerBox() {
    const { box, look, camera } = this, width = this.host.clientWidth, height = this.host.clientHeight, e = look.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).elements, unit = camera.projectionMatrix.elements[5] * height / 2, across = camera.projectionMatrix.elements[0] * width / 2;
    let left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity;
    const add = (x: number, y: number, z: number, room: number) => {
      const w = e[3] * x + e[7] * y + e[11] * z + e[15]; if (w < .05) return;
      const px = ((e[0] * x + e[4] * y + e[8] * z + e[12]) / w * .5 + .5) * width, py = (.5 - (e[1] * x + e[5] * y + e[9] * z + e[13]) / w * .5) * height, rx = room * across / w, ry = room * unit / w;
      if (px - rx < left) left = px - rx; if (px + rx > right) right = px + rx; if (py - ry < top) top = py - ry; if (py + ry > bottom) bottom = py + ry;
    };
    // Room for what hangs off the bones: hair, sleeves, skirts and shoes.
    const figure = (rig: RigRest) => { for (const { node } of rig.values()) { const m = node.matrixWorld.elements; add(m[12], m[13], m[14], .34); } };
    if (this.performer.visible) figure(this.rig);
    if (this.backupLayer.visible) for (const backup of this.backups) if (backup.stand.visible) figure(backup.rig);
    if (this.crewLayer.visible) for (const actor of this.crewActors) if (actor.stand.visible) figure(actor.rig);
    if (this.halo.visible) add(this.halo.position.x, this.halo.position.y, this.halo.position.z, .4);
    if (this.handTrailLayer.visible) for (const trail of this.handTrails) if (trail.line.visible) for (const { point } of trail.samples) add(point.x, point.y, point.z, .06);
    if (!(right > left)) return undefined;
    box.x = left; box.y = top; box.width = right - left; box.height = bottom - top; return box;
  }

  /** Generous hit regions follow the posed skeleton, excluding scene effects.
   * Avoid testing every triangle of high-detail skinned models on mouse move. */
  hitPerformer(x: number, y: number) {
    if (!this.model || !this.performer.visible) return false;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const radius = Math.max(12, Math.min(30, (this.overlayFrame?.width ?? rect.width) * .035));
    for (const { node } of this.rig.values()) {
      node.getWorldPosition(this.hitPoint).project(this.camera);
      (node.parent ?? node).getWorldPosition(this.hitParent).project(this.camera);
      if (this.hitPoint.z < -1 || this.hitPoint.z > 1) continue;
      const ax = rect.left + (this.hitPoint.x + 1) * rect.width / 2, ay = rect.top + (1 - this.hitPoint.y) * rect.height / 2;
      const bx = rect.left + (this.hitParent.x + 1) * rect.width / 2, by = rect.top + (1 - this.hitParent.y) * rect.height / 2;
      const dx = bx - ax, dy = by - ay;
      const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1)));
      if (Math.hypot(x - ax - dx * t, y - ay - dy * t) < radius) return true;
    }
    return false;
  }

  render(time: number, frame?: Frame) {
    const motion = this.settings.motion, intensity = this.settings.intensity;
    const t = time * motion, e = (frame?.energy ?? .25) * intensity, bass = (frame?.bass ?? .2) * intensity, beat = (frame?.beat ?? 0) * intensity, anticipation = frame?.anticipation ?? 0, impact = (frame?.impact ?? 0) * intensity;
    let colors = sampleColors(this.paletteBases, frame?.beatPosition ?? time * 110 / 60, this.settings.colorMode, motion < .5, this.settings.colorPace);
    if (this.colorTransition) {
      const progress = (performance.now() - this.colorTransition.start) / 3200;
      colors = mixColors(this.colorTransition.from, colors, silkEase(progress));
      if (progress >= 1) this.colorTransition = undefined;
    }
    // Song-part effects come first: a blackout takes the whole house down with it.
    const effectTime = Math.max(0, time - (this.overlayMode ? this.overlayEffectDelayBeats * 60 / (this.analysis?.bpm || 120) : 0));
    const moments = this.updateMoments(effectTime, t, frame), dark = moments.dark * (this.overlayMode ? .35 : 1);
    this.colorA.fromArray(colors[0]); this.colorB.fromArray(colors[1]); this.colorC.fromArray(colors[2]);
    if (dark > 0) for (const color of moments.palette) color.multiplyScalar(1 - dark * .94);
    this.performer.visible = this.settings.layers.dancer; this.portal.visible = this.settings.layers.portal; this.geometryLayer.visible = this.settings.layers.geometry; this.atmosphere.visible = this.settings.layers.atmosphere; this.foreground.visible = this.settings.layers.foreground;
    this.orbitLayer.visible = this.settings.layers.geometry;
    const performerOnly = this.overlayMode && this.overlayPerformerOnly;
    this.handTrailLayer.visible = this.settings.layers.dancer && (this.overlayMode ? this.overlayHandTrails : this.settings.layers.foreground);
    if (performerOnly) { this.portal.visible = false; this.geometryLayer.visible = false; this.orbitLayer.visible = false; this.atmosphere.visible = false; this.foreground.visible = false; }
    // On the desktop the dancer shares the screen with real work: no scenery behind them, and every effect stays close.
    const near = this.overlayMode && !this.overlayPortal;
    if (near) { this.portal.visible = false; this.orbitLayer.visible = false; this.atmosphere.visible = false; }
    this.foreground.scale.setScalar(near ? nearReach : 1); moments.group.scale.setScalar(near ? nearReach : 1);
    // The lead dances at the origin (foot planting works in its own frame); a couples dance then carries it.
    this.leadStand.position.set(0, 0, 0); this.leadStand.rotation.set(0, 0, 0); this.leadStand.updateMatrixWorld(true);
    if (this.director) {
      this.cueEnsemble(time);
      this.updateHair(time, frame);
      this.danceState = this.director.state;
      if (this.couple) { this.leadStand.position.set(this.couple.lead.x, 0, this.couple.lead.z); this.leadStand.rotation.y = this.couple.lead.yaw; this.leadStand.updateMatrixWorld(true); }
    }
    else this.couple = undefined;
    this.updateBackups(time);
    this.updateCrew(time, frame);
    const tension = this.danceState.tension, release = this.danceState.release;
    const show = this.spectacle.update(effectTime, frame, this.settings);
    const worldWeight = (id: number) => (show.previous === id ? 1 - show.mix : 0) + (show.world === id ? show.mix : 0);
    const retro = retroWorlds.reduce((sum, id) => sum + worldWeight(id), 0);
    // One musical clock for every retro backdrop: scroll, swing and color
    // cycling are measured in beats from the phrase grid, so cycles restart on
    // bar one and stay locked through tempo drift, seeks and exports.
    const beatClock = retroClock(frame?.beatPosition ?? time * 110 / 60, frame ? barAnchor(this.analysis) : 0, this.settings.retroTempo, motion < .5);
    this.updateFinish(effectTime, frame, show, retro, impact, beatClock);
    this.updateHandTrails(time, frame ? frame.motionEnergy : .5, release);
    this.halo.visible = this.performer.visible && !!this.head && !performerOnly;
    this.halo.children.forEach((mesh, i) => ((mesh as THREE.Mesh).material as THREE.MeshBasicMaterial).color.copy(i ? this.colorA : this.colorC));
    if (this.head) { this.performer.updateMatrixWorld(true); this.head.getWorldPosition(this.halo.position); this.halo.position.y += .32; this.halo.rotation.z = Math.sin(t * .5) * .1; }
    const cleanLighting = performerOnly || (this.overlayMode && this.overlaySoftExplosions);
    this.rim.visible = !cleanLighting;
    // Build: light pops ride the snare roll and grow with tension; the gap
    // before a drop pulls the light down so the release lands brighter.
    const building = this.danceState.build ?? 0, gap = this.danceState.gap ?? 0;
    const pop = (frame?.snareHit ?? 0) * building * intensity * (1 - gap);
    this.rim.color.copy(this.colorB); this.rim.intensity = (5 + bass * 5 + release * 9 + pop * 16 + building * 4) * (1 - gap * .6) * (1 - dark * .5);
    this.key.color.set(cleanLighting ? 0xfff8ee : 0xfff3f9);
    this.key.intensity = cleanLighting ? 2.1 : (1.8 - tension * .15 + release * .35) * (1 - gap * .45 * (1 - dark)) * (1 + dark * .3);
    this.renderer.toneMappingExposure = cleanLighting ? 1.05 : 1.05 + impact * .22 * motion - gap * .18;
    const lift = THREE.MathUtils.clamp(Number.isFinite(this.settings.modelLighting) ? this.settings.modelLighting - 1 : 0, 0, 1);
    this.modelLift.value = lift;
    this.fill.color.set(cleanLighting ? 0xffffff : 0xe4ecff); this.fill.intensity = cleanLighting ? .65 : .55 * (1 - dark * .85);
    this.ambient.intensity = .35 * (1 - dark * .8); this.scene.environmentIntensity = .45 * (1 - dark * .8);
    // Firelight from the flame jets warms the side and rim lights.
    if (moments.heat > .01 && !cleanLighting) { const heat = Math.min(1, moments.heat); this.fill.color.lerp(this.ember, heat * .85); this.fill.intensity += heat * 1.5; this.rim.color.lerp(this.ember, heat * .6); this.rim.intensity += heat * 9; }
    const amounts = sampleScenery(this.spectacle.plan.scenes, effectTime, this.amounts); amounts.crystals *= 1 - moments.clear;
    // Some worlds bring architecture of their own; on the desktop the gate is the way in.
    const worlds = this.scenery.worlds, presence = this.overlayMode ? this.analysis ? 1 : .42 : (worlds[show.previous]?.portal ?? 1) * (1 - show.mix) + (worlds[show.world]?.portal ?? 1) * show.mix;
    amounts.portal *= presence; if (near) amounts.portal = amounts.crystals = amounts.loops = 0;
    const softExplosions = this.overlayMode && this.overlaySoftExplosions && !performerOnly;
    const strongest = (type: string) => show.active.reduce((best: any, event: any) => event.type === type && event.envelope > (best?.envelope ?? 0) ? event : best, undefined), fan = strongest('fan'), riser = strongest('riser'), power = this.settings.effects * intensity * (motion < .5 ? .3 : 1);
    this.scenery.update({
      show, time: effectTime, animated: t, beat: (frame?.beatPosition ?? time * 110 / 60) - (frame ? barAnchor(this.analysis) : 0), clock: beatClock, period: 60 / (this.analysis?.bpm || 110), data: this.analysis, frame,
      kick: (frame?.kickHit ?? 0) * intensity, retroKick: Math.max(frame?.kickHit ?? 0, impact * .8) * intensity * this.settings.retroPulse * (motion < .5 ? .3 : 1), snare: (frame?.snareHit ?? 0) * intensity, energy: e * (1 + release * .55), bass, treble: (frame?.treble ?? .2) * intensity,
      tension, release, impact, dark, motion, intensity: Math.min(1.2, intensity * 1.25), fan: (fan?.envelope ?? 0) * power, sweep: fan ? Math.sin(fan.progress * Math.PI) : 0, fanTurn: fan?.variant ?? 0, riser: (riser?.envelope ?? 0) * power, rise: riser?.progress ?? 0,
      amount: amounts, overlay: this.overlayMode, rings: near ? 0 : (.22 + release * .5) * amounts.floor * intensity,
    });
    let lastImpact: any; for (const cue of this.impacts()) if (cue.time <= effectTime) lastImpact = cue;
    for (let i = 0; i < this.shockwaves.length; i++) {
      const ring = this.shockwaves[i], material = ring.material as THREE.MeshBasicMaterial;
      material.color.copy(i % 2 ? this.colorB : this.colorC);
      const age = lastImpact ? effectTime - lastImpact.time - (i - 1) * .12 : -1;
      material.opacity = (i === 0 ? tension * .45 : age >= 0 && age < 2.2 ? Math.pow(1 - age / 2.2, 2) * .7 * intensity : 0) * this.settings.effects * motion;
      ring.scale.setScalar(i === 0 ? 3.5 - tension * 2 * motion : .4 + Math.max(0, age) * (3 + i * .35) * motion);
      ring.rotation.z = i * .18 + time * .04; if (i > 0) ring.position.z = -.7 - i * .25 + Math.max(0, age) * .8;
    }
    // Continuous camera paths, modest angular range; the performer stays in frame.
    const cameraMotion = this.settings.camera === 'locked' ? 0 : motion;
    const orbit = Math.sin(t * .085) * (this.settings.camera === 'orbit' ? .31 : .15 + worldWeight(5) * .1 + release * .15) * cameraMotion;
    const distance = (this.camera.aspect < 1.3 ? 7.8 : 6.4) - tension * .55 * cameraMotion + release * .6 * cameraMotion + worldWeight(3) * .25 * cameraMotion;
    this.camera.position.set(Math.sin(orbit) * distance, 1.85 + (Math.sin(t * .12) * .13 + worldWeight(4) * .12) * cameraMotion, Math.cos(orbit) * distance);
    // A short, decaying shake on the drop, studio view only: the overlay's
    // dancer box keeps its framing.
    if (!this.overlayMode && impact > .02) {
      const shake = impact * .045 * cameraMotion;
      this.camera.position.x += Math.sin(time * 71) * shake; this.camera.position.y += Math.sin(time * 53 + 1.3) * shake * .7;
    }
    this.camera.lookAt(0, 1.3, -.2);
    this.scenery.dust.visible = !softExplosions && !near;
    if (near) { this.spectacle.comets.visible = false; for (const ring of this.spectacle.floor) ring.scale.multiplyScalar(.28); }
    if (softExplosions) {
      this.portal.visible = false; this.geometryLayer.visible = false; this.orbitLayer.visible = false; this.atmosphere.visible = false; this.halo.visible = false;
      this.spectacle.comets.visible = false;
      this.shockwaves.forEach(ring => { ring.visible = false; });
      const sparks = (this.spectacle.sparks.material as THREE.ShaderMaterial).uniforms;
      sparks.uPower.value *= .28; sparks.uMotion.value *= .35; sparks.uPixel.value *= .8;
    } else this.shockwaves.forEach(ring => { ring.visible = !near; });
    // Effects never change the camera: the container controls dancer size,
    // regardless of which effects preset is selected or which cue is playing.
    this.bloom.strength = this.settings.bloom * (.7 + e * .25 + impact * .25 + release * .18 + building * .2 + pop * .35) * (1 - gap * .5);
    if (softExplosions) this.bloom.strength *= .45;
    this.bloom.enabled = !performerOnly && this.settings.bloom > .001;
    if (!this.lit) return;
    const { pipeline, camera } = this, light = worlds[show.world]?.light, age = lastImpact ? effectTime - lastImpact.time : -1;
    camera.updateMatrixWorld(); for (const scene of [this.back, this.scene, this.front]) scene.updateMatrixWorld();
    // Light streams past the dancer from the world's own light, or out of the portal.
    const from = this.hitPoint.set(...(this.overlayMode || !light ? [portalAt.x, portalAt.y, portalAt.z] as const : light)).project(camera); this.source.set(from.x * .5 + .5, from.y * .5 + .5);
    const shafts = (worlds[show.world]?.rays ?? .5) * (.20 + (frame?.kickHit ?? 0) * intensity * .14 + release * .30 + impact * .55) * this.settings.bloom * (this.overlayMode ? amounts.portal * .8 : 1) * (1 - gap * .6);
    // A drop bends the air: one ring runs outward through the whole picture.
    const centre = this.hitPoint.set(0, 1.4, -.7).project(camera), bend = age >= 0 && age < 1.2 && !performerOnly && !softExplosions && !near ? (1 - age / 1.2) ** 2 * .030 * this.settings.effects * motion * intensity : 0;
    pipeline.shock.value.set(centre.x * .5 + .5, centre.y * .5 + .5, age * .95, bend);
    this.renderer.info.reset(); if (this.atmosphere.visible) this.scenery.renderSkies(camera);
    pipeline.render({
      camera, scenes: { back: this.back, dancers: this.scene, front: this.front }, region: this.dancerBox(), overlay: this.overlayMode, clean: performerOnly, mirror: this.geometryLayer.visible,
      bloom: this.bloom.enabled ? this.bloom.strength : 0, exposure: this.renderer.toneMappingExposure, shafts: softExplosions ? 0 : shafts, source: this.source, pass: (name, pixels, view) => { this.scenery.pass(name, pixels, view); this.passPixels(pixels); },
    });
    this.drawCalls = this.renderer.info.render.calls;
    this.frames++; const now = performance.now(); if (now - this.lastFps > 700) { this.fps = Math.round(this.frames * 1000 / (now - this.lastFps)); this.frames = 0; this.lastFps = now; }
  }
  previousMove?: number;

  /** Points are sized for the pass they are drawn in. */
  private passPixels(pixels: number) { const size = pixels * this.foreground.scale.x; this.moments.pixels(size); this.spectacle.pixels(size); }

  /** Which moments play now, and how they bend the house lights. */
  private updateMoments(time: number, animated: number, frame?: Frame) {
    const { settings } = this, data = this.analysis, moments = this.moments, beat = (frame?.beatPosition ?? time * 110 / 60) - (frame ? barAnchor(data) : 0), period = 60 / (data?.bpm || 110);
    const performerOnly = this.overlayMode && this.overlayPerformerOnly, voice = data?.vocal as Float32Array | undefined;
    moments.group.visible = settings.layers.foreground && !performerOnly;
    moments.update(this.spectacle.plan.moments, time, {
      time: animated, beat: frame ? beat - (this.overlayMode ? this.overlayEffectDelayBeats : 0) : beat, period, kick: (frame?.kickHit ?? 0) * settings.intensity, power: moments.group.visible ? Math.min(1.25, settings.effects * (.55 + settings.intensity * .6)) : 0,
      reduced: settings.motion < .5, gentle: this.overlayMode && this.overlaySoftExplosions,
      voice: ago => voice ? voice[Math.max(0, Math.min(voice.length - 1, Math.round((time - ago) / data.dt)))] ?? 0 : 0,
    }, settings.moments);
    return moments;
  }

  /** Screen finish, scored like the show: every term is a function of song time. */
  private updateFinish(time: number, frame: Frame | undefined, show: Spectacle['state'], retro: number, impact: number, clock: number) {
    const f = finishState(this.settings, show, { retro, kickHit: frame?.kickHit ?? 0, impact, clock, reduced: this.settings.motion < .5, overlay: this.overlayMode });
    const u = this.pipeline.finish;
    u.uScan.value = f.scan; u.uGrain.value = f.grain; u.uVignette.value = f.vignette; u.uAberration.value = f.aberration;
    u.uTrack.value = f.track; u.uTrackY.value = f.trackY; u.uRoll.value = f.roll; u.uRollStrength.value = f.rollStrength;
    u.uTime.value = time; u.uLines.value = this.viewportHeight / 3;
  }

  private updateHair(time: number, frame?: Frame) {
    if (!this.director) return;
    const hair = this.hair, options = this.directorOptions();
    if (!hair.length || !this.head) { this.director.update(time, frame, options); return; }
    // Sample the known choreography behind the head. This finite lag filter
    // produces damped follow-through without accumulated spring drift: paused
    // frames and repeated seeks reconstruct exactly the same hair pose.
    const history = [.07, .14, .23].map(delay => {
      const earlier = Math.max(0, time - delay);
      this.director!.update(earlier, this.analysis ? sampleAt(this.analysis, earlier, this.settings.lookahead) : undefined, options);
      return { rotation: this.head!.getWorldQuaternion(new THREE.Quaternion()), position: this.head!.getWorldPosition(new THREE.Vector3()) };
    });
    this.director.update(time, frame, options);
    const current = this.head.getWorldQuaternion(new THREE.Quaternion()), inverse = current.clone().invert();
    const position = this.head.getWorldPosition(new THREE.Vector3());
    const gravity = new THREE.Vector3(0, 1, 0).applyQuaternion(inverse);
    for (const bone of hair) {
      const { segment, sector } = bone;
      const delayed = history[segment], drift = delayed.position.clone().sub(position).applyQuaternion(inverse).clampLength(0, .25);
      const lag = current.clone().invert().multiply(delayed.rotation);
      if (lag.w < 0) lag.set(-lag.x, -lag.y, -lag.z, -lag.w);
      const angle = 2 * Math.acos(THREE.MathUtils.clamp(lag.w, -1, 1));
      // Past half a turn the short way round is the other way: a fast spin lets go of the trail before it would flip.
      const axis = new THREE.Vector3(lag.x, lag.y, lag.z).normalize();
      const follow = new THREE.Quaternion().setFromAxisAngle(axis.lengthSq() ? axis : new THREE.Vector3(1, 0, 0), Math.min(.16, angle * .32) * (1 - THREE.MathUtils.smoothstep(angle, 1.6, 3)));
      const energy = frame?.motionEnergy ?? .4;
      const ripple = Math.sin(time * 3.2 - segment * .7 + sector * .35) * (.006 + energy * .016);
      const inertia = new THREE.Quaternion().setFromEuler(new THREE.Euler(
        THREE.MathUtils.clamp(drift.z * .35 + gravity.z * .045 + ripple, -.085, .085),
        0, THREE.MathUtils.clamp(-drift.x * .35 - gravity.x * .045 + ripple * .3, -.085, .085)));
      follow.multiply(inertia);
      // Convert head-space lag to the authored local axis of each hair bone.
      const world = bone.node.getWorldQuaternion(new THREE.Quaternion());
      const delta = world.clone().invert().multiply(current).multiply(follow).multiply(inverse).multiply(world);
      bone.node.quaternion.multiply(delta).normalize();
      bone.node.updateWorldMatrix(false, true);
    }
  }

  private updateHandTrails(time: number, energy: number, release: number) {
    const reset = time < this.lastTrailTime || Math.abs(time - this.lastTrailTime) > .2;
    this.performer.updateMatrixWorld(true);
    this.handTrails.forEach((trail, i) => {
      const hand = this.rig.get(i ? 'righthand' : 'lefthand')?.node, { samples, spare } = trail;
      trail.line.visible = !!hand && this.settings.layers.dancer && energy > .1;
      if (!hand) return;
      if (reset) spare.push(...samples.splice(0));
      if (time !== this.lastTrailTime) { const sample = spare.pop() ?? { time: 0, point: new THREE.Vector3() }; sample.time = time; sample.point.setFromMatrixPosition(hand.matrixWorld); samples.push(sample); }
      while (samples.length && time - samples[0].time >= .48) spare.push(samples.shift()!);
      const positions = trail.line.geometry.getAttribute('position') as THREE.BufferAttribute;
      if (samples.length > 1) smoothTrail(samples, positions.array as Float32Array);
      else { const point = samples[0]?.point ?? this.hitPoint.setFromMatrixPosition(hand.matrixWorld); for (let j = 0; j < positions.count; j++) positions.setXYZ(j, point.x, point.y, point.z); }
      positions.needsUpdate = true;
      const material = trail.line.material as THREE.LineBasicMaterial;
      // Normal coverage keeps isolated trails visible through the clean alpha
      // pass without turning bloom or colored character lighting back on.
      material.blending = this.overlayMode ? THREE.NormalBlending : THREE.AdditiveBlending;
      material.color.copy(i ? this.colorB : this.colorC); material.opacity = (.15 + energy * .45 + release * .2) * this.settings.intensity;
    });
    this.lastTrailTime = time;
  }
}
