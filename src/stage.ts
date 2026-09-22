import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { SavePass } from 'three/addons/postprocessing/SavePass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { sampleAt } from './analysis.mjs';
import { captureRig, retarget, type RigRest } from './retarget';
import { characters, defaultCharacter } from './characters';
import { Choreographer } from './choreographer';
import { ensembleCue, settle, finalePair } from './ensemble';
import { motionCatalog } from './motions.mjs';
import { Spectacle, environmentShader } from './spectacle';
import { palettes, sampleColors, mixColors, silkEase } from './colors.mjs';

export { palettes };
type Palette = keyof typeof palettes;
type Frame = ReturnType<typeof sampleAt>;
type Backup = { slot: number; stand: THREE.Group; performer: THREE.Group; model: THREE.Object3D; rig: RigRest; director: Choreographer; adopted?: any[] };
// Backup formation: upstage left and right, angled slightly toward the lead.
const backupMarks = [{ x: -1.75, z: -1.05, turn: .2 }, { x: 1.75, z: -1.05, turn: -.2 }];
// The same two-beat step used to stagger the second dancer's effects.
export const staggerBeats = 2;
export const backupEntranceDrop = 3;
const glow = (color: THREE.ColorRepresentation, opacity = 1) => new THREE.MeshBasicMaterial({ color, transparent: opacity < 1, opacity, blending: THREE.AdditiveBlending, depthWrite: false });
const seed = (n: number) => { const v = Math.sin(n * 127.1 + 311.7) * 43758.5453; return v - Math.floor(v); };
async function loadMotionLibrary() {
  // FileLoader works in both Vite and Electron's file:// production build.
  const bytes = await new THREE.FileLoader().setResponseType('arraybuffer').loadAsync('./motions/library.json.gz') as ArrayBuffer;
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  const data = await new Response(stream).json();
  if (data.length !== motionCatalog.length) throw new Error('Shared dance library does not match the motion catalog.');
  return data.map((entry: any, index: number) => {
    const clip = THREE.AnimationClip.parse(entry.clip); clip.name = motionCatalog[index].label;
    const rig: RigRest = new Map(entry.rig.map((bone: any) => {
      const node = new THREE.Bone(); node.name = bone.name;
      return [bone.key, { node, world: new THREE.Quaternion().fromArray(bone.world), parent: new THREE.Quaternion().fromArray(bone.parent), position: new THREE.Vector3().fromArray(bone.position), rotation: new THREE.Quaternion().fromArray(bone.rotation) }];
    }));
    return { clip, rig };
  });
}

export class Stage {
  renderer: THREE.WebGLRenderer;
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(39, 1, .05, 150);
  composer: EffectComposer;
  bloom: UnrealBloomPass;
  spectacle: Spectacle;
  overlayMode = false;
  overlayFrame?: { x: number; y: number; width: number; height: number };
  overlayPerformerOnly = false;
  overlaySoftExplosions = false;
  overlayHandTrails = true;
  overlayEffectDelayBeats = 0;
  private alphaCapture: SavePass;
  private alphaOutput: ShaderPass;
  private stageSurface: THREE.Object3D[] = [];
  private studioFog = new THREE.FogExp2(0x050610, .025);
  portal = new THREE.Group();
  geometryLayer = new THREE.Group();
  atmosphere = new THREE.Group();
  foreground = new THREE.Group();
  handTrailLayer = new THREE.Group();
  performer = new THREE.Group();
  backupLayer = new THREE.Group();
  backups: Backup[] = [];
  backupStatus = { state: 'off' as 'off' | 'loading' | 'ready' | 'error', name: '', drops: 0, entrance: undefined as number | undefined, visible: 0, together: 0, finale: 0 };
  private backupKey = 'off';
  private backupVersion = 0;
  private libraryVersion = 0;
  rings: THREE.Mesh[] = [];
  rails: THREE.LineLoop[] = [];
  bars: THREE.InstancedMesh;
  crystals: THREE.InstancedMesh;
  particles: THREE.Points;
  ribbons: THREE.Mesh[] = [];
  shockwaves: THREE.Mesh[] = [];
  stageRings: THREE.Mesh[] = [];
  handTrails: { line: THREE.Line; samples: { time: number; point: THREE.Vector3 }[] }[] = [];
  private lastTrailTime = -1;
  halo = new THREE.Group();
  head?: THREE.Object3D;
  backdrop: THREE.Mesh;
  mixer?: THREE.AnimationMixer;
  actions: THREE.AnimationAction[] = [];
  wrapActions: THREE.AnimationAction[] = [];
  rig: RigRest = new Map();
  idleAction?: THREE.AnimationAction;
  feet: THREE.Object3D[] = [];
  footClearance = 0;
  jointBase = new Map<THREE.Object3D, THREE.Quaternion>();
  danceState = { pace: .5, move: 'Sway', accent: 0, combo: 'Breathe & flow', role: 'calm', next: '', tension: 0, release: 0, build: 0, gap: 0, vocal: 0, blended: false, progress: 0 };
  director?: Choreographer;
  private analysis: any;
  private customLibrary = false;
  private nativeCharacterMotion = false;
  model?: THREE.Object3D;
  characterId = defaultCharacter.id;
  motionSource = 'Shared mocap';
  private selectionVersion = 0;
  private danceSources: { clip: THREE.AnimationClip; rig: RigRest }[] = [];
  ready: Promise<void>;
  modelError = '';
  rendererName = '';
  drawCalls = 0;
  fps = 0;
  private frames = 0;
  private lastFps = performance.now();
  private dummy = new THREE.Object3D();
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
  settings = { modelLighting: 1, intensity: .75, bloom: .65, effects: .85, environment: 'auto', colorMode: 'phrase', colorPace: .75, camera: 'director', quality: 'ultra', palette: 'ultraviolet' as Palette, lookahead: 8, motion: 1, jointSync: .7, dancePace: 'auto', fluidity: .85, complexity: .8, danceStyle: 'cinematic', backupDancers: 'off', backupStagger: true, layers: { dancer: true, portal: true, geometry: true, atmosphere: true, foreground: true } };

  constructor(private host: HTMLElement, initialCharacter = defaultCharacter.id) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, premultipliedAlpha: true, powerPreference: 'high-performance', preserveDrawingBuffer: false });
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
    this.scene.fog = this.studioFog;
    this.scene.add(this.portal, this.geometryLayer, this.atmosphere, this.foreground, this.handTrailLayer, this.performer, this.backupLayer);
    this.portal.position.set(0, 1.35, -2.5);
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

    this.backdrop = new THREE.Mesh(new THREE.PlaneGeometry(95, 65), new THREE.ShaderMaterial({
      depthWrite: false, depthTest: false, uniforms: { uTime: { value: 0 }, uEnergy: { value: .3 }, uA: { value: this.colorA }, uB: { value: this.colorB }, uWorld: { value: 0 }, uPrevious: { value: 0 }, uMix: { value: 1 }, uTension: { value: 0 }, uAspect: { value: 1 } },
      vertexShader: 'varying vec2 vUv; void main(){vUv=uv;gl_Position=vec4(uv*2.-1.,.9999,1.);}',
      fragmentShader: environmentShader
    }));
    this.backdrop.frustumCulled = false; this.backdrop.renderOrder = -1000; this.atmosphere.add(this.backdrop);

    for (let i = 0; i < 9; i++) {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(1.5 + i * .43, i % 3 === 0 ? .026 : .009, 8, 160), glow(this.colorA));
      (ring.material as THREE.MeshBasicMaterial).transparent = true;
      ring.position.z = -i * .24; this.portal.add(ring); this.rings.push(ring);
      if (i % 2 === 0) {
        const points = Array.from({ length: 6 }, (_, j) => new THREE.Vector3(Math.cos(j / 6 * Math.PI * 2) * (2.2 + i * .35), Math.sin(j / 6 * Math.PI * 2) * (2.2 + i * .35), -i * .18));
        const rail = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(points), new THREE.LineBasicMaterial({ color: this.colorB, transparent: true, opacity: .65, blending: THREE.AdditiveBlending }));
        this.portal.add(rail); this.rails.push(rail);
      }
    }
    this.bars = new THREE.InstancedMesh(new THREE.BoxGeometry(.025, 1, .025), glow(this.colorA), 192); this.portal.add(this.bars);
    this.crystals = new THREE.InstancedMesh(new THREE.OctahedronGeometry(.13), new THREE.MeshStandardMaterial({ color: this.colorA, emissive: this.colorB, emissiveIntensity: .5, metalness: .8, roughness: .2 }), 72); this.geometryLayer.add(this.crystals);

    const floor = new THREE.Mesh(new THREE.CircleGeometry(3.3, 96), new THREE.MeshStandardMaterial({ color: 0x0a0817, metalness: .55, roughness: .4, transparent: true, opacity: .3, depthWrite: false }));
    floor.rotation.x = -Math.PI / 2; floor.position.y = -.025; this.geometryLayer.add(floor);
    for (let i = 0; i < 5; i++) {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(.8 + i * .47, .009, 6, 120), glow(i % 2 ? this.colorA : this.colorC, .5));
      ring.rotation.x = -Math.PI / 2; ring.position.y = -.015; this.geometryLayer.add(ring); this.stageRings.push(ring);
    }
    const grid = new THREE.GridHelper(26, 32, 0x403461, 0x1b2036); grid.position.y = -.04; (grid.material as THREE.Material).transparent = true; (grid.material as THREE.Material).opacity = .35; this.geometryLayer.add(grid);
    this.stageSurface = [floor, grid];

    // GPU ribbons: immutable geometry; the vertex shader supplies all deformation.
    // Clamp the alpha base at ribbon edges: interpolation can stray below zero,
    // and a fractional power would spread NaNs through the desktop bloom pass.
    for (let i = 0; i < 4; i++) {
      const ribbon = new THREE.Mesh(new THREE.PlaneGeometry(1, 1, 220, 1), new THREE.ShaderMaterial({
        side: THREE.DoubleSide, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false,
        uniforms: { uTime: { value: 0 }, uEnergy: { value: .3 }, uIndex: { value: i }, uColor: { value: i % 2 ? this.colorB : this.colorC } },
        vertexShader: `uniform float uTime,uEnergy,uIndex; varying vec2 vUv;void main(){vUv=uv;float a=uv.x*6.28318+uTime*.12+uIndex*1.5708;float r=2.4+sin(a*3.+uTime*.2)*.22+uEnergy*.2;vec3 p=vec3(cos(a)*r,sin(a)*r*.65+1.3,-1.3+sin(a*2.+uIndex)*1.4);p+=vec3(0.,(uv.y-.5)*(.012+uEnergy*.025),0.);gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);}`,
        fragmentShader: 'uniform vec3 uColor;varying vec2 vUv;void main(){gl_FragColor=vec4(uColor*1.6,pow(max(0.,sin(vUv.x*3.14159)),.3)*.7);}'
      }));
      ribbon.frustumCulled = false; this.geometryLayer.add(ribbon); this.ribbons.push(ribbon);
    }
    const count = 5200, positions = new Float32Array(count * 3), seeds = new Float32Array(count);
    for (let i = 0; i < count; i++) { positions[i * 3] = (seed(i + 1) - .5) * 32; positions[i * 3 + 1] = (seed(i + 6000) - .5) * 22; positions[i * 3 + 2] = -22 + seed(i + 12000) * 29; seeds[i] = seed(i + 18000); }
    const particleGeometry = new THREE.BufferGeometry(); particleGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3)); particleGeometry.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 1));
    this.particles = new THREE.Points(particleGeometry, new THREE.ShaderMaterial({
      transparent: true, blending: THREE.AdditiveBlending, depthWrite: false,
      uniforms: { uTime: { value: 0 }, uEnergy: { value: .3 }, uImpact: { value: 0 }, uColor: { value: this.colorC }, uPixel: { value: this.renderer.getPixelRatio() } },
      vertexShader: `attribute float aSeed;uniform float uTime,uEnergy,uImpact,uPixel;varying float vAlpha;void main(){vec3 p=position;p.y=mod(p.y+uTime*(.08+aSeed*.15)+11.,22.)-11.;p.x+=sin(uTime*.1+aSeed*40.)*.5;p.xy*=1.+uImpact*.13;vec4 mv=modelViewMatrix*vec4(p,1.);gl_Position=projectionMatrix*mv;gl_PointSize=clamp((7.+aSeed*14.)*uPixel/-mv.z,1.,9.);vAlpha=(.15+aSeed*.5)*(1.+uEnergy*.3);}`,
      fragmentShader: 'uniform vec3 uColor;varying float vAlpha;void main(){float d=length(gl_PointCoord-.5)*2.;if(d>1.)discard;gl_FragColor=vec4(uColor,(1.-d)*(1.-d)*vAlpha);}'
    }));
    this.particles.frustumCulled = false; this.foreground.add(this.particles);
    for (let i = 0; i < 6; i++) {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(1, .015, 6, 180), glow(this.colorC, 0));
      ring.position.set(0, 1.4, -.7 - i * .4); this.foreground.add(ring); this.shockwaves.push(ring);
    }
    for (let i = 0; i < 2; i++) {
      const geometry = new THREE.BufferGeometry(); geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(48 * 3), 3));
      const line = new THREE.Line(geometry, new THREE.LineBasicMaterial({ color: i ? this.colorB : this.colorC, transparent: true, opacity: .5, blending: THREE.AdditiveBlending, depthWrite: false }));
      line.frustumCulled = false; this.handTrailLayer.add(line); this.handTrails.push({ line, samples: [] });
    }
    for (let i = 0; i < 2; i++) {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(.24 + i * .055, .006, 6, 72), glow(i ? this.colorA : this.colorC));
      ring.rotation.x = Math.PI / 2 - .28; this.halo.add(ring);
    }
    this.scene.add(this.halo);
    this.spectacle = new Spectacle(this.portal, this.atmosphere, this.geometryLayer, this.foreground, [this.colorA, this.colorB, this.colorC]);
    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.alphaCapture = new SavePass(); this.alphaCapture.enabled = false; this.composer.addPass(this.alphaCapture);
    this.bloom = new UnrealBloomPass(new THREE.Vector2(1000, 700), .6, .55, .8); this.composer.addPass(this.bloom); this.composer.addPass(new OutputPass());
    // Bloom's blur passes write alpha=1. Preserve the original scene coverage,
    // then give luminous spill its own coverage in the final premultiplied image.
    this.alphaOutput = new ShaderPass({
      uniforms: { tDiffuse: { value: null }, tBase: { value: this.alphaCapture.renderTarget.texture }, uClean: { value: false }, toneMappingExposure: { value: this.renderer.toneMappingExposure } },
      vertexShader: 'varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
      // Soften bloom at the viewport edge without changing dancer framing.
      fragmentShader: `uniform sampler2D tDiffuse,tBase;uniform bool uClean;varying vec2 vUv;
        #include <tonemapping_pars_fragment>
        void main(){
          vec4 base=texture2D(tBase,vUv);
          if(uClean){
            // Resolve HDR coverage before tone mapping, then premultiply in
            // output space. Tone mapping covered RGB directly lights up fine
            // hair silhouettes against a transparent desktop.
            vec3 color=base.a>0.0001?base.rgb/base.a:vec3(0.);
            color=sRGBTransferOETF(vec4(ACESFilmicToneMapping(color),1.)).rgb;
            gl_FragColor=vec4(color*base.a,base.a);return;
          }
          vec3 rgb=clamp(texture2D(tDiffuse,vUv).rgb,0.,1.);float coverage=base.a;
          float glow=max(rgb.r,max(rgb.g,rgb.b));float alpha=clamp(max(coverage,glow),0.,1.);
          float edge=1.-smoothstep(.94,1.,max(abs(vUv.x*2.-1.),abs(vUv.y*2.-1.)));
          gl_FragColor=vec4(rgb,alpha)*edge;
        }`,
    });
    this.alphaOutput.material.toneMapped = false;
    this.alphaOutput.uniforms.tBase.value = this.alphaCapture.renderTarget.texture;
    this.alphaOutput.enabled = false; this.composer.addPass(this.alphaOutput);
    this.resizeObserver = new ResizeObserver(() => this.resize()); this.resizeObserver.observe(host); this.resize();
    this.characterId = characters.some(c => c.id === initialCharacter) ? initialCharacter : defaultCharacter.id;
    this.ready = this.loadDefault();
  }

  private async loadDefault() {
    const character = characters.find(c => c.id === this.characterId)!;
    try {
      const [gltf, library] = await Promise.all([
        new GLTFLoader().loadAsync(`./models/${character.file ?? `${character.id}.glb`}`),
        loadMotionLibrary(),
      ]);
      this.danceSources = library;
      this.applyCharacter(gltf.scene, gltf.animations, true);
    }
    catch (error) { this.modelError = 'Character could not load. Import a rigged GLB to continue.'; throw error; }
  }

  async loadCharacter(id: string) {
    const character = characters.find(c => c.id === id);
    if (!character) throw new Error('Unknown character.');
    const version = ++this.selectionVersion;
    await this.ready;
    const gltf = await new GLTFLoader().loadAsync(`./models/${character.file ?? `${id}.glb`}`);
    if (version !== this.selectionVersion) { this.disposeObject(gltf.scene); return false; }
    try { this.applyCharacter(gltf.scene, gltf.animations, true); this.characterId = id; return true; }
    catch (error) { this.disposeObject(gltf.scene); throw error; }
  }

  private applyCharacter(model: THREE.Object3D, clips: THREE.AnimationClip[], requireShared = false) {
    // Validate and retarget BEFORE releasing the currently visible performer.
    let skinned = 0;
    model.traverse(o => { if (o instanceof THREE.SkinnedMesh) skinned++; if (/weapons/i.test(o.name)) o.visible = false; });
    const target = captureRig(model);
    if (!skinned || target.size < 3) throw new Error('This is a static mesh. It needs a weighted skeleton before it can dance.');
    let mapped: THREE.AnimationClip[] = [];
    try { mapped = this.danceSources.map(({ clip, rig }) => retarget(clip, rig, target)); }
    catch (error) { if (requireShared) throw error; }
    const originals = clips.filter(c => c.duration > 0 && !/t.?pose/i.test(c.name));
    if (!mapped.length && !originals.length) throw new Error('The rig does not match the dance library and has no embedded animation.');
    this.nativeCharacterMotion = !mapped.length;
    this.setModel(model, mapped.length ? mapped : originals);
    this.motionSource = mapped.length ? 'Shared mocap' : 'Original animation';
    if (mapped.length && originals.length) {
      const idle = (originals.find(c => /idle|breath/i.test(c.name)) ?? originals[0]).clone(); idle.name = 'Rest motion';
      this.idleAction = this.mixer!.clipAction(idle).play(); this.idleAction.setEffectiveWeight(0);
      this.director?.setIdle(idle);
    }
  }

  private setModel(model: THREE.Object3D, clips: THREE.AnimationClip[], stylize = false) {
    const dance = clips.find(c => !/pose|idle/i.test(c.name)) || clips[0];
    if (!dance) throw new Error('This model has no animation. Use a rigged GLB/FBX containing a dance clip.');
    this.mixer?.stopAllAction();
    if (this.model) { this.mixer?.uncacheRoot(this.model); this.performer.remove(this.model); this.disposeObject(this.model); }
    this.model = model; this.head = undefined; this.idleAction = undefined; this.feet = []; this.jointBase.clear(); this.performer.position.y = 0; this.performer.rotation.set(0, 0, 0); model.updateMatrixWorld(true);
    this.handTrails.forEach(trail => trail.samples = []); this.lastTrailTime = -1;
    this.dress(model, stylize);
    model.traverse(object => { if (/head$/i.test(object.name)) this.head = object; });
    this.performer.add(model); this.performer.updateMatrixWorld(true); this.mixer = new THREE.AnimationMixer(model);
    this.rig = captureRig(model);
    this.feet = ['leftfoot', 'rightfoot', 'lefttoebase', 'righttoebase'].flatMap(key => this.rig.has(key) ? [this.rig.get(key)!.node] : []);
    this.footClearance = this.feet.length ? Math.min(...this.feet.map(foot => foot.getWorldPosition(new THREE.Vector3()).y)) : 0;
    this.installClips(clips); this.modelError = '';
  }

  /** Normalize height and grounding, then prepare materials for this renderer. */
  private dress(model: THREE.Object3D, stylize = false) {
    const box = new THREE.Box3().setFromObject(model), size = box.getSize(new THREE.Vector3()), center = box.getCenter(new THREE.Vector3());
    const scale = 2.5 / Math.max(size.y, .001); model.scale.multiplyScalar(scale); model.position.set(-center.x * scale, -box.min.y * scale, -center.z * scale);
    model.traverse(object => {
      if (object instanceof THREE.Mesh) {
        object.frustumCulled = false;
        object.castShadow = true; object.receiveShadow = true;
        const materials = Array.isArray(object.material) ? object.material : [object.material];
        for (const material of materials) if (material instanceof THREE.MeshStandardMaterial) {
          if (!material.userData.afterglow_pbr) { material.roughness = .52; material.metalness = .15; }
          material.envMapIntensity = .8;
          if (Array.isArray(material.userData.afterglow_tint)) material.color.fromArray(material.userData.afterglow_tint);
          // A transparent cornea/tear layer must not write an opaque depth
          // silhouette or cast a solid shadow over the iris underneath it.
          if (material.userData.afterglow_surface === 'eye-shell') {
            material.depthWrite = false; material.side = THREE.FrontSide;
            material.envMapIntensity = .35; object.castShadow = false; object.receiveShadow = false;
          }
          // Filter texture detail at grazing angles, including the tiny hands,
          // hair cards and fabric seen in a desktop overlay.
          for (const value of Object.values(material)) if (value instanceof THREE.Texture) {
            value.anisotropy = this.renderer.capabilities.getMaxAnisotropy(); value.needsUpdate = true;
          }
          // Alpha-to-coverage squares alpha when the transparent multisample
          // target resolves. Supersampling filters cutout edges without that loss.
          if (material.alphaTest > 0) material.alphaToCoverage = false;
          if (material.userData.afterglow_surface === 'hair') {
            material.envMapIntensity = .45; object.receiveShadow = false;
          }
          if (stylize) {
            material.onBeforeCompile = shader => {
              shader.fragmentShader = shader.fragmentShader.replace('#include <map_fragment>', `#include <map_fragment>
                float neonMask=step(diffuseColor.r*1.6,diffuseColor.b)*step(.13,diffuseColor.b);
                float suitMask=step(diffuseColor.b*1.9,diffuseColor.g)*step(.19,diffuseColor.g)*step(diffuseColor.r*.5,diffuseColor.g);
                diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.075,.026,.13)*(.4+diffuseColor.r),suitMask);`);
              shader.fragmentShader = shader.fragmentShader.replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\ntotalEmissiveRadiance += vec3(.13,.8,1.2)*neonMask*.7;');
            };
          }
          if (!this.litMaterials.has(material)) {
            this.litMaterials.add(material);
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
          }
        }
      }
    });
  }

  /** Keep vertical footwork but remove horizontal root travel from mocap. */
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
    this.mixer.stopAllAction(); for (const action of [...this.actions, ...this.wrapActions]) this.mixer.uncacheClip(action.getClip()); this.actions = []; this.wrapActions = [];
    for (const bone of this.rig.values()) { bone.node.quaternion.copy(bone.rotation); bone.node.position.copy(bone.position); }
    this.performer.position.set(0, 0, 0); this.performer.rotation.set(0, 0, 0); this.performer.updateMatrixWorld(true);
    for (const source of clips) {
      const clip = this.anchorRoot(source, this.model);
      const totalFrames = Math.floor(clip.duration * 30), pieces = clips.length === 1 && clip.duration > 8 ? 4 : 1;
      for (let i = 0; i < pieces; i++) {
        const part = pieces > 1 ? THREE.AnimationUtils.subclip(clip, `Phrase ${i + 1}`, Math.floor(i * totalFrames / pieces), Math.floor((i + 1) * totalFrames / pieces), 30) : clip;
        if (part.duration <= 0) continue;
        const action = this.mixer.clipAction(part); action.play(); action.setEffectiveWeight(0); this.actions.push(action);
        const wrap = part.clone(); wrap.name = `${part.name} / seam`; const wrapAction = this.mixer.clipAction(wrap).play(); wrapAction.setEffectiveWeight(0); this.wrapActions.push(wrapAction);
      }
    }
    const installed = this.actions.map(a => a.getClip());
    this.director = new Choreographer(this.performer, this.rig, installed, this.customLibrary || this.nativeCharacterMotion ? [] : motionCatalog);
    if (this.idleAction) this.director.setIdle(this.idleAction.getClip());
    this.planChoreography(this.analysis);
  }

  private directorOptions() { return { style: this.settings.danceStyle, complexity: this.settings.complexity, fluidity: this.settings.fluidity, pace: this.settings.dancePace, jointSync: this.settings.jointSync }; }
  planChoreography(data?: any) {
    this.analysis = data; this.spectacle.setAnalysis(data);
    const sequence = this.director?.plan(data, this.directorOptions()) ?? [];
    for (const backup of this.backups) backup.adopted = undefined;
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
    for (const backup of this.backups) { this.backupLayer.remove(backup.stand); this.disposeObject(backup.model); }
    this.backups = [];
    const character = characters.find(c => c.id === id);
    if (!character) { this.backupStatus.state = 'off'; this.backupStatus.name = ''; return; }
    this.backupStatus.state = 'loading'; this.backupStatus.name = character.name;
    const loaded: THREE.Object3D[] = [];
    try {
      const url = `./models/${character.file ?? `${character.id}.glb`}`;
      for (const _ of backupMarks) {
        loaded.push((await new GLTFLoader().loadAsync(url)).scene);
        if (version !== this.backupVersion) throw new Error('superseded');
      }
      const built = loaded.map((model, slot) => this.buildBackup(model, slot));
      this.backups = built; this.backupStatus.state = 'ready';
    } catch (error) {
      loaded.forEach(model => this.disposeObject(model));
      if (version === this.backupVersion) { this.backupStatus.state = 'error'; console.error(error); }
    }
  }

  private buildBackup(model: THREE.Object3D, slot: number): Backup {
    let skinned = 0;
    model.traverse(o => { if (o instanceof THREE.SkinnedMesh) skinned++; if (/weapons/i.test(o.name)) o.visible = false; });
    const target = captureRig(model);
    if (!skinned || target.size < 3) throw new Error('Backup dancers need a weighted skeleton.');
    const mapped = this.danceSources.map(({ clip, rig }) => retarget(clip, rig, target));
    // Build at the origin: contact anchors are measured in world space, the
    // same way as the lead's, and the formation offset is applied afterwards.
    const stand = new THREE.Group(), performer = new THREE.Group();
    stand.add(performer); stand.visible = false; model.updateMatrixWorld(true);
    this.dress(model); performer.add(model); performer.updateMatrixWorld(true);
    const clips = mapped.map(clip => this.anchorRoot(clip, model));
    const rig = captureRig(model);
    const director = new Choreographer(performer, rig, clips, this.customLibrary ? [] : motionCatalog);
    director.publishes = false;
    this.backupLayer.add(stand);
    return { slot, stand, performer, model, rig, director };
  }

  private updateBackups(time: number) {
    this.syncBackups();
    const data = this.analysis, lead = this.director;
    const impacts = data?.cues?.filter((cue: any) => cue.type === 'impact') ?? [];
    const drop = impacts[backupEntranceDrop - 1];
    this.backupStatus.drops = impacts.length; this.backupStatus.entrance = drop?.time; this.backupStatus.visible = 0;
    const cue = data && drop ? ensembleCue(time, data.duration, drop.time, 60 / data.bpm) : { together: 0, finale: 0, progress: 0 };
    this.backupStatus.together = 0; this.backupStatus.finale = 0;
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
      else { const gltf = await new GLTFLoader().loadAsync(url); model = gltf.scene; clips = gltf.animations; }
      if (version !== this.selectionVersion) return false;
      this.applyCharacter(model, clips); this.characterId = ''; return true;
    } finally { URL.revokeObjectURL(url); if (model && model !== this.model) this.disposeObject(model); }
  }

  async importDance(file: File) {
    if (!this.model) throw new Error('Load a character first.');
    const url = URL.createObjectURL(file);
    let source: THREE.Object3D | undefined;
    try {
      let clips: THREE.AnimationClip[];
      if (/\.fbx$/i.test(file.name)) { const fbx = await new FBXLoader().loadAsync(url); source = fbx; clips = fbx.animations; }
      else { const gltf = await new GLTFLoader().loadAsync(url); source = gltf.scene; clips = gltf.animations; }
      const sourceRig = captureRig(source);
      const mapped = clips.filter(c => !/tpose/i.test(c.name)).map(c => retarget(c, sourceRig, this.rig));
      if (!mapped.length) throw new Error('No compatible dance rig found. Use a Mixamo animation with matching bone names.');
      this.customLibrary = true; this.libraryVersion++; this.installClips(mapped);
      this.danceSources = clips.filter(c => !/tpose/i.test(c.name)).map(clip => ({ clip, rig: sourceRig }));
      this.motionSource = 'Imported mocap';
      return mapped.length;
    } finally { URL.revokeObjectURL(url); if (source) this.disposeObject(source); }
  }

  private fadeColors() { this.colorTransition = { from: [this.colorA, this.colorB, this.colorC].map(color => color.toArray()), start: performance.now() }; }
  setPalette(name: Palette) { this.fadeColors(); this.settings.palette = name; this.paletteBases = palettes[name].map(color => new THREE.Color(color).toArray()); }
  setColorMode(mode: string) { this.fadeColors(); this.settings.colorMode = mode; }
  setColorPace(pace: number) { this.fadeColors(); this.settings.colorPace = pace; }
  setOverlay(enabled: boolean) {
    this.overlayMode = enabled;
    this.renderer.setClearColor(enabled ? 0x000000 : 0x05060e, enabled ? 0 : 1);
    this.scene.fog = enabled ? null : this.studioFog;
    this.alphaCapture.enabled = enabled; this.alphaOutput.enabled = enabled;
    this.resize();
  }

  resize() {
    const width = this.host.clientWidth, height = this.host.clientHeight; if (!width || !height) return;
    const ultra = this.settings.quality === 'ultra', balanced = this.settings.quality === 'balanced';
    // Real supersampling even on a 100% scale monitor. Bound allocations when
    // resizing across very large displays instead of silently exhausting VRAM.
    const requested = balanced ? 1 : ultra ? Math.max(2, devicePixelRatio) : Math.max(1.5, devicePixelRatio);
    const limit = this.renderer.capabilities.maxTextureSize;
    this.renderer.setPixelRatio(Math.min(requested, 3, Math.sqrt(16_000_000 / (width * height)), limit / width, limit / height));
    const gl = this.renderer.getContext() as WebGL2RenderingContext;
    const supported = gl.getInternalformatParameter(gl.RENDERBUFFER, gl.RGBA16F, gl.SAMPLES) as Int32Array;
    const samples = Math.min(balanced ? 0 : 4, this.renderer.capabilities.maxSamples, Math.max(0, ...supported));
    for (const target of [this.composer.renderTarget1, this.composer.renderTarget2]) {
      if (target.samples !== samples) { target.dispose(); target.samples = samples; }
    }
    this.renderer.shadowMap.enabled = !balanced;
    const shadowSize = ultra ? 4096 : 2048;
    if (this.key.shadow.mapSize.x !== shadowSize) { this.key.shadow.map?.dispose(); this.key.shadow.map = null; this.key.shadow.mapSize.setScalar(shadowSize); }
    this.renderer.setSize(width, height); this.composer.setPixelRatio(this.renderer.getPixelRatio()); this.composer.setSize(width, height);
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

  render(time: number, frame?: Frame) {
    const motion = this.settings.motion, intensity = this.settings.intensity;
    const t = time * motion, e = (frame?.energy ?? .25) * intensity, bass = (frame?.bass ?? .2) * intensity, beat = (frame?.beat ?? 0) * intensity, anticipation = frame?.anticipation ?? 0, impact = (frame?.impact ?? 0) * intensity;
    let colors = sampleColors(this.paletteBases, frame?.beatPosition ?? time * 110 / 60, this.settings.colorMode, motion < .5, this.settings.colorPace);
    if (this.colorTransition) {
      const progress = (performance.now() - this.colorTransition.start) / 3200;
      colors = mixColors(this.colorTransition.from, colors, silkEase(progress));
      if (progress >= 1) this.colorTransition = undefined;
    }
    [this.colorA, this.colorB, this.colorC].forEach((color, i) => color.fromArray(colors[i]));
    this.performer.visible = this.settings.layers.dancer; this.portal.visible = this.settings.layers.portal; this.geometryLayer.visible = this.settings.layers.geometry; this.atmosphere.visible = this.settings.layers.atmosphere; this.foreground.visible = this.settings.layers.foreground;
    this.backdrop.visible = !this.overlayMode;
    this.stageSurface.forEach(mesh => { mesh.visible = !this.overlayMode; });
    const performerOnly = this.overlayMode && this.overlayPerformerOnly;
    this.handTrailLayer.visible = this.settings.layers.dancer && (this.overlayMode ? this.overlayHandTrails : this.settings.layers.foreground);
    if (performerOnly) { this.portal.visible = false; this.geometryLayer.visible = false; this.atmosphere.visible = false; this.foreground.visible = false; }
    if (this.director) {
      this.updateHair(time, frame);
      this.danceState = this.director.state;
    }
    this.updateBackups(time);
    const tension = this.danceState.tension, release = this.danceState.release;
    const effectTime = Math.max(0, time - (this.overlayMode ? this.overlayEffectDelayBeats * 60 / (this.analysis?.bpm || 120) : 0));
    const show = this.spectacle.update(effectTime, frame, this.settings, this.renderer.getPixelRatio());
    const background = (this.backdrop.material as THREE.ShaderMaterial).uniforms;
    background.uAspect.value = this.camera.aspect;
    background.uWorld.value = show.world; background.uPrevious.value = show.previous; background.uMix.value = show.mix; background.uTension.value = tension;
    const worldWeight = (id: number) => (show.previous === id ? 1 - show.mix : 0) + (show.world === id ? show.mix : 0);
    const portalPresence = 1 - worldWeight(1) * .92 - worldWeight(3) * .88 - worldWeight(5) * .70;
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
    this.rim.color.copy(this.colorB); this.rim.intensity = (5 + bass * 5 + release * 9 + pop * 16 + building * 4) * (1 - gap * .6);
    this.key.color.set(cleanLighting ? 0xfff8ee : 0xfff3f9);
    this.key.intensity = cleanLighting ? 2.1 : (1.8 - tension * .15 + release * .35) * (1 - gap * .45);
    this.renderer.toneMappingExposure = cleanLighting ? 1.05 : 1.05 + impact * .22 * motion - gap * .18;
    const lift = THREE.MathUtils.clamp(Number.isFinite(this.settings.modelLighting) ? this.settings.modelLighting - 1 : 0, 0, 1);
    this.modelLift.value = lift;
    this.fill.color.set(cleanLighting ? 0xffffff : 0xe4ecff); this.fill.intensity = cleanLighting ? .65 : .55;
    for (let i = 0; i < this.rings.length; i++) {
      const ring = this.rings[i]; const material = ring.material as THREE.MeshBasicMaterial;
      material.color.copy(i % 3 === 0 ? this.colorC : i % 2 ? this.colorB : this.colorA).multiplyScalar((.65 + e * .6 + impact + release * .4) * (1 - tension * .25));
      material.opacity = portalPresence;
      ring.rotation.x = Math.sin(t * .12 + i * .6) * (.10 + worldWeight(5) * .55); ring.rotation.y = Math.cos(t * .13 + i) * (.08 + worldWeight(4) * .25);
      ring.scale.setScalar(1 + beat * .022 - tension * .10 + release * .18 + impact * .08);
    }
    this.rails.forEach((rail, i) => { rail.rotation.z = t * (.025 + i * .008) * (i % 2 ? -1 : 1); const mat = rail.material as THREE.LineBasicMaterial; mat.color.copy(i % 2 ? this.colorC : this.colorB); mat.opacity = .65 * portalPresence; });
    for (let i = 0; i < 192; i++) {
      const angle = i / 192 * Math.PI * 2 + t * .015;
      const band = frame?.bands ? frame.bands[Math.floor((i % 96) / 96 * frame.bands.length)] * intensity : .2;
      const length = .035 + band * (.12 + seed(i) * .55) + beat * .12;
      this.dummy.position.set(Math.cos(angle) * (2.12 + length / 2), Math.sin(angle) * (2.12 + length / 2), .06);
      const cathedral = worldWeight(3), curtain = worldWeight(1), structure = cathedral + curtain;
      this.dummy.position.x = THREE.MathUtils.lerp(this.dummy.position.x, (i / 191 - .5) * 16, structure);
      this.dummy.position.y = THREE.MathUtils.lerp(this.dummy.position.y, cathedral * (length * 2 - 1.3) + curtain * (2 + Math.sin(i * .08 + t * .1)), structure);
      this.dummy.position.z = THREE.MathUtils.lerp(.06, -4, structure);
      this.dummy.rotation.set(0, 0, (angle - Math.PI / 2) * (1 - structure)); this.dummy.scale.set(1, length * (1 + structure * 7), 1); this.dummy.updateMatrix(); this.bars.setMatrixAt(i, this.dummy.matrix);
    }
    this.bars.instanceMatrix.needsUpdate = true; (this.bars.material as THREE.MeshBasicMaterial).color.copy(this.colorA).multiplyScalar(1.3);
    for (let i = 0; i < 72; i++) {
      const angle = seed(i + 30) * Math.PI * 2 + t * .035 * (i % 2 ? 1 : -1), r = 3.3 + seed(i + 100) * 6;
      this.dummy.position.set(Math.cos(angle) * r, Math.sin(angle) * r * .7 + 1.5, -2 - seed(i + 200) * 9);
      const garden = worldWeight(5), cathedral = worldWeight(3);
      this.dummy.position.x = THREE.MathUtils.lerp(this.dummy.position.x, (i % 9 - 4) * 1.5, garden);
      this.dummy.position.y = THREE.MathUtils.lerp(this.dummy.position.y, Math.floor(i / 9) * 1.1 - 2.5 + Math.sin(t * .3 + i) * .35, garden);
      this.dummy.position.x = THREE.MathUtils.lerp(this.dummy.position.x, (i % 2 ? 1 : -1) * (3 + seed(i) * 2), cathedral);
      this.dummy.rotation.set(t * .12 + i, t * .1, angle); this.dummy.scale.setScalar((.4 + seed(i) * 2) * (1 + beat * .3)); this.dummy.updateMatrix(); this.crystals.setMatrixAt(i, this.dummy.matrix);
    }
    this.crystals.instanceMatrix.needsUpdate = true;
    for (let i = 0; i < this.shockwaves.length; i++) {
      const ring = this.shockwaves[i], material = ring.material as THREE.MeshBasicMaterial;
      material.color.copy(i % 2 ? this.colorB : this.colorC);
      const lastImpact = this.analysis?.cues.findLast((cue: any) => cue.type === 'impact' && cue.time <= effectTime);
      const age = lastImpact ? effectTime - lastImpact.time - (i - 1) * .12 : -1;
      material.opacity = (i === 0 ? tension * .45 : age >= 0 && age < 2.2 ? Math.pow(1 - age / 2.2, 2) * .7 * intensity : 0) * this.settings.effects * motion;
      ring.scale.setScalar(i === 0 ? 3.5 - tension * 2 * motion : .4 + Math.max(0, age) * (3 + i * .35) * motion);
      ring.rotation.z = i * .18 + time * .04; if (i > 0) ring.position.z = -.7 - i * .25 + Math.max(0, age) * .8;
    }
    this.stageRings.forEach((ring, i) => { ring.scale.setScalar(1 + release * .15 + beat * .025); const mat = ring.material as THREE.MeshBasicMaterial; mat.color.copy(i % 2 ? this.colorA : this.colorC); mat.opacity = (.3 + release * .4 + Math.sin(t * 1.5 - i) * .08) * (.4 + portalPresence * .6); });
    const crystalMaterial = this.crystals.material as THREE.MeshStandardMaterial; crystalMaterial.color.copy(this.colorA); crystalMaterial.emissive.copy(this.colorB);
    crystalMaterial.emissiveIntensity = .35 + e * .25;
    for (const mesh of [this.backdrop, ...this.ribbons, this.particles]) { const uniforms = (mesh.material as THREE.ShaderMaterial).uniforms; uniforms.uTime.value = t; uniforms.uEnergy.value = e * (1 + release * .55); if (uniforms.uImpact) uniforms.uImpact.value = Math.max(impact, release * .55); }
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
    const softExplosions = this.overlayMode && this.overlaySoftExplosions && !performerOnly;
    this.particles.visible = !softExplosions;
    if (softExplosions) {
      this.portal.visible = false; this.geometryLayer.visible = false; this.atmosphere.visible = false; this.halo.visible = false;
      this.spectacle.comets.visible = false;
      this.shockwaves.forEach(ring => { ring.visible = false; });
      const sparks = (this.spectacle.sparks.material as THREE.ShaderMaterial).uniforms;
      sparks.uPower.value *= .28; sparks.uMotion.value *= .35; sparks.uPixel.value *= .8;
    } else this.shockwaves.forEach(ring => { ring.visible = true; });
    // Effects never change the camera: the container controls dancer size,
    // regardless of which effects preset is selected or which cue is playing.
    this.bloom.strength = this.settings.bloom * (.7 + e * .25 + impact * .25 + release * .18 + building * .2 + pop * .35) * (1 - gap * .5); this.bloom.radius = .5;
    if (softExplosions) this.bloom.strength *= .45;
    this.bloom.enabled = !performerOnly;
    this.alphaOutput.uniforms.uClean.value = performerOnly;
    this.alphaOutput.uniforms.toneMappingExposure.value = this.renderer.toneMappingExposure;
    this.renderer.info.reset(); this.composer.render(); this.drawCalls = this.renderer.info.render.calls;
    this.frames++; const now = performance.now(); if (now - this.lastFps > 700) { this.fps = Math.round(this.frames * 1000 / (now - this.lastFps)); this.frames = 0; this.lastFps = now; }
  }
  previousMove?: number;

  private updateHair(time: number, frame?: Frame) {
    if (!this.director) return;
    const hair = [...this.rig.values()].filter(b => /^Hair_\d+_\d$/.test(b.node.name));
    const options = this.directorOptions();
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
      const [, sectorText, segmentText] = bone.node.name.split('_'), segment = Number(segmentText), sector = Number(sectorText);
      const delayed = history[segment], drift = delayed.position.clone().sub(position).applyQuaternion(inverse).clampLength(0, .25);
      const lag = current.clone().invert().multiply(delayed.rotation);
      if (lag.w < 0) lag.set(-lag.x, -lag.y, -lag.z, -lag.w);
      const angle = 2 * Math.acos(THREE.MathUtils.clamp(lag.w, -1, 1));
      const axis = new THREE.Vector3(lag.x, lag.y, lag.z).normalize();
      const follow = new THREE.Quaternion().setFromAxisAngle(axis.lengthSq() ? axis : new THREE.Vector3(1, 0, 0), Math.min(.16, angle * .32));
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
      const hand = this.rig.get(i ? 'righthand' : 'lefthand')?.node;
      trail.line.visible = !!hand && this.settings.layers.dancer && energy > .1;
      if (!hand) return;
      if (reset) trail.samples = [];
      if (time !== this.lastTrailTime) trail.samples.push({ time, point: hand.getWorldPosition(new THREE.Vector3()) });
      trail.samples = trail.samples.filter(sample => time - sample.time < .48);
      const positions = trail.line.geometry.getAttribute('position') as THREE.BufferAttribute;
      const points = trail.samples.map(sample => sample.point);
      const curve = points.length > 1 ? new THREE.CatmullRomCurve3(points, false, 'centripetal') : undefined;
      for (let j = 0; j < positions.count; j++) { const point = curve ? curve.getPoint(j / (positions.count - 1)) : points[0] ?? hand.getWorldPosition(new THREE.Vector3()); positions.setXYZ(j, point.x, point.y, point.z); }
      positions.needsUpdate = true;
      const material = trail.line.material as THREE.LineBasicMaterial;
      // Normal coverage keeps isolated trails visible through the clean alpha
      // pass without turning bloom or colored character lighting back on.
      material.blending = this.overlayMode ? THREE.NormalBlending : THREE.AdditiveBlending;
      material.color.copy(i ? this.colorB : this.colorC); material.opacity = (.15 + energy * .45 + release * .2) * this.settings.intensity;
    });
    this.lastTrailTime = time;
  }

  private disposeObject(object: THREE.Object3D) {
    object.traverse(o => { if (o instanceof THREE.Mesh) { o.geometry.dispose(); for (const m of Array.isArray(o.material) ? o.material : [o.material]) { for (const value of Object.values(m)) if (value instanceof THREE.Texture) value.dispose(); m.dispose(); } } });
  }
}
