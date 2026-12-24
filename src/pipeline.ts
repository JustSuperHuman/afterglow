import * as THREE from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';

/**
 * How a frame is put together.
 *
 * Only the dancers need supersampling: hair, webbing and fingers shimmer
 * without it. They fill a small part of the picture, so they get a target of
 * their own that covers just them ("hero"), at twice the screen's resolution
 * with MSAA. Everything around them is drawn once at screen resolution
 * ("world"). One last pass joins the two, adds the glow, tone-maps, applies
 * the screen finish and writes the transparent window's coverage.
 *
 *   mirror   what the floor reflects, small
 *   world    backdrop, scenery, floor           -> then the air in front of it
 *   hero     world behind + dancers + the air in front of them
 *   glow     bright parts, six sizes down and back up; light shafts beside it
 *   final    everything, straight to the window
 */

export type Quality = 'auto' | 'ultra' | 'high' | 'balanced' | string;
export type Scenes = { back: THREE.Scene; dancers: THREE.Scene; front: THREE.Scene };
export type FrameOptions = {
  camera: THREE.PerspectiveCamera; scenes: Scenes;
  /** Where the dancers are, in CSS pixels. */
  region: { x: number; y: number; width: number; height: number } | undefined;
  overlay: boolean; clean: boolean; mirror: boolean;
  bloom: number; exposure: number; shafts: number;
  /** Where the light shafts come from, in screen UV. */
  source: THREE.Vector2;
  /** Runs before each pass: `pixels` is that pass's size of one world unit, one unit away. */
  pass: (name: 'mirror' | 'world' | 'hero' | 'air', pixels: number, camera: THREE.Camera) => void;
};

const target = (options: THREE.RenderTargetOptions = {}, packed = false) => {
  // Nothing reads a merged depth or stencil, and on Windows merging the stencil alone costs 10 ms a pass.
  const made = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, format: THREE.RGBAFormat, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false, stencilBuffer: false, resolveDepthBuffer: false, resolveStencilBuffer: false, generateMipmaps: false, ...options });
  // Glow needs no coverage: 4 bytes a pixel instead of 8.
  if (packed) { made.texture.format = THREE.RGBFormat; made.texture.type = THREE.UnsignedInt101111Type; }
  return made;
};
/** Light adds to what is behind it and hides nothing: over a desktop its own brightness decides how much shows. */
export const lightOnly = (root: THREE.Object3D) => root.traverse(object => {
  const material = (object as THREE.Mesh).material as THREE.Material | undefined; if (!material || Array.isArray(material) || material.blending !== THREE.AdditiveBlending) return;
  material.blending = THREE.CustomBlending; material.blendSrc = material.premultipliedAlpha ? THREE.OneFactor : THREE.SrcAlphaFactor; material.blendDst = THREE.OneFactor; material.blendSrcAlpha = THREE.ZeroFactor; material.blendDstAlpha = THREE.OneFactor;
});
export const packedTarget = () => target({}, true);
export const colorTarget = (options?: THREE.RenderTargetOptions) => target(options);
const vertex = 'varying vec2 vUv;void main(){vUv=uv;gl_Position=vec4(position.xy,0.,1.);}';
const pass = (fragmentShader: string, uniforms: Record<string, THREE.IUniform>, extra: THREE.ShaderMaterialParameters = {}) => new FullScreenQuad(new THREE.ShaderMaterial({ vertexShader: vertex, fragmentShader, uniforms, depthTest: false, depthWrite: false, toneMapped: false, ...extra }));
const uniformsOf = (quad: FullScreenQuad) => (quad.material as THREE.ShaderMaterial).uniforms;

/** World and hero as one picture; the seam between them is feathered. */
const joined = `uniform sampler2D tWorld,tHero;uniform vec4 uRegion;uniform vec2 uHeroUse,uFeather;uniform float uHasHero;
  vec4 scene(vec2 uv){
    vec4 w=texture2D(tWorld,uv);if(uHasHero<.5)return w;
    vec2 h=(uv-uRegion.xy)/uRegion.zw;vec2 e=min(h,1.-h)/uFeather;float m=clamp(min(e.x,e.y),0.,1.);
    if(m<=0.)return w;return mix(w,texture2D(tHero,h*uHeroUse),m);}`;

export class Pipeline {
  readonly world = target({ depthBuffer: true, stencilBuffer: true, samples: 4 });
  readonly hero = target({ depthBuffer: true, samples: 4 });
  readonly mirror = target({ depthBuffer: true, samples: 4 });
  private glow = Array.from({ length: 6 }, () => packedTarget());
  private rise = Array.from({ length: 5 }, () => packedTarget());
  private rays = [packedTarget(), packedTarget()];
  /** Screen finish, shared with the final pass (retro.mjs `finishState`). */
  readonly finish: Record<string, THREE.IUniform> = Object.fromEntries(['uScan', 'uGrain', 'uAberration', 'uTrack', 'uTrackY', 'uRoll', 'uRollStrength', 'uTime', 'uVignette'].map(name => [name, { value: 0 }]).concat([['uLines', { value: 240 }]]));
  /** A drop's shockwave bends the picture: centre (xy), radius and strength. */
  readonly shock = { value: new THREE.Vector4(.5, .5, 0, 0) };
  /** Device pixels of the window, of the world, and of one dancer pixel. */
  size = new THREE.Vector2(4, 4); worldRatio = 1; heroRatio = 2; samples = 4;
  private css = new THREE.Vector2(4, 4); private device = 1; private requested = 2; private budget = 9e6;
  private capacity = new THREE.Vector2(0, 0); private held = new THREE.Vector4();
  private heroCamera = new THREE.PerspectiveCamera(); private mirrorCamera = new THREE.PerspectiveCamera(); private crop = new THREE.Matrix4();
  private allocations = 0;
  /** Turns a pixel of the reflection back into the direction it looks along. */
  readonly belowRays = new THREE.Matrix4();
  private shared = { tWorld: { value: this.world.texture }, tHero: { value: this.hero.texture }, uRegion: { value: new THREE.Vector4(0, 0, 1, 1) }, uHeroUse: { value: new THREE.Vector2(1, 1) }, uFeather: { value: new THREE.Vector2(.05, .05) }, uHasHero: { value: 0 } };
  private behind = pass('uniform sampler2D tWorld;uniform vec4 uRegion;varying vec2 vUv;void main(){gl_FragColor=texture2D(tWorld,uRegion.xy+vUv*uRegion.zw);}', this.shared);
  // Four averaged taps, each weighted against single hot pixels, so glints glow without flickering.
  private bright = pass(`${joined}uniform vec2 uTexel;uniform float uKnee;varying vec2 vUv;
    vec3 lit(vec2 uv){vec3 c=clamp(scene(uv).rgb,0.,24.);float l=max(c.r,max(c.g,c.b)),over=max(0.,l-uKnee),soft=clamp(l-uKnee+.35,0.,.7);return c*max(over,soft*soft/1.4)/max(l,1e-4);}
    void main(){vec3 sum=vec3(0.);float total=0.;for(int i=0;i<4;i++){vec2 o=vec2(i<2?-1.:1.,(i==0||i==2)?-1.:1.);vec3 c=lit(vUv+o*uTexel*.5);float w=1./(1.+max(c.r,max(c.g,c.b)));sum+=c*w;total+=w;}gl_FragColor=vec4(sum/total,1.);}`,
  { ...this.shared, uTexel: { value: new THREE.Vector2() }, uKnee: { value: .82 } });
  private down = pass(`uniform sampler2D tMap;uniform vec2 uTexel;varying vec2 vUv;
    void main(){vec2 t=uTexel;vec3 a=texture2D(tMap,vUv).rgb*.125;
      a+=(texture2D(tMap,vUv+t*vec2(-1.,-1.)).rgb+texture2D(tMap,vUv+t*vec2(1.,-1.)).rgb+texture2D(tMap,vUv+t*vec2(-1.,1.)).rgb+texture2D(tMap,vUv+t).rgb)*.125;
      a+=(texture2D(tMap,vUv+t*vec2(-2.,0.)).rgb+texture2D(tMap,vUv+t*vec2(2.,0.)).rgb+texture2D(tMap,vUv+t*vec2(0.,-2.)).rgb+texture2D(tMap,vUv+t*vec2(0.,2.)).rgb)*.0625;
      a+=(texture2D(tMap,vUv+t*vec2(-2.,-2.)).rgb+texture2D(tMap,vUv+t*vec2(2.,-2.)).rgb+texture2D(tMap,vUv+t*vec2(-2.,2.)).rgb+texture2D(tMap,vUv+t*2.).rgb)*.03125;
      gl_FragColor=vec4(a,1.);}`, { tMap: { value: null }, uTexel: { value: new THREE.Vector2() } });
  private up = pass(`uniform sampler2D tMap,tFine;uniform vec2 uTexel;uniform float uWide;varying vec2 vUv;
    void main(){vec2 t=uTexel;vec3 a=texture2D(tMap,vUv).rgb*.25;
      a+=(texture2D(tMap,vUv+vec2(-t.x,0.)).rgb+texture2D(tMap,vUv+vec2(t.x,0.)).rgb+texture2D(tMap,vUv+vec2(0.,-t.y)).rgb+texture2D(tMap,vUv+vec2(0.,t.y)).rgb)*.125;
      a+=(texture2D(tMap,vUv-t).rgb+texture2D(tMap,vUv+t).rgb+texture2D(tMap,vUv+vec2(-t.x,t.y)).rgb+texture2D(tMap,vUv+vec2(t.x,-t.y)).rgb)*.0625;
      gl_FragColor=vec4(texture2D(tFine,vUv).rgb+a*uWide,1.);}`, { tMap: { value: null }, tFine: { value: null }, uTexel: { value: new THREE.Vector2() }, uWide: { value: .74 } });
  // Two short radial blurs, one along the gaps of the other: 144 samples for the price of 24.
  private radial = pass(`uniform sampler2D tMap;uniform vec2 uSource;uniform float uReach,uAspect;varying vec2 vUv;
    void main(){vec2 d=uSource-vUv;vec3 sum=vec3(0.);float total=0.;for(int i=0;i<12;i++){float f=float(i),w=1.-f/14.;sum+=min(texture2D(tMap,vUv+d*uReach*f/12.).rgb,vec3(6.))*w;total+=w;}
      gl_FragColor=vec4(sum/total,1.);}`, { tMap: { value: null }, uSource: { value: new THREE.Vector2(.5, .5) }, uReach: { value: .7 }, uAspect: { value: 1 } });
  private final = pass(`${joined}
    uniform sampler2D tGlow,tRays;uniform float uGlow,uRays,uOverlay,uClean,uAspect;uniform vec4 uShock;uniform vec2 uSource;
    uniform float uScan,uGrain,uAberration,uTrack,uTrackY,uRoll,uRollStrength,uTime,uLines,uVignette;varying vec2 vUv;
    #include <tonemapping_pars_fragment>
    float hash(vec2 p){return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453);}
    vec4 light(vec2 uv){
      vec4 base=scene(uv);
      if(uClean>.5)return base;
      vec3 rays=uRays>0.?texture2D(tRays,uv).rgb*uRays:vec3(0.);
      return vec4(base.rgb+texture2D(tGlow,uv).rgb*uGlow+rays,base.a);}
    vec3 display(vec3 c){return sRGBTransferOETF(vec4(ACESFilmicToneMapping(c),1.)).rgb;}
    void main(){
      vec2 uv=vUv;
      if(uClean>.5){
        // Tone mapping covered color would light up fine hair against a transparent desktop: resolve coverage first.
        vec4 base=light(uv);vec3 c=display(base.a>.0001?base.rgb/base.a:vec3(0.));gl_FragColor=vec4(c*base.a,base.a);return;}
      vec2 bend=vec2(0.);
      if(uShock.w>0.){vec2 d=(uv-uShock.xy)*vec2(uAspect,1.);float r=length(d),x=(r-uShock.z)*9.;bend=d/max(r,.001)*sin(clamp(x,-1.,1.)*3.14159)*exp(-x*x*1.4)*uShock.w/vec2(uAspect,1.);uv-=bend;}
      // Tape tracking: a narrow band that shears sideways as it passes.
      float band=uTrack>0.?exp(-pow((uv.y-uTrackY)*30.,2.))*uTrack:0.;
      uv.x+=band*(.005+.003*sin(uv.y*380.+uTime*40.));
      vec2 d=uv-.5;float edge=dot(d,d);vec4 base=light(uv);vec3 col=base.rgb;
      // Fringing grows toward the edges and stays near zero over the dancer.
      vec2 off=d*uAberration*(.004+edge*.05)+bend*.35;
      if(uAberration+uShock.w>.0001){col.r=light(uv+off).r;col.b=light(uv-off).b;}
      col=display(col);
      if(uScan+uRollStrength>0.){
        // Scanlines spare the brightest pixels, the way a real phosphor blooms.
        float lum=max(col.r,max(col.g,col.b)),scan=.5+.5*cos(vUv.y*uLines*6.28318);col*=mix(1.,.62+.38*scan,uScan*(1.-lum*.55))*(1.+uScan*.12);
        col*=1.+exp(-pow((fract(vUv.y+uRoll)-.5)*7.,2.))*uRollStrength*.06;}
      if(uGrain+band>0.)col+=(hash(vUv*vec2(1733.,947.)+fract(uTime*7.13))-.5)*(uGrain*.035+band*.12);
      col*=1.-uVignette*edge*1.3;
      // Half a step of ordered noise hides banding in the dark gradients.
      float grain=(fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))))-.5)/255.;
      if(uOverlay>.5){
        // Light that spills over the desktop brings its own coverage, and fades before the window ends.
        col=clamp(col,0.,1.);float cover=clamp(max(base.a,max(col.r,max(col.g,col.b))),0.,1.);
        float rim=1.-smoothstep(.94,1.,max(abs(vUv.x*2.-1.),abs(vUv.y*2.-1.)));gl_FragColor=vec4(col,cover)*rim;return;}
      gl_FragColor=vec4(max(col+grain,0.),1.);
    }`, { ...this.shared, ...this.finish, tGlow: { value: null }, tRays: { value: this.rays[1].texture }, uGlow: { value: .6 }, uRays: { value: 0 }, uOverlay: { value: 0 }, uClean: { value: 0 }, uAspect: { value: 1 }, uShock: this.shock, uSource: { value: new THREE.Vector2(.5, .5) }, toneMappingExposure: { value: 1 } });

  constructor(private renderer: THREE.WebGLRenderer) { for (const quad of [this.behind, this.bright, this.down, this.up, this.radial, this.final]) (quad.material as THREE.ShaderMaterial).blending = THREE.NoBlending; }

  /** `output` is the size the picture leaves at: the screen's own, or larger for a recording. */
  resize(width: number, height: number, quality: Quality, device: number, output = device) {
    // Automatic is the highest quality: it never trades detail for speed on its own.
    const balanced = quality === 'balanced', high = quality === 'high', limit = this.renderer.capabilities.maxTextureSize;
    this.css.set(width, height); this.device = Math.min(output, limit / width, limit / height);
    this.requested = balanced ? 1 : high ? Math.max(1.5, device) : Math.max(2, device);
    this.budget = balanced ? 3e6 : high ? 6e6 : 16e6;
    // Scenery is large, soft shapes: it needs the screen's resolution at most, and less on very large displays.
    this.worldRatio = Math.min(this.device, Math.sqrt((balanced ? 1.3e6 : high ? 3e6 : 8.3e6) * (output > device ? 2 : 1) / (width * height)));
    const gl = this.renderer.getContext() as WebGL2RenderingContext, supported = gl.getInternalformatParameter(gl.RENDERBUFFER, gl.RGBA16F, gl.SAMPLES) as Int32Array, most = Math.min(this.renderer.capabilities.maxSamples, Math.max(0, ...supported));
    this.samples = Math.min(balanced ? 0 : 4, most);
    for (const [buffer, samples] of [[this.world, Math.min(balanced ? 2 : 4, most)], [this.hero, this.samples]] as const) if (buffer.samples !== samples) { buffer.dispose(); buffer.samples = samples; }
    this.renderer.setPixelRatio(this.device); this.renderer.setSize(width, height);
    this.renderer.getDrawingBufferSize(this.size);
    const w = Math.max(4, Math.round(width * this.worldRatio)), h = Math.max(4, Math.round(height * this.worldRatio)); this.world.setSize(w, h);
    this.mirror.setSize(Math.max(4, w * .45 | 0), Math.max(4, h * .45 | 0));
    this.glow.forEach((level, i) => level.setSize(Math.max(2, w >> i + 1), Math.max(2, h >> i + 1))); this.rise.forEach((level, i) => level.setSize(this.glow[i].width, this.glow[i].height));
    for (const ray of this.rays) ray.setSize(this.glow[1].width, this.glow[1].height);
    this.capacity.set(0, 0); this.held.set(0, 0, 0, 0); this.allocations++;
  }
  /** Bytes of graphics memory held by every target, for the diagnostics page. */
  get memory() {
    const plain = [...this.glow, ...this.rise, ...this.rays].reduce((sum, t) => sum + t.width * t.height * 4, 0), many = (t: THREE.WebGLRenderTarget) => t.width * t.height * (8 + 12 * Math.max(1, t.samples));
    return plain + many(this.world) + many(this.hero) + this.mirror.width * this.mirror.height * 12 + this.size.x * this.size.y * 4;
  }
  get allocated() { return this.allocations; }

  /** Snap the dancers' box to whole pixels, and give it a target that rarely has to change size. */
  private frame(region: NonNullable<FrameOptions['region']>) {
    const { css, held, capacity } = this, step = 16, pad = 40;
    const left = Math.max(0, Math.floor((region.x - pad) / step) * step), top = Math.max(0, Math.floor((region.y - pad) / step) * step);
    const right = Math.min(css.x, Math.ceil((region.x + region.width + pad) / step) * step), bottom = Math.min(css.y, Math.ceil((region.y + region.height + pad) / step) * step);
    if (right - left < 8 || bottom - top < 8) return false;
    held.set(left, top, right - left, bottom - top);
    const most = Math.min(this.requested, this.renderer.capabilities.maxTextureSize / Math.max(held.z, held.w));
    // Whole steps with some slack, so the dancers never swim between two sizes.
    const fits = (ratio: number) => held.z * held.w * ratio * ratio <= this.budget; let ratio = most;
    while (ratio > .8 && !fits(ratio * (ratio > this.heroRatio ? 1.08 : 1))) ratio -= .25;
    this.heroRatio = Math.max(.75, ratio);
    const w = Math.ceil(held.z * this.heroRatio), h = Math.ceil(held.w * this.heroRatio);
    if (w > capacity.x || h > capacity.y || w * h < capacity.x * capacity.y * .22) {
      const limit = this.renderer.capabilities.maxTextureSize, room = (n: number, full: number) => Math.min(limit, Math.ceil(Math.min(n * 1.12, Math.max(n, full * this.heroRatio)) / 64) * 64);
      capacity.set(room(w, css.x), room(h, css.y)); this.hero.setSize(capacity.x, capacity.y);
    }
    this.hero.viewport.set(0, 0, w, h); this.hero.scissor.set(0, 0, w, h); this.hero.scissorTest = true;
    this.shared.uRegion.value.set(left / css.x, 1 - bottom / css.y, held.z / css.x, held.w / css.y);
    this.shared.uHeroUse.value.set(w / capacity.x, h / capacity.y); this.shared.uFeather.value.set(20 / held.z, 20 / held.w);
    return true;
  }
  /** The main camera, seeing only the dancers' box. */
  private cropped(camera: THREE.PerspectiveCamera) {
    const r = this.shared.uRegion.value, sx = 1 / r.z, sy = 1 / r.w;
    this.crop.set(sx, 0, 0, (1 - (r.x * 2 + r.z)) * sx, 0, sy, 0, (1 - (r.y * 2 + r.w)) * sy, 0, 0, 1, 0, 0, 0, 0, 1);
    return this.follow(this.heroCamera, camera, this.crop);
  }
  private follow(own: THREE.PerspectiveCamera, camera: THREE.PerspectiveCamera, change?: THREE.Matrix4) {
    own.matrixAutoUpdate = false; own.matrixWorldAutoUpdate = false; own.near = camera.near; own.far = camera.far; own.layers.mask = camera.layers.mask;
    own.matrixWorld.copy(camera.matrixWorld); own.matrixWorldInverse.copy(camera.matrixWorldInverse); own.projectionMatrix.copy(camera.projectionMatrix); if (change) own.projectionMatrix.premultiply(change);
    own.projectionMatrixInverse.copy(own.projectionMatrix).invert(); return own;
  }
  /** The view from under the floor, for its reflections. The picture comes out flipped left to right. */
  private below(camera: THREE.PerspectiveCamera) {
    const own = this.follow(this.mirrorCamera, camera), m = own.matrixWorld.elements;
    // Reflect every axis in the floor, then flip the right-hand one so faces keep their winding.
    m[1] *= -1; m[5] *= -1; m[9] *= -1; m[13] *= -1; m[0] *= -1; m[1] *= -1; m[2] *= -1;
    own.matrixWorldInverse.copy(own.matrixWorld).invert();
    const p = own.projectionMatrix.elements; p[8] *= -1;
    this.belowRays.copy(own.projectionMatrix).invert().premultiply(own.matrixWorld);
    // Clip at the floor instead of the near plane: nothing below it may appear.
    const plane = clipPlane.set(0, 1, 0, -.004).applyMatrix4(planeMatrix.copy(own.matrixWorld).transpose());
    const q = clipCorner.set((Math.sign(plane.x) + p[8]) / p[0], (Math.sign(plane.y) + p[9]) / p[5], -1, (1 + p[10]) / p[14]); plane.multiplyScalar(2 / plane.dot(q));
    p[2] = plane.x; p[6] = plane.y; p[10] = plane.z + 1; p[14] = plane.w; own.projectionMatrixInverse.copy(own.projectionMatrix).invert(); return own;
  }

  render(options: FrameOptions) {
    const { renderer } = this, { camera, scenes } = options, unit = camera.projectionMatrix.elements[5] * .5;
    // Every pass shows the same moment. Three counts each as a new frame, and would pose and upload every skeleton again.
    const { render: count } = renderer.info, tick = count.frame, draw = (scene: THREE.Scene, view: THREE.Camera) => { count.frame = tick; renderer.render(scene, view); };
    renderer.autoClear = false; renderer.setClearColor(0x000000, 0);
    const has = !!options.region && this.frame(options.region); this.shared.uHasHero.value = has ? 1 : 0;
    renderer.shadowMap.autoUpdate = false; renderer.shadowMap.needsUpdate = true;
    if (options.mirror) {
      const below = this.below(camera); options.pass('mirror', this.mirror.height * unit, below);
      renderer.setRenderTarget(this.mirror); renderer.clear(); draw(scenes.back, below); if (has) draw(scenes.dancers, below);
    }
    options.pass('world', this.world.height * unit, camera); renderer.setRenderTarget(this.world); renderer.setClearColor(0x05060e, options.overlay ? 0 : 1); renderer.clear(); renderer.setClearColor(0x000000, 0);
    if (!options.clean) draw(scenes.back, camera);
    if (has) {
      const close = this.cropped(camera); options.pass('hero', this.css.y * this.heroRatio * unit, close);
      renderer.setRenderTarget(this.hero); renderer.clear(); if (!options.clean) this.behind.render(renderer);
      draw(scenes.dancers, close); draw(scenes.front, close);
    }
    // The same air over the rest of the picture, where no dancer can hide it.
    options.pass('air', this.world.height * unit, camera); renderer.setRenderTarget(this.world); draw(scenes.front, camera);
    const glowing = !options.clean && options.bloom > .001;
    if (glowing) this.bloom(options); const f = uniformsOf(this.final);
    f.tGlow.value = this.rise[0].texture; f.uGlow.value = glowing ? options.bloom * .42 : 0; f.uRays.value = glowing ? options.shafts : 0; f.uOverlay.value = options.overlay ? 1 : 0; f.uClean.value = options.clean ? 1 : 0;
    f.uAspect.value = this.css.x / this.css.y; f.toneMappingExposure.value = options.exposure;
    renderer.setRenderTarget(null); this.final.render(renderer);
  }
  /** One scene from any camera, on nothing, with the smoothing the dancers get. */
  portrait(scene: THREE.Scene, camera: THREE.PerspectiveCamera, exposure: number) {
    const { renderer, hero, shared } = this, { x, y } = this.size; this.capacity.set(0, 0); hero.setSize(x, y); hero.viewport.set(0, 0, x, y); hero.scissor.set(0, 0, x, y);
    shared.uRegion.value.set(0, 0, 1, 1); shared.uHeroUse.value.set(1, 1); shared.uFeather.value.set(1e-6, 1e-6); shared.uHasHero.value = 1;
    renderer.autoClear = false; renderer.shadowMap.needsUpdate = true; renderer.setClearColor(0x000000, 0);
    renderer.setRenderTarget(hero); renderer.clear(); renderer.render(scene, camera);
    const f = uniformsOf(this.final); f.uClean.value = f.uOverlay.value = 1; f.toneMappingExposure.value = exposure; renderer.setRenderTarget(null); this.final.render(renderer);
  }
  private bloom(options: FrameOptions) {
    const { renderer, glow, rise } = this, draw = (quad: FullScreenQuad, to: THREE.WebGLRenderTarget) => { renderer.setRenderTarget(to); quad.render(renderer); };
    uniformsOf(this.bright).uTexel.value.set(1 / this.glow[0].width, 1 / this.glow[0].height); draw(this.bright, glow[0]);
    const d = uniformsOf(this.down), u = uniformsOf(this.up);
    for (let i = 1; i < glow.length; i++) { d.tMap.value = glow[i - 1].texture; d.uTexel.value.set(1 / glow[i - 1].width, 1 / glow[i - 1].height); draw(this.down, glow[i]); }
    for (let i = glow.length - 2; i >= 0; i--) { const wide = i === glow.length - 2 ? glow[i + 1] : rise[i + 1]; u.tMap.value = wide.texture; u.tFine.value = glow[i].texture; u.uTexel.value.set(1 / wide.width, 1 / wide.height); draw(this.up, rise[i]); }
    if (options.shafts > .001) {
      const r = uniformsOf(this.radial); r.uSource.value.copy(options.source);
      r.tMap.value = glow[2].texture; r.uReach.value = .78; draw(this.radial, this.rays[0]); r.tMap.value = this.rays[0].texture; r.uReach.value = .78 / 12; draw(this.radial, this.rays[1]);
    }
  }
}
const clipPlane = new THREE.Vector4(), clipCorner = new THREE.Vector4(), planeMatrix = new THREE.Matrix4();
