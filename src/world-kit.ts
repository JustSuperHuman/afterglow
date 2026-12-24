import * as THREE from 'three';
import { colorTarget } from './pipeline';

/** Rows of spectrum history: the newest first, an eighth of a beat apart. */
export const historyRows = 96;
const bandCount = 24;

/** What every world hears and sees. One set of values, shared by every material. */
export function musicUniforms(colors: THREE.Color[]) {
  const noise = new Uint8Array(32 ** 3 * 4); let state = 1234567; for (let i = 0; i < noise.length; i++) { state = Math.imul(state ^ state >>> 15, 2246822519) + 3266489917 | 0; noise[i] = state >>> 24; }
  const volume = new THREE.Data3DTexture(noise, 32, 32, 32); volume.format = THREE.RGBAFormat; volume.minFilter = volume.magFilter = THREE.LinearFilter; volume.wrapS = volume.wrapT = volume.wrapR = THREE.RepeatWrapping; volume.unpackAlignment = 1; volume.needsUpdate = true;
  const history = new THREE.DataTexture(new Uint8Array(bandCount * historyRows), bandCount, historyRows, THREE.RedFormat); history.minFilter = history.magFilter = THREE.LinearFilter; history.unpackAlignment = 1; history.needsUpdate = true;
  const number = (value = 0) => ({ value });
  return {
    uTime: number(), uBeat: number(), uClock: number(), uKick: number(), uSnare: number(), uEnergy: number(.3), uBass: number(.2), uTreble: number(.2), uTension: number(), uRelease: number(), uImpact: number(), uDark: number(), uMotion: number(1),
    /** Everything nearer than this is cut away: the far side of the portal. */
    uClipZ: number(1e6), uMirrored: number(),
    uA: { value: colors[0] }, uB: { value: colors[1] }, uC: { value: colors[2] },
    tSpectrum: { value: history }, tNoise: { value: volume }, uSkyMatrix: { value: new THREE.Matrix4() },
  };
}
export type Music = ReturnType<typeof musicUniforms>;

/** Fill the spectrum history for this moment of the song. A pure function of time, so a seek shows the same scenery. */
export function writeHistory(music: Music, data: any, time: number, period: number, level: number, frame: any) {
  const texture = music.tSpectrum.value, out = texture.image.data as unknown as Uint8Array, spectrum = data?.spectrum, step = period / 8;
  if (spectrum && data.bandCount === bandCount) {
    const first = data.frameStart ?? 0, last = spectrum.length / bandCount - 1;
    for (let row = 0; row < historyRows; row++) {
      const at = (time - row * step) / data.dt - first, i = Math.floor(at), f = at - i, a = Math.max(0, Math.min(last, i)) * bandCount, b = Math.max(0, Math.min(last, i + 1)) * bandCount, on = at < 0 ? 0 : 255 * level;
      for (let k = 0; k < bandCount; k++) out[row * bandCount + k] = Math.min(255, (spectrum[a + k] * (1 - f) + spectrum[b + k] * f) * on);
    }
  } else {
    // Nothing playing: a slow swell keeps the scenery alive.
    for (let row = 0; row < historyRows; row++) for (let k = 0; k < bandCount; k++) out[row * bandCount + k] = 255 * level * Math.max(0, frame?.bands?.[k] ?? .26 + .16 * Math.sin((time - row * step) * 1.1 + k * .55) + .08 * Math.sin((time - row * step) * 2.3 - k * .9));
  }
  texture.needsUpdate = true;
}

/** GLSL every world can use. */
export const library = `
  precision highp sampler3D;
  uniform float uTime,uBeat,uClock,uKick,uSnare,uEnergy,uBass,uTreble,uTension,uRelease,uImpact,uDark,uMotion,uShow,uClipZ,uMirrored;
  uniform vec3 uA,uB,uC;uniform sampler2D tSpectrum,tSky;uniform sampler3D tNoise;uniform mat4 uSkyMatrix;
  float h11(float p){p=fract(p*.1031);p*=p+33.33;p*=p+p;return fract(p);}
  float h21(vec2 p){vec3 q=fract(vec3(p.xyx)*.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
  vec2 h22(vec2 p){vec3 q=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));q+=dot(q,q.yzx+33.33);return fract((q.xx+q.yz)*q.zy);}
  vec4 noise4(vec3 x){vec3 i=floor(x),f=fract(x);f=f*f*(3.-2.*f);return textureLod(tNoise,(i+f+.5)/32.,0.);}
  float noise(vec3 x){return noise4(x).r;}
  float fbm(vec3 p){return noise(p)*.5+noise(p*2.03+7.1)*.26+noise(p*4.11+3.7)*.14+noise(p*8.3+1.9)*.1;}
  float heard(float band,float ago){return textureLod(tSpectrum,vec2((clamp(band,0.,1.)*23.+.5)/24.,(clamp(ago*8.,0.,95.)+.5)/96.),0.).r;}
  mat2 rot(float a){float c=cos(a),s=sin(a);return mat2(c,s,-s,c);}
  vec3 tone(float x){x=fract(x)*3.;return x<1.?mix(uA,uB,x):x<2.?mix(uB,uC,x-1.):mix(uC,uA,x-2.);}
  float line(float x,float w){return exp(-abs(x)*w);}
  // The backdrop seen along any direction. Behind the camera it repeats, which is all a reflection needs.
  vec3 skyAt(vec3 d){d.z=-max(abs(d.z),.14);vec4 c=uSkyMatrix*vec4(d,0.);vec2 uv=c.xy/max(c.w,.05)*.5+.5;uv=1.-abs(1.-mod(uv,2.));return textureLod(tSky,uv,0.).rgb;}
  // Scenery assembles piece by piece as its world arrives.
  float born(float order){float x=clamp(uShow*1.7-order*.7,0.,1.);return x*x*(3.-2.*x);}
`;

export type SetOptions = {
  name: string; geometry: THREE.BufferGeometry; count?: number;
  /** Moves one vertex into the world: may change p (position), n (normal) and vData. `seed`, `id` and `uv` are there to use. */
  place: string;
  /** Lights one pixel: given P, N (toward the viewer), V, vLocal, vUv, vData; returns \`vec3 c\` and may set \`fog\` (density) and \`alpha\`. */
  shade: string;
  functions?: string;
  /** GLSL for the pixels only, where screen derivatives exist. */
  pixel?: string; flat?: boolean; additive?: boolean; transparent?: boolean; double?: boolean; order?: number;
};

const vertexOut = 'varying vec3 vWorld,vNormal,vLocal;varying vec2 vUv;varying vec4 vData;';
let seeds: Float32Array | undefined;
function seedTable(count: number) {
  if (!seeds || seeds.length < count * 4) { const size = Math.max(count, 4096) * 4; seeds = new Float32Array(size); for (let i = 0; i < size; i++) { const x = Math.sin((i + 1) * 78.233 + 11.7) * 43758.5453; seeds[i] = x - Math.floor(x); } }
  return seeds.slice(0, count * 4);
}

/** A piece of scenery: one geometry, drawn many times, placed and moved by the graphics card. */
export function scenerySet(uniforms: Record<string, THREE.IUniform>, options: SetOptions) {
  const { geometry: source, count = 1, place, shade, functions = '', pixel = '', flat, additive, transparent, double } = options;
  const geometry = new THREE.InstancedBufferGeometry(); geometry.index = source.index;
  for (const name of ['position', 'normal', 'uv']) if (source.getAttribute(name)) geometry.setAttribute(name, source.getAttribute(name));
  geometry.setAttribute('seed', new THREE.InstancedBufferAttribute(seedTable(count), 4)); geometry.instanceCount = count;
  const material = new THREE.ShaderMaterial({
    name: `set ${options.name}`, uniforms, side: double ? THREE.DoubleSide : THREE.FrontSide, transparent: !!(additive || transparent), depthWrite: !(additive || transparent), blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending, forceSinglePass: true,
    vertexShader: `attribute vec4 seed;${vertexOut}${library}${functions}
      void main(){float id=float(gl_InstanceID);vec3 p=position,n=normal;vLocal=position;vUv=uv;vData=vec4(0.);${place}
        vWorld=p;vNormal=n;gl_Position=projectionMatrix*viewMatrix*vec4(p,1.);}`,
    fragmentShader: `${vertexOut}${library}${functions}${pixel}
      void main(){if(vWorld.z>uClipZ)discard;vec3 P=vWorld,eye=P-cameraPosition;float far=length(eye);vec3 V=-eye/far;
        ${flat ? 'vec3 N=normalize(cross(dFdx(vWorld),dFdy(vWorld)));' : 'vec3 N=normalize(vNormal);'}if(dot(N,V)<0.)N=-N;
        float fog=.02,alpha=1.;vec3 c=vec3(0.);${shade}
        float haze=1.-exp(-far*fog);${additive ? 'c*=1.-haze;' : 'c=mix(c,skyAt(-V),haze);'}gl_FragColor=vec4(c*(1.-uDark),alpha);}`,
  });
  const mesh = new THREE.Mesh(geometry, material); mesh.name = options.name; mesh.frustumCulled = false; mesh.matrixAutoUpdate = false; mesh.renderOrder = options.order ?? 0; return mesh;
}

export type WorldOptions = {
  /** Soft, deep things, marched at low resolution: \`vec4 volume(vec3 ro, vec3 rd)\` returns light (rgb) and how much still shines through (a). */
  volume: string;
  /** Fine things drawn at full resolution on top: \`vec4 crisp(vec3 ro, vec3 rd)\`, premultiplied. */
  crisp?: string;
  /** Resolution of the soft layer, relative to the usual. */
  detail?: number;
  /** The ground: radius, roughness, ripple, LED tiles, and how strongly it mirrors. */
  floor?: Partial<FloorLook>; sets?: SetOptions[];
  /** Where its light comes from, how strongly it streams past the dancer, and how much of the gate shows on stage. */
  light?: [number, number, number]; rays?: number; portal?: number;
};
export type FloorLook = { radius: number; rough: number; ripple: number; tiles: number; mirror: number };
export const plainFloor: FloorLook = { radius: 3.5, rough: .35, ripple: 0, tiles: 0, mirror: .8 };

/** The portal's opening: drawn where it stands, but behind everything seen through it. */
export const portalVertex = 'varying vec3 vRay;uniform vec4 uPortal;void main(){vec3 p=vec3(position.xy*uPortal.w+uPortal.xy,uPortal.z);vRay=p-cameraPosition;gl_Position=projectionMatrix*viewMatrix*vec4(p,1.);gl_Position.z=gl_Position.w*.99999;}';

/** One world: its backdrop in two layers, its scenery, and its own picture of the sky for reflections. */
export class World {
  readonly group = new THREE.Group(); readonly sky = colorTarget(); readonly show = { value: 0 }; readonly blend = { value: 1 };
  readonly floor: FloorLook; readonly detail: number; readonly light?: [number, number, number]; readonly rays: number; readonly portal: number; ready = false; private compiling?: Promise<void>;
  readonly soft: THREE.Mesh; readonly backdrop: THREE.Mesh; readonly window: THREE.Mesh;
  constructor(readonly index: number, music: Music, options: WorldOptions, triangle: THREE.BufferGeometry, disc: THREE.BufferGeometry, place: { uFrame: THREE.IUniform; uView: THREE.IUniform; uPortal: THREE.IUniform }) {
    this.floor = { ...plainFloor, ...options.floor }; this.detail = options.detail ?? 1; this.light = options.light; this.rays = options.rays ?? .4; this.portal = options.portal ?? 0;
    const uniforms = { ...music, uShow: this.show, uBlend: this.blend, tSky: { value: this.sky.texture as THREE.Texture | null }, uFrame: place.uFrame, uView: place.uView, uPortal: place.uPortal };
    const crisp = options.crisp ?? 'vec4 crisp(vec3 ro,vec3 rd){return vec4(0.);}', ray = 'varying vec3 vRay;';
    const across = (view: string) => `${ray}uniform mat4 ${view};void main(){vec4 far=${view}*vec4(position.xy,.5,1.);vRay=far.xyz/far.w-cameraPosition;gl_Position=vec4(position.xy,1.,1.);}`;
    // The soft layer never reads its own picture.
    this.soft = new THREE.Mesh(triangle, new THREE.ShaderMaterial({ name: `soft ${index}`, uniforms: { ...uniforms, tSky: { value: null } }, depthTest: false, depthWrite: false, blending: THREE.NoBlending, vertexShader: across('uFrame'),
      fragmentShader: `${ray}${library}${options.volume}\n${crisp}\nvoid main(){vec3 rd=normalize(vRay);vec4 v=volume(cameraPosition,rd);vec4 c=crisp(cameraPosition,rd);gl_FragColor=vec4(v.rgb*(1.-c.a*v.a)+c.rgb*v.a,v.a);}` }));
    // A cubic filter: the soft layer is a third of the size, and must not show its pixels.
    const backdrop = `${ray}${library}uniform float uBlend,uWater;${crisp}
      vec4 soft(vec2 uv){vec2 size=vec2(textureSize(tSky,0)),x=uv*size-.5,f=fract(x);x-=f;vec2 w0=(1.-f)*(1.-f)*(1.-f)/6.,w1=(4.-6.*f*f+3.*f*f*f)/6.,w3=f*f*f/6.,w2=1.-w0-w1-w3,s0=w0+w1,s1=w2+w3,o0=x-.5+w1/s0,o1=x+1.5+w3/s1;
        return (texture2D(tSky,(vec2(o0.x,o0.y)+.5)/size)*s0.x+texture2D(tSky,(vec2(o1.x,o0.y)+.5)/size)*s1.x)*s0.y+(texture2D(tSky,(vec2(o0.x,o1.y)+.5)/size)*s0.x+texture2D(tSky,(vec2(o1.x,o1.y)+.5)/size)*s1.x)*s1.y;}
      void main(){vec3 rd=normalize(vRay);
        // Through the portal there is no floor to mirror anything: the water does it here, ripples and all.
        float wet=0.;if(uWater>0.&&rd.y<0.){float t=min(cameraPosition.y/max(-rd.y,.002),90.);vec3 q=cameraPosition+rd*t;vec4 w=noise4(vec3(q.xz*vec2(.5,2.),uTime*.35));wet=1.;rd=normalize(vec3(rd.x+(w.x-.5)*.05,-rd.y+(w.y-.5)*.06*smoothstep(0.,.05,-rd.y)+.004,rd.z));}
        vec4 at=uSkyMatrix*vec4(rd,0.);vec2 uv=at.xy/max(at.w,1e-4)*.5+.5;vec4 v;vec3 c;
        if(uMirrored>.5){c=skyAt(rd);}else{v=soft(uv);vec4 sharp=crisp(cameraPosition,rd);c=v.rgb*(1.-sharp.a*v.a)+sharp.rgb*v.a;}
        c*=1.-wet*(1.-uWater*mix(.42,.95,exp(-rd.y*7.)));gl_FragColor=vec4(c*(1.-uDark),uBlend);}`;
    const shared = { uniforms, fragmentShader: backdrop, transparent: true, depthWrite: false };
    this.backdrop = new THREE.Mesh(triangle, new THREE.ShaderMaterial({ ...shared, name: `sky ${index}`, uniforms: { ...uniforms, uWater: { value: 0 } }, vertexShader: across('uView') }));
    // Seen through the portal, only the opening is drawn.
    this.window = new THREE.Mesh(disc, new THREE.ShaderMaterial({ ...shared, name: `window ${index}`, uniforms: { ...uniforms, uWater: { value: this.floor.radius > 30 ? Math.min(1, this.floor.mirror) : 0 } }, vertexShader: portalVertex }));
    for (const [i, mesh] of [this.soft, this.backdrop, this.window].entries()) { mesh.frustumCulled = false; mesh.matrixAutoUpdate = false; mesh.renderOrder = -1000; if (i) this.group.add(mesh); }
    for (const set of options.sets ?? []) this.group.add(scenerySet(uniforms, set));
    this.group.visible = false; this.group.name = `world ${index}`;
  }
  get sets() { return this.group.children.slice(2) as THREE.Mesh[]; }
  /** Compile away from the picture: a world is only shown once its shaders are ready. */
  prepare(compile: (object: THREE.Object3D) => Promise<unknown>) {
    return this.compiling ??= (async () => { const visible = this.group.visible; this.group.visible = true; const hidden = this.group.children.map(child => child.visible); this.group.children.forEach(child => { child.visible = true; }); const jobs = [compile(this.group), compile(this.soft)]; this.group.children.forEach((child, i) => { child.visible = hidden[i]; }); this.group.visible = visible; await Promise.all(jobs); this.ready = true; })();
  }
}

