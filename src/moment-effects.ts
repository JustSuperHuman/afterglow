import * as THREE from 'three';
import { momentCatalog, sampleMoments, type Moment } from './moments.mjs';

/** One moment as it plays now (moments.mjs `sampleMoments`). */
export type ActiveMoment = { type: string; time: number; duration: number; strength: number; variant: number; beats: number; age: number; progress: number; envelope: number };
export type MomentContext = {
  /** Song time (scaled by the motion setting), beat clock and seconds per beat. */
  time: number; beat: number; period: number;
  kick: number; power: number; reduced: boolean;
  /** Lead-vocal level now and over the last second and a half. */
  voice: (ago: number) => number;
  /** The overlay's soft mode plays only the gentle moments. */
  gentle: boolean;
};

const hash = `float hash(float n){return fract(sin(n*127.1+311.7)*43758.5453);}`;
const noise = `float hash2(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
  float noise(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(hash2(i),hash2(i+vec2(1.,0.)),f.x),mix(hash2(i+vec2(0.,1.)),hash2(i+vec2(1.,1.)),f.x),f.y);}`;
const common = `uniform float uTime,uAge,uProgress,uPower,uBeat,uCount,uPixels,uVariant,uKick,uPeriod;uniform vec3 uA,uB,uC;`;
const dot = `float r=length(gl_PointCoord-.5)*2.;if(r>1.)discard;`;
const turn = `vec3 turn(vec3 v,vec3 axis,float a){return mix(dot(axis,v)*axis,v,cos(a))+cross(axis,v)*sin(a);}`;

const points: Record<string, { count: number; vertex: string; fragment: string }> = {
  stardust: {
    count: 900,
    vertex: `void main(){
      float a=uTime*.05*(.4+seed.z);vec3 p=vec3((seed.x-.5)*12.,mod(seed.y*6.4+uTime*(.07+seed.z*.13),6.4)-.8,-4.5+seed.w*6.);
      p.xz=mat2(cos(a),sin(a),-sin(a),cos(a))*(p.xz+vec2(0.,1.))-vec2(0.,1.);p.x+=sin(uTime*.4+seed.y*30.)*.18;
      vec4 mv=modelViewMatrix*vec4(p,1.);gl_Position=projectionMatrix*mv;
      float twinkle=pow(.5+.5*sin(uTime*(.9+seed.x*2.6)+seed.w*50.),2.);
      gl_PointSize=(.02+seed.w*seed.w*.09)*uPixels/max(.5,-mv.z);
      vColor=mix(uC,uB,seed.x)*2.;vAlpha=uPower*(.25+twinkle*.9)*smoothstep(-.8,.1,p.y)*smoothstep(5.6,4.2,p.y);}`,
    fragment: `${dot}gl_FragColor=vec4(vColor,(exp(-r*r*5.)*.7+exp(-r*18.))*vAlpha*(1.-r));`,
  },
  vortex: {
    count: 2200,
    vertex: `void main(){
      float flow=fract(seed.x+uAge*.13+uAge*uProgress*.22),tight=mix(3.3,.85,uProgress*uProgress);
      float radius=tight*(1.-flow*.42)*(.78+seed.y*.42),a=seed.z*6.28318+uAge*(1.1+uProgress*1.9)+flow*5.5;
      vec3 p=vec3(cos(a)*radius,flow*4.3-.08,sin(a)*radius-.35);
      vec4 mv=modelViewMatrix*vec4(p,1.);gl_Position=projectionMatrix*mv;
      gl_PointSize=(.016+seed.w*.04+uProgress*.01)*uPixels/max(.5,-mv.z);
      vColor=mix(uA,uC,flow)*(1.6+uProgress*1.6);vAlpha=uPower*sin(flow*3.14159)*(.25+.75*seed.w)*(.35+uProgress*.65);}`,
    fragment: `${dot}gl_FragColor=vec4(vColor,pow(1.-r,2.)*vAlpha);`,
  },
  fireworks: {
    count: 4800,
    // Six shells of 160 sparks, each spark a head and four points of tail, one shell lit every beat and a half.
    vertex: `${hash}void main(){
      float id=float(gl_VertexID),shell=floor(id/800.),tail=mod(id,5.)*.2,local=uCount-shell*1.5,round=floor(local/9.),key=shell*13.+round*71.+uVariant*7.;
      float t=(local-round*9.)*uPeriod,climb=.55,a=t-climb;bool lit=local>=0.;
      vec4 spark=vec4(hash(floor(id*.2)*1.31+3.),hash(floor(id*.2)*2.17+5.),hash(floor(id*.2)*3.71+7.),seed.w);
      vec3 c=vec3((hash(key)-.5)*8.4,2.7+hash(key+1.)*1.7,-3.9-hash(key+2.)*2.2),p;
      float h=spark.y*2.-1.,around=spark.x*6.28318,ring=sqrt(1.-h*h),shape=hash(key+3.);
      vec3 dir=vec3(cos(around)*ring,h,sin(around)*ring);if(shape>.66)dir=normalize(vec3(cos(around),sin(around)*.35,sin(around)))+vec3(0.,h*.06,0.);
      vAlpha=0.;p=c;
      if(lit&&a<0.){float u=t/climb,behind=seed.z*.22;p=vec3(c.x,mix(-.6,c.y,1.-pow(1.-max(0.,u-behind),2.)),c.z);p.x+=(seed.x-.5)*.03;vAlpha=(1.-seed.z)*.12*smoothstep(0.,.1,u);}
      else if(lit){float late=max(0.,a-tail*(.1+.16*min(a,1.))),reach=(1.7+hash(key+4.)*1.1)*(shape>.66?1.:.78+spark.z*.3);p=c+dir*reach*(1.-exp(-2.4*late));p.y-=late*late*.3;
        vAlpha=1.7*exp(-a*.9)*(.12+.88*smoothstep(0.,.16,a))*(1.-tail*.7)*(1.-smoothstep(1.9,3.2,a))*(.6+.4*sin(a*34.+spark.x*60.)*smoothstep(.5,1.2,a));}
      vec4 mv=modelViewMatrix*vec4(p,1.);gl_Position=projectionMatrix*mv;gl_PointSize=(.12-tail*.06)*uPixels/max(.5,-mv.z)*(a<0.?.6:1.);
      float hue=hash(key+5.);vec3 tone=hue<.3?uA:hue<.55?uC:hue<.8?vec3(1.,.72,.28):uB;vColor=mix(tone,vec3(1.),exp(-max(a,0.)*7.)*.6)*2.6;vAlpha*=uPower;}`,
    fragment: `${dot}gl_FragColor=vec4(vColor,(pow(1.-r,3.)+exp(-r*14.))*vAlpha);`,
  },
};
const quads: Record<string, { count: number; vertex: string; fragment: string; solid?: boolean }> = {
  confetti: {
    count: 640, solid: true,
    vertex: `${turn}void main(){
      float t=max(0.,uAge-seed.w*.35),side=mod(float(gl_InstanceID),2.)<.5?-1.:1.,drag=1.7,settle=(1.-exp(-drag*t))/drag;
      vec3 v=vec3(-side*(.7+seed.x*5.),5.1+seed.y*3.9,(seed.z-.62)*2.8),p=vec3(side*3.5,-.1,-.7)+v*settle;p.y-=1.15*(t-settle)/drag;
      p.x+=sin(t*(1.8+seed.x*2.)+seed.z*20.)*.16*smoothstep(.4,1.5,t);
      vec3 axis=normalize(vec3(seed.x-.5,seed.y-.5,seed.z-.5)+.001);float spin=t*(4.+seed.y*9.)+seed.w*6.3,size=(.05+seed.x*.04)*step(.001,t)*smoothstep(-.05,.12,p.y)*uFade;
      vec3 local=turn(vec3(position.x*size*1.6,position.y*size,0.),axis,spin),n=turn(vec3(0.,0.,1.),axis,spin);
      gl_Position=projectionMatrix*modelViewMatrix*vec4(p+local,1.);vUv=uv;
      float pick=fract(seed.w*7.13);vColor=(pick<.3?uA:pick<.55?uB:pick<.78?uC:pick<.9?vec3(1.,.78,.32):vec3(1.))*(.42+.62*abs(n.z));}`,
    fragment: `gl_FragColor=vec4(vColor,1.);`,
  },
  petals: {
    count: 230, solid: true,
    vertex: `${turn}void main(){
      float fall=uAge*(.34+seed.z*.3),y=mod(seed.y*6.6-fall,6.6)-.35;
      vec3 p=vec3((seed.x-.5)*11.+sin(uAge*(.5+seed.w*.6)+seed.y*18.)*.45,y,-3.6+seed.w*4.7);
      vec3 axis=normalize(vec3(seed.x-.5,.35,seed.w-.5));float spin=uAge*(.7+seed.x*1.3)+seed.y*20.,size=(.085+seed.z*.06)*uFade*smoothstep(-.35,.15,y)*smoothstep(6.2,5.4,y);
      vec3 local=turn(vec3(position.xy*size*vec2(1.,1.35),0.),axis,spin),n=turn(vec3(0.,0.,1.),axis,spin);
      gl_Position=projectionMatrix*modelViewMatrix*vec4(p+local,1.);vUv=uv;vColor=mix(mix(vec3(.85,.16,.34),vec3(.95,.42,.55),seed.w),uA,.12)*(.3+.5*abs(n.z));}`,
    // A cherry petal: rounded, with a notch at the tip.
    fragment: `vec2 q=vUv*2.-1.;float edge=length(vec2(q.x*(1.15+q.y*.35),q.y))+smoothstep(.16,0.,abs(q.x))*smoothstep(.6,1.,q.y)*.35;if(edge>.96)discard;
      gl_FragColor=vec4(vColor*(.7+.36*smoothstep(-1.,.8,q.y)),1.);`,
  },
  lanterns: {
    count: 64,
    vertex: `void main(){
      vec3 p=vec3((seed.x-.5)*11.+sin(uAge*.45+seed.y*20.)*.3,-1.1-seed.y*3.6+uAge*(.62+seed.z*.3),-1.6-seed.w*5.);
      float size=.2+seed.z*.13;vec4 mv=modelViewMatrix*vec4(p,1.);mv.xy+=position.xy*size*2.6;gl_Position=projectionMatrix*mv;vUv=uv;
      vColor=mix(vec3(1.,.55,.2),uA,.18)*(.82+.18*sin(uAge*7.+seed.x*60.));vAlpha=uPower*smoothstep(5.8,4.4,p.y);}`,
    fragment: `vec2 q=(vUv*2.-1.)*1.3;float side=abs(q.x)-.42-.1*q.y,height=abs(q.y)-.5,body=smoothstep(.07,-.03,max(side,height));
      float glow=exp(-dot(q,q)*2.6)*.4,flame=exp(-(q.x*q.x*9.+(q.y+.3)*(q.y+.3)*7.));gl_FragColor=vec4(vColor*(body*(.55+.75*flame)+glow)+vec3(1.,.8,.5)*flame*body*.5,(body*.95+glow)*vAlpha);`,
  },
  flames: {
    count: 8,
    vertex: `${hash}void main(){
      float i=float(gl_InstanceID),pair=floor(i*.5),side=mod(i,2.)<.5?-1.:1.,beat=max(0.,uCount),n=floor(beat),since=beat-n;
      // Every jet fires on the drop, then the pairs chase outward beat by beat.
      float fires=beat<2.?1.:step(abs(mod(n,4.)-pair),.5),punch=fires*exp(-since*1.9)*smoothstep(0.,.06,since),height=(1.5+hash(i+n)*.7)*pow(punch,.7)*uFade;
      vec3 p=vec3(side*(1.75+pair*.78),0.,-1.15-pair*.28);p.x+=position.x*(.5+height*.42);p.y+=(position.y+.5)*height*1.55;
      vUv=uv;vAlpha=uPower*punch;vColor=vec3(i,height,0.);gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);}`,
    fragment: `float y=vUv.y,rise=uAge*3.1+vColor.x*7.,n=noise(vec2(vUv.x*3.+vColor.x*5.,y*2.4-rise))*.62+noise(vec2(vUv.x*7.-vColor.x*3.,y*5.5-rise*1.9))*.38;
      float x=vUv.x*2.-1.+(n-.5)*(.25+y*1.25),width=(.58*pow(1.-y,.55)+.05)*(.55+n*.8),body=smoothstep(1.,.15,abs(x)/max(.02,width))*smoothstep(1.,.62,y+(n-.5)*.7)*smoothstep(0.,.07,y);
      float heat=clamp(body*(1.25-y*.75)*(.55+n*.75),0.,1.);vec3 fire=mix(mix(vec3(.9,.09,.015),uA,.18),vec3(1.,.4,.05),smoothstep(.12,.5,heat));fire=mix(fire,vec3(1.,.74,.26),smoothstep(.5,.95,heat));
      gl_FragColor=vec4(fire*1.35,body*(.35+heat*.65)*min(1.,vAlpha*1.3));`,
  },
  lasers: {
    count: 14,
    vertex: `${hash}
      vec2 aim(float n){return vec2((hash(n*3.1+uVariant*17.)-.5)*1.1,.16+hash(n*5.7+uVariant*9.)*.62);}
      void main(){
      float i=float(gl_InstanceID),side=i<7.?-1.:1.,k=mod(i,7.)-3.,step2=uBeat*.5,n=floor(step2),u=smoothstep(0.,.3,fract(step2));
      vec2 look=mix(aim(n),aim(n+1.),u);float angle=side*-.42+side*look.x*-.55+k*look.y*.16;
      vec3 from=vec3(side*3.9,4.3,-3.3),dir=normalize(vec3(sin(angle),-cos(angle),.05));
      vec3 at=from+dir*uv.y*13.,face=normalize(cross(dir,normalize(cameraPosition-at)));at+=face*position.x*.11*(1.+uv.y*.5);
      vUv=uv;vColor=(mod(i,3.)<.5?uA:mod(i,3.)<1.5?uC:uB)*2.1;vAlpha=uPower*(.55+uKick*.45);gl_Position=projectionMatrix*modelViewMatrix*vec4(at,1.);}`,
    fragment: `float x=abs(vUv.x*2.-1.);gl_FragColor=vec4(mix(vColor,vec3(1.8),exp(-x*26.)*.55),(exp(-x*22.)+exp(-x*5.)*.16)*vAlpha*smoothstep(0.,.03,vUv.y)*(1.-vUv.y*.55)*smoothstep(1.,.8,x));`,
  },
};
const surfaces: Record<string, { geometry: () => THREE.BufferGeometry; place: (mesh: THREE.Mesh) => void; vertex?: string; fragment: string }> = {
  ripples: {
    geometry: () => new THREE.PlaneGeometry(11, 11), place: mesh => { mesh.rotation.x = -Math.PI / 2; mesh.position.y = .008; },
    // One ring leaves on every beat; the downbeat's is the strongest. Every other section draws hexagons.
    fragment: `vec2 p=(vUv-.5)*11.;vec2 q=abs(p);float round=length(p),hex=max(q.x*.866+q.y*.5,q.y),d=mix(round,hex,mod(uVariant,2.));float light=0.,since=fract(uBeat);
      for(int i=0;i<4;i++){float age=since+float(i),count=floor(uBeat)-float(i),r=.45+age*1.12,fade=pow(1.-age*.25,1.6);light+=exp(-abs(d-r)*mix(22.,7.,age*.25))*fade*(mod(count,4.)<.5?1.:.5);}
      light+=exp(-round*1.1)*uKick*.35;gl_FragColor=vec4(mix(uA,uC,smoothstep(.4,4.4,d))*2.1,light*uPower*smoothstep(5.5,3.6,round));`,
  },
  countdown: {
    geometry: () => new THREE.PlaneGeometry(9, 9), place: mesh => mesh.position.set(0, 1.35, -.95),
    // Each count sends a ring in from the edge; it locks around the performer and stays lit until the lights go.
    fragment: `vec2 p=(vUv-.5)*9.;float r=length(p),a=atan(p.y,p.x)/6.28318+.5,left=clamp(uCount,0.,3.999),n=floor(left),u=fract(left);
      float at=mix(3.9,1.42+n*.15,1.-pow(1.-u,3.)),dash=smoothstep(.46,.4,abs(fract(a*24.+n*.5)-.5)),light=exp(-abs(r-at)*30.)*dash*(.35+.65*u);
      for(int i=0;i<3;i++){float f=float(i);if(f<n)light+=exp(-abs(r-(1.42+f*.15))*60.)*(.4+.5*exp(-u*4.));}
      gl_FragColor=vec4(mix(uC,vec3(1.),.12)*1.15,light*uPower*.8);`,
  },
  blackout: {
    // A single cone of light on the performer while everything else is dark.
    geometry: () => new THREE.CylinderGeometry(.16, 1.25, 5.4, 64, 1, true), place: mesh => mesh.position.set(0, 2.68, -.05),
    vertex: `varying vec2 vUv;varying vec3 vN,vV;void main(){vUv=uv;vec4 mv=modelViewMatrix*vec4(position,1.);vN=normalize(normalMatrix*normal);vV=normalize(-mv.xyz);gl_Position=projectionMatrix*mv;}`,
    fragment: `float rim=pow(abs(dot(normalize(vN),normalize(vV))),1.6);gl_FragColor=vec4(mix(vec3(1.,.95,.88),uC,.15),rim*(.05+.2*vUv.y*vUv.y)*uPower);`,
  },
};

/** Moments that fill the air, where the floating crystals would sit in front of them. */
const airborne = new Set(['fireworks', 'lanterns', 'petals', 'confetti']);
type Layer = { object: THREE.Object3D; uniforms: Record<string, THREE.IUniform> };

/**
 * Draws the timed moments. Every particle's place is worked out on the GPU from
 * its seed and the moment's age, so nothing is simulated, uploaded or kept
 * between frames, and a moment that is not playing costs nothing.
 */
export class Moments {
  readonly group = new THREE.Group();
  /** 0 = full stage light, 1 = blackout. */
  dark = 0;
  /** Firelight on the performer. */
  heat = 0;
  playing: string[] = [];
  /** How much the standing scenery should make room for what is playing, 0 to 1. */
  clear = 0;
  private layers = new Map<string, Layer>();
  private voice = new Float32Array(24);
  private held?: { type: string; from: number };

  constructor(readonly palette: THREE.Color[]) {
    const colors = palette;
    const seeds = new Float32Array(2400 * 4); for (let i = 0; i < seeds.length; i++) { const x = Math.sin((i + 1) * 78.233 + 11.7) * 43758.5453; seeds[i] = x - Math.floor(x); }
    const uniforms = () => ({ uTime: { value: 0 }, uAge: { value: 0 }, uProgress: { value: 0 }, uPower: { value: 0 }, uFade: { value: 1 }, uBeat: { value: 0 }, uCount: { value: 0 }, uPixels: { value: 1000 }, uVariant: { value: 0 }, uKick: { value: 0 }, uPeriod: { value: .5 }, uA: { value: colors[0] }, uB: { value: colors[1] }, uC: { value: colors[2] } } as Record<string, THREE.IUniform>);
    const add = (type: string, object: THREE.Object3D, own: Layer['uniforms']) => { object.name = `moment-${type}`; object.frustumCulled = false; object.visible = false; this.group.add(object); this.layers.set(type, { object, uniforms: own }); };
    const glowing = { transparent: true, depthWrite: false, blending: THREE.AdditiveBlending } as const;
    for (const [type, { count, vertex, fragment }] of Object.entries(points)) {
      const geometry = new THREE.BufferGeometry(), own = uniforms();
      geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(count * 3), 3)); geometry.setAttribute('seed', new THREE.BufferAttribute(seeds.slice(0, count * 4), 4));
      add(type, new THREE.Points(geometry, new THREE.ShaderMaterial({ ...glowing, uniforms: own, vertexShader: `${common}attribute vec4 seed;varying vec3 vColor;varying float vAlpha;${vertex}`, fragmentShader: `varying vec3 vColor;varying float vAlpha;void main(){${fragment}}` })), own);
    }
    for (const [type, { count, vertex, fragment, solid }] of Object.entries(quads)) {
      const plane = new THREE.PlaneGeometry(1, 1), geometry = new THREE.InstancedBufferGeometry(), own = uniforms();
      geometry.index = plane.index; geometry.setAttribute('position', plane.getAttribute('position')); geometry.setAttribute('uv', plane.getAttribute('uv'));
      geometry.setAttribute('seed', new THREE.InstancedBufferAttribute(seeds.slice(0, count * 4), 4)); geometry.instanceCount = count;
      add(type, new THREE.Mesh(geometry, new THREE.ShaderMaterial({ ...(solid ? {} : glowing), side: THREE.DoubleSide, uniforms: own,
        vertexShader: `${common}uniform float uFade;attribute vec4 seed;varying vec2 vUv;varying vec3 vColor;varying float vAlpha;${vertex}`, fragmentShader: `${common}varying vec2 vUv;varying vec3 vColor;varying float vAlpha;${noise}void main(){${fragment}}` })), own);
    }
    for (const [type, { geometry, place, vertex, fragment }] of Object.entries(surfaces)) {
      const own = uniforms(), mesh = new THREE.Mesh(geometry(), new THREE.ShaderMaterial({ ...glowing, side: vertex ? THREE.BackSide : THREE.DoubleSide, uniforms: own,
        vertexShader: vertex ?? 'varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}', fragmentShader: `${common}varying vec2 vUv;varying vec3 vN,vV;void main(){${fragment}}` }));
      if (!vertex) (mesh.material as THREE.ShaderMaterial).fragmentShader = (mesh.material as THREE.ShaderMaterial).fragmentShader.replace('varying vec3 vN,vV;', '');
      place(mesh); add(type, mesh, own);
    }
    // Voice ribbons: five bands around the performer, each a trace of the last second and a half of singing.
    const own = { ...uniforms(), uVoice: { value: this.voice } }, strip = new THREE.PlaneGeometry(1, 1, 180, 1), bands = new THREE.InstancedBufferGeometry();
    bands.index = strip.index; bands.setAttribute('position', strip.getAttribute('position')); bands.setAttribute('uv', strip.getAttribute('uv')); bands.instanceCount = 5;
    add('ribbons', new THREE.Mesh(bands, new THREE.ShaderMaterial({ ...glowing, side: THREE.DoubleSide, uniforms: own,
      vertexShader: `${common}uniform float uVoice[24];varying vec3 vColor;varying float vAlpha;varying vec2 vUv;
        void main(){float i=float(gl_InstanceID),u=uv.x,at=u*22.99;int k=int(at);float voice=mix(uVoice[k],uVoice[k+1],fract(at));
          float a=-u*3.9+uTime*.42+i*1.2566,r=1.42+.2*sin(u*6.+uTime*.7+i*2.)+voice*.12;
          vec3 p=vec3(cos(a)*r,.45+i*.44+sin(u*5.-uTime*.9+i*2.1)*.2+voice*sin(u*26.-uTime*3.+i)*.13,sin(a)*r*.85-.15);
          p.y+=(uv.y-.5)*(.03+voice*.1)*sin(min(1.,u*1.4)*3.14159);vUv=uv;vColor=mix(uC,uB,u)*(1.2+voice*.35);vAlpha=uPower*(.18+voice*.5)*pow(max(0.,sin(u*3.14159)),.7);
          gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);}`,
      fragmentShader: 'varying vec3 vColor;varying float vAlpha;varying vec2 vUv;void main(){float y=abs(vUv.y*2.-1.);gl_FragColor=vec4(vColor,vAlpha*smoothstep(1.,.2,y));}' })), own);
  }

  /** Pixels per world unit, one unit from the camera, in the pass being drawn: point sprites keep their real size. */
  pixels(pixels: number) { for (const type of this.playing) this.layers.get(type)!.uniforms.uPixels.value = pixels; }

  /** A preview is on: it runs on its own clock, song or no song. */
  get previewing() { return !!this.held; }

  /** Play one moment now, whatever the song is doing. */
  preview(type: string) { if (this.layers.has(type)) this.held = { type, from: performance.now() }; }

  update(plan: Moment[] | undefined, time: number, context: MomentContext, choices?: Record<string, boolean>) {
    for (const layer of this.layers.values()) layer.object.visible = false;
    this.dark = 0; this.heat = 0; this.clear = 0; this.playing.length = 0;
    if (context.power <= 0) return;
    if (plan) for (const moment of sampleMoments(plan, time)) if (choices?.[moment.type] !== false) this.show(moment, context);
    if (this.held) {
      const seconds = (performance.now() - this.held.from) / 1000, length = this.held.type === 'blackout' ? 1.6 : this.held.type === 'countdown' ? context.period * 4 : 5;
      if (seconds >= length) this.held = undefined;
      // Previews run on the wall clock, so they also play while the song is paused.
      else this.show({ type: this.held.type, time: 0, duration: length, strength: 1, variant: 1, beats: length / context.period, age: seconds, progress: seconds / length, envelope: Math.min(1, seconds / .25, (length - seconds) / .7) }, { ...context, time: context.time + seconds, beat: context.beat + seconds / context.period, gentle: false, power: Math.max(.7, context.power), voice: ago => Math.max(context.voice(ago), .55 + .45 * Math.sin((seconds - ago) * 5) * Math.sin((seconds - ago) * 1.7)) });
    }
  }

  private show(moment: ActiveMoment, context: MomentContext) {
    const layer = this.layers.get(moment.type), kind = momentCatalog.find(m => m.id === moment.type);
    if (!layer || context.gentle && !kind?.gentle) return;
    const power = moment.envelope * context.power * (context.reduced && !kind?.gentle ? .35 : 1);
    if (moment.type === 'blackout') this.dark = Math.max(this.dark, moment.envelope * Math.min(1, context.power * 1.4) * (context.reduced ? .4 : .92));
    if (moment.type === 'flames') { const since = context.reduced ? .6 : moment.age / context.period % 1; this.heat = Math.max(this.heat, power * Math.exp(-since * 1.9)); }
    if (power < .003) return;
    if (airborne.has(moment.type)) this.clear = Math.max(this.clear, Math.min(1, moment.envelope * 1.4));
    const u = layer.uniforms, count = moment.age / context.period;
    u.uTime.value = context.time; u.uAge.value = moment.age; u.uProgress.value = moment.progress; u.uPower.value = power; u.uFade.value = Math.min(1, moment.envelope * 1.6 / Math.max(.2, moment.strength)) * Math.min(1, context.power * 1.5);
    u.uBeat.value = context.beat; u.uCount.value = moment.type === 'countdown' ? moment.progress * 4 : count; u.uVariant.value = moment.variant; u.uKick.value = context.kick; u.uPeriod.value = context.period;
    if (moment.type === 'ribbons') for (let i = 0; i < this.voice.length; i++) this.voice[i] = context.voice(i * .065);
    layer.object.visible = true; this.playing.push(moment.type);
  }
}
