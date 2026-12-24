import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { World, library, musicUniforms, plainFloor, portalVertex, scenerySet, writeHistory, type FloorLook } from './world-kit';
import { classicWorlds } from './worlds-classic';
import { retroSets } from './worlds-retro';
import type { Pipeline } from './pipeline';

/** Where the portal stands, and how wide it opens. */
export const portalAt = { x: 0, y: 1.42, z: -2.5, radius: 2.3 };
type Show = { world: number; previous: number; mix: number };
export type SceneryInput = {
  show: Show; time: number; animated: number; beat: number; clock: number; period: number; data: any; frame: any;
  kick: number; retroKick: number; snare: number; energy: number; bass: number; treble: number; tension: number; release: number; impact: number; dark: number; motion: number; intensity: number;
  /** Fan and riser events light the beams. */
  fan: number; sweep: number; fanTurn: number; riser: number; rise: number;
  amount: { portal: number; bars: number; crystals: number; loops: number; floor: number }; overlay: boolean; rings: number;
};

/** Seen from behind the glass or across the stage: ten worlds, the gate to them, and the floor they are mirrored in. */
export class Scenery {
  readonly music; readonly worlds: World[]; readonly rich = [new THREE.Color(), new THREE.Color(), new THREE.Color()];
  /** Centre (xy), depth (z) and radius (w) of the opening. */
  readonly portal = { value: new THREE.Vector4(portalAt.x, portalAt.y, portalAt.z, 0) };
  readonly gate = new THREE.Group(); readonly floor: THREE.Mesh; readonly gems: THREE.Mesh; readonly beams: THREE.Mesh; readonly ribbons: THREE.Mesh; readonly dust: THREE.Points;
  current = 0; private overlay = false; private active: World[] = []; private last = 0; private skyBudget = 5e5;
  private mask: THREE.Mesh; private frame = { value: new THREE.Matrix4() }; private view = { value: new THREE.Matrix4() }; private crop = new THREE.Matrix4(); private point = new THREE.Vector4(); private sky = { value: null as THREE.Texture | null };
  private own: Record<string, THREE.IUniform>; readonly pixels = { value: 1000 };

  constructor(private renderer: THREE.WebGLRenderer, private pipeline: Pipeline, private palette: THREE.Color[]) {
    this.music = musicUniforms(this.rich);
    const triangle = new THREE.BufferGeometry(); triangle.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    const disc = new THREE.CircleGeometry(1, 128), place = { uFrame: this.frame, uView: this.view, uPortal: this.portal };
    this.worlds = [...classicWorlds, ...retroSets].map((options, i) => new World(i, this.music, options, triangle, disc, place));
    this.mask = new THREE.Mesh(disc, new THREE.ShaderMaterial({ name: 'portal mask', uniforms: { uPortal: this.portal }, vertexShader: portalVertex, fragmentShader: 'void main(){gl_FragColor=vec4(0.);}', colorWrite: false, depthWrite: false, depthTest: false, stencilWrite: true, stencilRef: 1, stencilZPass: THREE.ReplaceStencilOp }));
    this.mask.frustumCulled = false; this.mask.renderOrder = -2000; this.mask.visible = false;
    const own = this.own = { ...this.music, uClipZ: { value: 1e6 }, uShow: { value: 1 }, tSky: this.sky, uPortal: this.portal, uOpen: { value: 0 }, uOverlay: { value: 0 }, uAmount: { value: 0 }, uPixels: this.pixels,
      tMirror: { value: pipeline.mirror.texture }, uSize: { value: new THREE.Vector2(1, 1) }, uFloor: { value: new THREE.Vector4(3.5, .3, 0, 0) }, uMirror: { value: .8 }, uRings: { value: 0 }, uFan: { value: new THREE.Vector4() }, uFanTurn: { value: 0 }, uLoops: { value: 0 }, uFade: { value: 1 } } as Record<string, THREE.IUniform>;
    // Uniforms with their own strength, for sets that come and go separately.
    const amounts = (name: string) => { const mine = { ...own, uAmount: { value: 0 } }; this.amounts[name] = mine.uAmount; return mine; };
    const metal = `uniform vec4 uPortal;uniform float uOpen,uOverlay,uAmount;
      vec3 titanium(vec3 N,vec3 V,float grain){vec3 R=reflect(-V,N);float F=pow(1.-max(0.,dot(N,V)),4.),strip=smoothstep(.12,.0,abs(R.y-.55))*.9+smoothstep(.05,.0,abs(R.x+.62))*.5;return vec3(.016,.017,.022)*(1.+N.y)+(skyAt(R)*.8+mix(uA,vec3(1.),.7)*strip*.32)*(.30+.7*F)*grain;}`;

    // The gate: a ring of machined blocks that pump outward with the spectrum, bass at its foot.
    this.gate.add(scenerySet(amounts('gate'), { name: 'gate blocks', count: 72, functions: metal, geometry: new RoundedBoxGeometry(1, 1, 1, 3, .13),
      place: `float a=(id+.5)/72.*6.28318-1.5708,side=abs(mod(id+36.,72.)-36.)/36.,level=heard(side,0.),on=smoothstep(0.,1.,clamp(uOpen*1.5-h11(id)*.5,0.,1.));float reach=level*level*.62+uKick*.05;
        vec3 q=p*vec3(uPortal.w*.0755,.13+reach,.36)*on;float r=uPortal.w*1.045+.065+reach*.5+q.y+(1.-on)*.8;float c0=cos(a),s0=sin(a);p=vec3(uPortal.x+c0*r-s0*q.x,uPortal.y+s0*r+c0*q.x,uPortal.z+q.z);n=normalize(vec3(c0*n.y-s0*n.x,s0*n.y+c0*n.x,n.z));vData=vec4(side,level,id,reach);`,
      shade: `c=titanium(N,V,1.);float slit=smoothstep(.10,.05,abs(vLocal.x))*step(.44,vLocal.z)*smoothstep(-.42,-.30,vLocal.y)*smoothstep(.42,.30,vLocal.y),inner=smoothstep(-.40,-.5,vLocal.y),cap=smoothstep(.40,.5,vLocal.y);
        vec3 hue=mix(uB,uC,vData.x);c+=hue*(slit*(.5+vData.y*4.2)+inner*(1.5+uKick*2.+uImpact*4.)+cap*vData.y*vData.y*5.);fog=0.;` }));
    // The rim of light the world pours out of.
    this.gate.add(scenerySet(amounts('gate2'), { name: 'gate rim', additive: true, order: 6, functions: metal, geometry: new THREE.TorusGeometry(1, .5, 14, 220),
      place: `vec2 dir=normalize(position.xy);float thick=.015+.010*uKick+.02*uImpact;p=vec3(dir*(uPortal.w*1.012+(length(position.xy)-1.)*2.*thick)+uPortal.xy,uPortal.z+.02+position.z*2.*thick);vData=vec4(atan(dir.y,dir.x),0.,0.,0.);`,
      shade: `float run=noise(vec3(cos(vData.x)*2.4,sin(vData.x)*2.4,uTime*.9));c=mix(mix(uA,uC,run),vec3(1.),.35)*(1.5+run*2.2+uKick*2.4+uImpact*5.)*smoothstep(.02,.2,uOpen);fog=0.;` }));
    // Two gimbals, thin and precise, turning on their own axes.
    const band = new THREE.LatheGeometry([[-.02, -.055], [.02, -.055], [.02, .055], [-.02, .055], [-.02, -.055]].map(([x, y]) => new THREE.Vector2(1 + x * .5, y * .5)), 200); band.rotateX(Math.PI / 2);
    this.gate.add(scenerySet(amounts('gate3'), { name: 'gimbals', count: 2, functions: metal, geometry: band,
      place: `float k=id,s=uPortal.w*(1.27+k*.13)+(1.-uOpen)*.6*k;float a=uTime*(.21-k*.36)+k*1.9+uRelease*.6,b=.30+.16*sin(uTime*.17+k*2.)+k*.12;p.xy*=s;p.z*=2.2;p.yz=rot(b)*p.yz;n.yz=rot(b)*n.yz;p.xz=rot(sin(a)*.55)*p.xz;n.xz=rot(sin(a)*.55)*n.xz;p.xy=rot(a*.5)*p.xy;n.xy=rot(a*.5)*n.xy;p*=smoothstep(.1+k*.2,.6+k*.2,uOpen);p+=vec3(uPortal.xy,uPortal.z-.05);if(uOpen<.05)p.y-=90.;vData=vec4(k,a,0.,0.);`,
      shade: `float ang=atan(vLocal.y,vLocal.x)/6.28318;c=titanium(N,V,1.2);float tick=smoothstep(.10,.06,abs(fract(ang*180.)-.5))*step(.35,abs(vLocal.z)*40.),major=smoothstep(.06,.03,abs(fract(ang*12.)-.5));float comet=pow(fract(ang-vData.y*.3+vData.x*.5),14.);
        c+=mix(uC,uB,vData.x)*(tick*.16+major*.7+comet*3.2);fog=0.;` }));

    // Glass gems drifting around the stage.
    this.gems = scenerySet(amounts('gems'), { name: 'gems', count: 64, flat: true, transparent: true, order: 3, functions: `uniform float uAmount,uOverlay;vec3 bent(vec3 V,vec3 N,float k){return vec3(skyAt(refract(-V,N,1./(k-.04))).r,skyAt(refract(-V,N,1./k)).g,skyAt(refract(-V,N,1./(k+.05))).b);}`, geometry: new THREE.OctahedronGeometry(1, 0),
      place: `float a=seed.x*6.28318+uTime*.05*(mod(id,2.)*2.-1.),r=3.4+seed.y*6.2,k=smoothstep(0.,.25,uAmount-seed.w*.8);vec3 ax=normalize(seed.zwx-.5);float s=uTime*(.12+seed.z*.2)+seed.x*30.,c=cos(s);p*=vec3(.72,1.22,.72);p=p*c+cross(ax,p)*sin(s)+ax*dot(ax,p)*(1.-c);
        p*=(.05+pow(seed.w,3.)*.24)*k*(1.+uKick*.14);p+=vec3(cos(a)*r,1.6+sin(a)*r*.62+sin(uTime*.4+seed.y*20.)*.12,-2.9-seed.z*7.);vData=vec4(seed.x,seed.w,k,0.);`,
      shade: `float F=.05+.95*pow(1.-max(0.,dot(N,V)),3.4);vec3 hue=tone(vData.x+uTime*.01),R=reflect(-V,N);float glint=pow(max(0.,dot(R,normalize(vec3(-.35,.75,.56)))),46.);
        vec3 body=bent(V,N,1.45)*1.35+hue*.035,shine=(skyAt(R)*.9+hue*.32)*F+vec3(1.)*glint*2.2+hue*.10*pow(max(0.,dot(N,normalize(vec3(.4,.6,.5)))),2.);c=body*(1.-uOverlay*.8)+shine;alpha=mix(1.,clamp(.14+F*.6+glint,0.,1.),uOverlay);fog=.004;` });
    (this.gems.material as THREE.ShaderMaterial).depthWrite = true;

    // Moving heads: soft cones of light with smoke turning in them.
    this.beams = scenerySet(amounts('beams'), { name: 'beams', count: 16, additive: true, double: true, order: 5, functions: 'uniform vec4 uFan;uniform float uFanTurn;', geometry: new THREE.PlaneGeometry(1, 1, 1, 6),
      place: `float side=mod(id,2.)<.5?-1.:1.,k=floor(id*.5),y=position.y+.5;float a=side*-1.*(.10+k*.115+uFan.y*.36*uMotion)*1.;float reach=8.+uFan.w*3.;vec3 from=vec3(side*3.6,.03,-2.75),dir=normalize(vec3(sin(a)*-1.,cos(a),-.10*k*.4));vec3 at=from+dir*y*reach,face=normalize(cross(dir,normalize(cameraPosition-at)));p=at+face*position.x*(.05+y*1.15);n=vec3(0.,0.,1.);vData=vec4(k,y,position.x*2.,mod(id+uFanTurn,3.));`,
      shade: `float x=abs(vData.z),core=exp(-x*x*5.5)*smoothstep(1.,.65,x),smoke=.35+1.*fbm(P*vec3(.9,.7,.9)+vec3(uTime*.12,-uTime*.10,0.));vec3 hue=vData.w<1.?uA:vData.w<2.?uB:uC;c=hue*core*smoke*(uFan.x+uFan.z*.5)*exp(-vData.y*1.5)*(1.-vData.y)*1.15+vec3(1.)*exp(-x*x*70.)*exp(-vData.y*3.)*(uFan.x+uFan.z*.4)*.22;fog=0.;` });

    this.floor = this.makeFloor(own);
    this.ribbons = this.makeRibbons(own); this.dust = this.makeDust(own);
    for (const mesh of [this.floor, this.ribbons, this.dust]) { mesh.frustumCulled = false; mesh.matrixAutoUpdate = false; }
  }
  private amounts: Record<string, { value: number }> = {};
  /** Everything behind the dancers, by the layer that switches it. */
  attach(layers: { portal: THREE.Group; geometry: THREE.Group; atmosphere: THREE.Group; orbit: THREE.Group; foreground: THREE.Group }) {
    layers.portal.add(this.gate); layers.geometry.add(this.floor, this.gems); layers.atmosphere.add(this.mask, this.beams, ...this.worlds.map(world => world.group)); layers.orbit.add(this.ribbons); layers.foreground.add(this.dust);
  }

  private makeFloor(uniforms: Record<string, THREE.IUniform>) {
    const plane = new THREE.PlaneGeometry(2, 2); plane.rotateX(-Math.PI / 2);
    return Object.assign(new THREE.Mesh(plane, new THREE.ShaderMaterial({ name: 'floor', uniforms, transparent: true, depthWrite: false, premultipliedAlpha: true, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
      vertexShader: 'varying vec3 vWorld;uniform vec4 uFloor;void main(){vec3 p=position*uFloor.x*1.06;vWorld=p;gl_Position=projectionMatrix*viewMatrix*vec4(p,1.);}',
      fragmentShader: `varying vec3 vWorld;${library}uniform sampler2D tMirror;uniform vec2 uSize;uniform vec4 uFloor;uniform float uMirror,uRings,uOverlay,uFade;
        vec4 mirrored(vec2 uv,float blur){vec4 sum=vec4(0.);float total=0.;for(int i=0;i<9;i++){float f=float(i),a=f*2.39996,r=sqrt((f+.5)/9.);vec2 o=vec2(cos(a),sin(a)*2.1)*r*blur;float w=1.-r*.5;sum+=texture2D(tMirror,clamp(uv+o,0.001,.999))*w;total+=w;}return sum/total;}
        void main(){vec3 P=vWorld,V=cameraPosition-P;float far=length(V);V/=far;float r=length(P.xz);vec2 uv=gl_FragCoord.xy/uSize;uv.x=1.-uv.x;
          vec2 wave=vec2(0.);if(uFloor.z>0.){vec3 q=vec3(P.xz*vec2(.55,2.2),uTime*.35);wave=(noise4(q).xy-.5+(noise4(q*2.7).xy-.5)*.5)*uFloor.z*vec2(.010,.030)*smoothstep(60.,4.,far);}
          float grain=noise(vec3(P.xz*3.,7.))*.6+noise(vec3(P.xz*13.,2.))*.4,blur=uFloor.y*(.012+.012*grain)*smoothstep(26.,3.,far);
          vec4 m=mirrored(uv+wave,blur);float F=mix(.30,1.,pow(1.-max(0.,V.y),3.));
          // Rings of light answer the beat around the dancer's mark.
          float rings=0.;for(int i=0;i<4;i++){float at=.92+float(i)*.56+uRelease*.12;rings+=smoothstep(.016,.004,abs(r-at))*(.45+.55*sin(uTime*1.5-float(i)));}
          vec3 light=mix(uA,uC,smoothstep(.6,3.,r))*rings*uRings*(.55+uKick*1.2);
          if(uOverlay>.5){
            // On the desktop the floor is a sheet of glass: only what it mirrors can be seen.
            float fade=exp(-r*r*.42)*uMirror*.46*uFade;vec3 c=m.rgb*fade+light*.8*uFade;gl_FragColor=vec4(c,clamp(m.a*fade+max(light.r,max(light.g,light.b))*.5*uFade,0.,1.));return;}
          vec3 base=vec3(.0045,.0045,.0075)*(.6+.8*grain);
          if(uFloor.w>.01){vec2 g=P.xz/.58,i=floor(g),f=abs(fract(g)-.5);float t=uClock*.7854,v=sin(i.x*.9+t)+sin(i.y*1.1-t)+sin((i.x+i.y)*.7+t*2.);v=floor(fract(v*.125+.5+uClock*.125)*6.)/6.;float cell=smoothstep(.47,.43,max(f.x,f.y));base+=tone(v+uClock*.03125)*cell*(.04+v*v*.55*(.7+uKick*.7))*(.7+.3*exp(-dot(f,f)*8.))*uFloor.w;}
          vec3 c=base+m.rgb*F*uMirror*(.75+.25*grain)+light;
          float edge=smoothstep(uFloor.x,uFloor.x-.012*(1.+far*.1),r);if(uFloor.x<30.){c+=mix(uC,uB,.5+.5*sin(uTime*.4))*smoothstep(.055,.0,abs(r-uFloor.x+.05))*(.9+uKick*1.6);}else c=mix(c,skyAt(vec3(-V.x,max(.012,V.y),-V.z))*mix(.8,1.,F)*uMirror*.92,smoothstep(20.,50.,far));
          gl_FragColor=vec4(c*(1.-uDark),1.)*edge;}` })), { name: 'floor', renderOrder: 2 });
  }

  private makeRibbons(uniforms: Record<string, THREE.IUniform>) {
    const strip = new THREE.PlaneGeometry(1, 1, 240, 1), geometry = new THREE.InstancedBufferGeometry(); geometry.index = strip.index; geometry.setAttribute('position', strip.getAttribute('position')); geometry.setAttribute('uv', strip.getAttribute('uv')); geometry.instanceCount = 3;
    // Silk made of light: each ribbon turns over as it goes, thin where it is edge-on.
    return Object.assign(new THREE.Mesh(geometry, new THREE.ShaderMaterial({ name: 'ribbons', uniforms, side: THREE.DoubleSide, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, forceSinglePass: true,
      vertexShader: `${library}varying vec2 vUv;varying float vTurn;varying float vId;
        vec3 path(float u,float i){float a=u*6.28318+uTime*.16*(i-.7)+i*2.1,r=2.35+sin(a*3.+uTime*.2+i)*.24+uEnergy*.22+uRelease*.3;return vec3(cos(a)*r,1.35+sin(a)*r*.60+sin(a*2.+i)*.12,-1.45+sin(a*2.+i*1.7)*1.35);}
        void main(){float i=float(gl_InstanceID),u=uv.x;vec3 p=path(u,i),d=normalize(path(u+.002,i)-p),v=normalize(cameraPosition-p),side=normalize(cross(d,v)),up=cross(side,d);float turn=u*18.85+uTime*.5+i*2.;float level=heard(fract(u*2.),0.);
          p+=(side*cos(turn)+up*sin(turn))*(uv.y-.5)*(.022+uEnergy*.03+level*.075);vUv=uv;vTurn=cos(turn);vId=i;gl_Position=projectionMatrix*viewMatrix*vec4(p,1.);}`,
      fragmentShader: `${library}uniform float uLoops;varying vec2 vUv;varying float vTurn,vId;void main(){float y=abs(vUv.y*2.-1.),level=heard(fract(vUv.x*2.),0.),threads=.80+.20*sin(vUv.y*15.);float run=pow(fract(vUv.x-uBeat*.125+vId*.33),7.);
        vec3 c=mix(uC,uB,fract(vUv.x+vId*.3))*(.55+level*1.3+run*3.4)*threads*(.35+.65*abs(vTurn));gl_FragColor=vec4(c*(1.-uDark),smoothstep(1.,.86,y)*uLoops*pow(max(0.,sin(vUv.x*3.14159)),.3)*.8);}` })), { name: 'ribbons' });
  }

  private makeDust(uniforms: Record<string, THREE.IUniform>) {
    const count = 1900, geometry = new THREE.BufferGeometry(), seeds = new Float32Array(count * 4); for (let i = 0; i < seeds.length; i++) { const x = Math.sin((i + 1) * 127.1 + 311.7) * 43758.5453; seeds[i] = x - Math.floor(x); }
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(count * 3), 3)); geometry.setAttribute('seed', new THREE.BufferAttribute(seeds, 4));
    // Dust through a real lens: sharp where the dancer stands, soft discs close to the camera.
    return Object.assign(new THREE.Points(geometry, new THREE.ShaderMaterial({ name: 'dust', uniforms, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      vertexShader: `attribute vec4 seed;${library}uniform float uPixels,uOverlay;varying vec3 vColor;varying float vAlpha,vSoft;
        void main(){vec3 p=vec3((seed.x-.5)*26.,mod(seed.y*15.+uTime*(.05+seed.w*.12),15.)-5.5,-12.+seed.z*17.6);p.x+=sin(uTime*.12+seed.w*40.)*.6;p.z+=cos(uTime*.09+seed.x*30.)*.4;p.xy+=normalize(p.xy-vec2(0.,1.4)+1e-4)*(uImpact*.9+uRelease*.25)/(1.+dot(p,p)*.03);
          vec4 mv=viewMatrix*vec4(p,1.);gl_Position=projectionMatrix*mv;float far=max(.3,-mv.z),blur=abs(1./far-1./6.4)*.095,core=.008+seed.w*seed.w*.020,size=core+blur;
          gl_PointSize=min(size*uPixels/far*2.,uPixels*.09);float spread=core*core/(size*size);vSoft=clamp(blur/size,0.,1.);vAlpha=clamp(spread*2.,0.010,1.)*(1.-vSoft*.45)*(.35+.65*seed.w)*(.55+.45*sin(uTime*(.5+seed.x)+seed.y*60.))*(.75+uTreble*1.1)*smoothstep(.35,1.1,far);if(far<.45)vAlpha=0.;
          // Over someone's desktop it stays around the dancer, and nothing drifts up to the glass.
          vAlpha*=mix(1.,smoothstep(4.4,1.6,length(p.xy-vec2(0.,1.4)))*step(.45,seed.x)*(1.-vSoft*.9),uOverlay);if(vAlpha<.004)gl_Position=vec4(2.,2.,2.,1.);vColor=mix(tone(seed.x),vec3(1.),.35)*1.7;}`,
      fragmentShader: 'varying vec3 vColor;varying float vAlpha,vSoft;void main(){float r=length(gl_PointCoord-.5)*2.;if(r>1.)discard;float disc=smoothstep(1.,.82,r)*(.75+.35*smoothstep(.5,.95,r)),spark=exp(-r*r*5.);gl_FragColor=vec4(vColor,mix(spark,disc,vSoft)*vAlpha);}' })), { name: 'dust' });
  }

  setOverlay(overlay: boolean) {
    this.overlay = overlay; this.own.uOverlay.value = overlay ? 1 : 0; this.mask.visible = overlay; this.music.uClipZ.value = overlay ? portalAt.z + .02 : 1e6;
    for (const world of this.worlds) {
      world.backdrop.visible = !overlay; world.window.visible = overlay;
      // Through the portal, scenery shows only inside its opening.
      for (const set of world.sets) { const material = set.material as THREE.ShaderMaterial; material.stencilWrite = overlay; material.stencilRef = 1; material.stencilFunc = overlay ? THREE.EqualStencilFunc : THREE.AlwaysStencilFunc; }
    }
  }
  /** Size the soft layers for this view; through the portal they only cover its opening. */
  resize(width: number, height: number, quality: string, frame?: { width: number; height: number }) {
    this.skyBudget = quality === 'balanced' ? 1.6e5 : quality === 'high' ? 3.4e5 : 9e5;
    const area = this.overlay && frame ? { w: frame.height * .86, h: frame.height * .86 } : { w: width, h: height };
    for (const world of this.worlds) { const scale = Math.min(.62 * Math.min(1.5, world.detail), Math.sqrt(this.skyBudget * world.detail ** 2 / (area.w * area.h))); world.sky.setSize(Math.max(16, Math.round(area.w * scale)), Math.max(16, Math.round(area.h * scale))); }
    this.own.uSize.value.set(this.pipeline.world.width, this.pipeline.world.height);
  }
  /** Get worlds ready one at a time, the wanted one first. */
  async prepare(first: number, compile: (object: THREE.Object3D) => Promise<unknown>) { await this.worlds[first].prepare(compile); this.last = first; }
  async prepareRest(compile: (object: THREE.Object3D) => Promise<unknown>, breathe: () => Promise<unknown>) { for (const world of this.worlds) { if (!world.ready) { await breathe(); await world.prepare(compile); } } }
  get prepared() { return this.worlds.filter(world => world.ready).length; }

  update(input: SceneryInput) {
    const { music, own } = this, m = music, { show } = input;
    this.palette.forEach((color, i) => { // Deeper than the palette's pastels: scenery is lit by these, not painted with them.
      const top = Math.max(color.r, color.g, color.b, 1e-4), rich = this.rich[i]; rich.setRGB(top * (color.r / top) ** 1.75, top * (color.g / top) ** 1.75, top * (color.b / top) ** 1.75); });
    const reduced = input.motion < .5 ? .35 : 1;
    m.uTime.value = input.animated; m.uBeat.value = input.motion < .5 ? input.beat * .25 : input.beat; m.uClock.value = input.clock; m.uEnergy.value = input.energy; m.uBass.value = input.bass * reduced; m.uTreble.value = input.treble * reduced; m.uSnare.value = input.snare * reduced;
    m.uTension.value = input.tension; m.uRelease.value = input.release; m.uImpact.value = input.impact * reduced; m.uDark.value = input.dark * .94; m.uMotion.value = input.motion;
    // A world still compiling never holds up the picture: the last one stays until it is ready.
    const known = (index: number) => this.worlds[index]?.ready ? index : this.last, now = known(show.world), before = known(show.previous), mix = now === before ? 1 : show.mix; this.current = now; if (mix >= 1) this.last = now;
    m.uKick.value = (now > 5 ? input.retroKick : input.kick * reduced);
    writeHistory(music, input.data, input.time, input.period, input.intensity * reduced, input.frame);
    for (const world of this.active) world.group.visible = false; this.active.length = 0;
    const enter = (index: number, amount: number, blend: number, order: number) => { const world = this.worlds[index]; if (!world.ready) return; world.group.visible = true; world.show.value = amount; world.blend.value = blend; world.backdrop.renderOrder = world.window.renderOrder = order; this.active.push(world); };
    if (now !== before && mix < 1) enter(before, 1 - mix, 1, -1001); enter(now, mix, now === before ? 1 : mix, -1000);
    this.sky.value = this.worlds[now].sky.texture;
    // The ground belongs to the world; between two of them it is somewhere in between.
    const a = this.worlds[before].floor, b = this.worlds[now].floor, blend = (key: keyof FloorLook) => a[key] + (b[key] - a[key]) * mix;
    own.uFloor.value.set(input.overlay ? 3.1 : Math.exp(Math.log(a.radius) + (Math.log(b.radius) - Math.log(a.radius)) * mix), blend('rough'), blend('ripple') * reduced, blend('tiles')); own.uMirror.value = blend('mirror') * (input.overlay ? .9 : 1); own.uRings.value = input.rings;
    own.uFade.value = Math.min(1, input.intensity * 1.4);
    // The portal breathes with the song: a small ring for the quiet parts, wide open on the drop.
    const amount = input.amount.portal, open = Math.min(1, Math.max(0, amount)) ** .62, pulse = 1 + (input.kick * .012 + input.impact * .10 + input.release * .06 - input.tension * .13) * reduced;
    this.portal.value.w = portalAt.radius * open * pulse * (1 - input.dark * .2); own.uOpen.value = Math.min(1, amount * 2.2);
    for (const name of ['gate', 'gate2', 'gate3']) this.amounts[name].value = amount; this.gate.visible = amount > .02;
    this.amounts.gems.value = input.amount.crystals; this.gems.visible = input.amount.crystals > .02; own.uLoops.value = input.amount.loops; this.ribbons.visible = input.amount.loops > .01;
    own.uFan.value.set(input.fan, input.sweep, input.riser, input.rise); own.uFanTurn.value = input.fanTurn; this.beams.visible = input.fan + input.riser > .004;
  }

  /** Draw each active world's soft layer, before anything that looks through it or at its reflection. */
  renderSkies(camera: THREE.PerspectiveCamera) {
    const { renderer } = this, look = this.music.uSkyMatrix.value.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    if (this.overlay) {
      let left = 1e9, right = -1e9, low = 1e9, high = -1e9; const wide = portalAt.radius * 1.2;
      for (let i = 0; i < 24; i++) { const a = i / 24 * Math.PI * 2, p = this.point.set(portalAt.x + Math.cos(a) * wide, portalAt.y + Math.sin(a) * wide, portalAt.z, 1).applyMatrix4(look), x = p.x / p.w, y = p.y / p.w; left = Math.min(left, x); right = Math.max(right, x); low = Math.min(low, y); high = Math.max(high, y); }
      const sx = 2 / (right - left), sy = 2 / (high - low); look.premultiply(this.crop.set(sx, 0, 0, -(left + right) / 2 * sx, 0, sy, 0, -(low + high) / 2 * sy, 0, 0, 1, 0, 0, 0, 0, 1));
    }
    this.frame.value.copy(look).invert();
    for (const world of this.active) { renderer.setRenderTarget(world.sky); renderer.render(world.soft, camera); }
  }
  /** Called before each pass with that pass's camera and pixel size. */
  pass(name: 'mirror' | 'world' | 'hero' | 'air', pixels: number, camera: THREE.Camera) {
    const mirror = name === 'mirror'; this.pixels.value = pixels; this.music.uMirrored.value = mirror ? 1 : 0;
    if (mirror) this.view.value.copy(this.pipeline.belowRays); else if (name === 'world') this.view.value.multiplyMatrices(camera.matrixWorld, camera.projectionMatrixInverse);
    this.floor.visible = !mirror; this.beams.visible = !mirror && this.own.uFan.value.x + this.own.uFan.value.z > .004; if (this.overlay) { this.gems.visible = !mirror && this.amounts.gems.value > .02; for (const world of this.active) world.group.visible = !mirror; }
  }
}
export { plainFloor };
