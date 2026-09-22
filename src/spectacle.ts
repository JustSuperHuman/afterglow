import * as THREE from 'three';
import { planShow, sampleShow } from './show.mjs';

export const environmentShader = `
varying vec2 vUv;
uniform float uTime,uEnergy,uWorld,uPrevious,uMix,uTension,uAspect;
uniform vec3 uA,uB;
float line(float x,float width){return exp(-abs(x)*width);}
vec3 world(float mode,vec2 p,float t){
  float r=length(p),a=atan(p.y,p.x),v=0.;
  vec3 c=vec3(0.);
  if(mode<.5){
    vec2 q=p;float n=0.;
    for(int i=0;i<5;i++){q=mat2(.8,.6,-.6,.8)*q*1.8+vec2(t*.3,-t*.2);n+=abs(sin(q.x)*sin(q.y))/pow(2.,float(i));}
    c=mix(uA,uB,sin(p.x*2.+n+t)*.5+.5)*(pow(n*.55,3.)*.45+exp(-r*2.)*.13);
  }else if(mode<1.5){
    for(int i=0;i<5;i++){
      float f=float(i),y=sin(p.x*2.3+t*.4+f*.7)*.24+sin(p.x*5.-t*.3)*.09+.2+f*.11;
      float curtain=line(p.y-y,7.+f*2.)*(.4+.6*pow(abs(sin(p.x*14.+f+t*.2)),3.));
      c+=mix(uA,uB,f/5.)*curtain*.16;
    }
  }else if(mode<2.5){
    float depth=1./max(.16,r),angle=a*6.3662;
    float rings=pow(.5+.5*cos(depth*5.-t*2.),24.);
    float rays=pow(.5+.5*cos(angle*6.28318),38.);
    c=mix(uA,uB,.5+.5*sin(depth+t*.2))*(rings*.24+rays*.12)*smoothstep(.14,.38,r)*exp(-r*.3);
  }else if(mode<3.5){
    vec2 q=vec2(p.x/(abs(p.y+.15)+.3),1./(abs(p.y+.15)+.3));
    vec2 grid=abs(fract(q*vec2(1.4,1.5)+vec2(0.,t*.25))-.5);
    float lattice=exp(-min(grid.x,grid.y)*85.);
    float arches=line(abs(p.x)-(.6+pow(abs(p.y-.2),2.)*.3),28.);
    c=mix(uA,uB,smoothstep(-1.,1.,p.y))*(lattice*.19+arches*.22)*smoothstep(.05,.2,abs(p.y+.15));
  }else if(mode<4.5){
    float radius=.6+sin(a*7.+t*.3)*.012;
    float corona=exp(-abs(r-radius)*10.)+pow(.5+.5*sin(a*31.+t*.5),8.)*exp(-abs(r-radius)*5.)*.4;
    c=mix(uA,uB,.5+.5*sin(a*2.+t*.2))*corona*.37;
    c*=smoothstep(radius-.05,radius+.025,r);
    c+=uB*line(p.y,35.)*exp(-abs(p.x)*.7)*.12;
  }else{
    vec2 q=p;float facets=0.;
    for(int i=0;i<4;i++){
      q=mat2(.866,.5,-.5,.866)*q;
      float f=float(i);facets+=line(abs(fract(q.x*(2.+f*.6)+t*.04)-.5)-.22,95.)*.12;
    }
    c=mix(uA,uB,.5+.5*sin(p.y*3.+p.x+t*.2))*facets*(.5+.5*sin(r*3.-t*.5));
  }
  // Keep a dark, readable pocket behind the performer.
  return c*(.6+uEnergy*.7)*(1.-exp(-r*r*7.)*.48)*(1.-uTension*.35);
}
void main(){vec2 p=(vUv-.5)*vec2(uAspect*2.,2.);float t=uTime*.3;
  vec3 c=mix(world(uPrevious,p,t),world(uWorld,p,t),uMix);
  gl_FragColor=vec4(c+vec3(.006,.008,.018),1.);
}`;

const material = (color: THREE.Color) => new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide });
const random = (n: number) => { const x = Math.sin(n * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); };
type Settings = { intensity: number; motion: number; effects: number; environment: string; quality: string };

/** Fixed GPU buffers and analytic cue lifetimes keep the show seekable. */
export class Spectacle {
  plan = planShow(undefined);
  state = sampleShow(this.plan, 0);
  gates: THREE.Mesh[] = [];
  beams: THREE.Mesh[] = [];
  floor: THREE.Mesh[] = [];
  sparks: THREE.Points;
  private dummy = new THREE.Object3D();
  comets: THREE.InstancedMesh;
  constructor(portal: THREE.Group, atmosphere: THREE.Group, geometry: THREE.Group, foreground: THREE.Group, private colors: THREE.Color[]) {
    const gateGeometry = new THREE.TorusGeometry(1, .009, 4, 6);
    for (let i = 0; i < 12; i++) {
      const mesh = new THREE.Mesh(gateGeometry, material(colors[i % 3]));
      mesh.position.set(0, 1.4, -3 - i * 1.1); portal.add(mesh); this.gates.push(mesh);
    }
    const beamGeometry = new THREE.PlaneGeometry(1, 1);
    // Tapered beams open away from the center and stay behind the performer.
    const vertices = beamGeometry.getAttribute('position');
    for (let i = 0; i < vertices.count; i++) { const y = vertices.getY(i) + .5; vertices.setXYZ(i, vertices.getX(i) * (.015 + y * .24), y, 0); }
    for (let i = 0; i < 16; i++) {
      const mesh = new THREE.Mesh(beamGeometry, material(colors[i % 3])); mesh.position.set(i % 2 ? 3 : -3, .05, -2.2); atmosphere.add(mesh); this.beams.push(mesh);
    }
    for (let i = 0; i < 4; i++) {
      const mesh = new THREE.Mesh(new THREE.RingGeometry(.94, 1, i % 2 ? 6 : 96), material(colors[i % 3]));
      mesh.rotation.x = -Math.PI / 2; mesh.position.y = .012 + i * .004; geometry.add(mesh); this.floor.push(mesh);
    }
    const count = 2400, positions = new Float32Array(count * 3), seeds = new Float32Array(count);
    for (let i = 0; i < count; i++) { seeds[i] = random(i); positions[i * 3] = random(i + count); positions[i * 3 + 1] = random(i + count * 2); positions[i * 3 + 2] = random(i + count * 3); }
    const particleGeometry = new THREE.BufferGeometry(); particleGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3)); particleGeometry.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 1));
    this.sparks = new THREE.Points(particleGeometry, new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      uniforms: { uProgress: { value: 0 }, uPower: { value: 0 }, uVariant: { value: 0 }, uMotion: { value: 1 }, uPixel: { value: 1 }, uA: { value: colors[0] }, uB: { value: colors[2] } },
      vertexShader: `attribute float aSeed;uniform float uProgress,uPower,uVariant,uMotion,uPixel;varying float vAlpha,vSeed;
        void main(){float a=position.x*6.28318+uVariant;float h=position.y*2.-1.;float spread=sqrt(1.-h*h);float age=uProgress;
          vec3 dir=vec3(cos(a)*spread,h,sin(a)*spread);
          float speed=2.+position.z*5.;vec3 p=vec3(0.,1.5,-2.);
          p+=dir*(.2+age*speed*uMotion);p.y-=age*age*1.5*uMotion;
          vec4 mv=modelViewMatrix*vec4(p,1.);gl_Position=projectionMatrix*mv;
          gl_PointSize=clamp((18.+aSeed*20.)*uPixel/max(1.,-mv.z),1.,8.);
          vAlpha=uPower*(1.-age)*(.3+aSeed*.7);vSeed=aSeed;}`,
      fragmentShader: 'uniform vec3 uA,uB;varying float vAlpha,vSeed;void main(){float r=length(gl_PointCoord-.5)*2.;if(r>1.)discard;gl_FragColor=vec4(mix(uA,uB,vSeed)*1.7,pow(1.-r,2.)*vAlpha);}'
    }));
    this.sparks.frustumCulled = false; foreground.add(this.sparks);
    this.comets = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 6, 4), material(colors[2]), 32); this.comets.frustumCulled = false; foreground.add(this.comets);
  }
  setAnalysis(data: any) { this.plan = planShow(data); }

  update(time: number, frame: any, settings: Settings, pixelRatio: number) {
    this.state = sampleShow(this.plan, time, settings.environment);
    const state = this.state, t = time * settings.motion, energy = frame?.motionEnergy ?? .3;
    const power = settings.effects * settings.intensity * (settings.motion < .5 ? .3 : 1);
    const strongest = (type: string) => state.active.filter(e => e.type === type).sort((a, b) => b.envelope - a.envelope)[0];
    const fan = strongest('fan'), burst = strongest('burst'), floor = strongest('floor'), comet = strongest('comet'), riser = strongest('riser');
    const worldWeight = (world: number) => (state.previous === world ? 1 - state.mix : 0) + (state.world === world ? state.mix : 0);
    const architecture = worldWeight(2) + worldWeight(3) + worldWeight(5) * .6;
    this.gates.forEach((mesh, i) => {
      const mat = mesh.material as THREE.MeshBasicMaterial;
      mat.color.copy(this.colors[i % 3]); mat.opacity = architecture * (.12 + energy * .15) * settings.intensity;
      mesh.visible = mat.opacity > .005;
      mesh.position.set(0, 0, -i * 1.25);
      mesh.scale.setScalar(2.6 + i * .28 + Math.sin(t * .22 - i * .22) * .16);
      mesh.rotation.z = Math.sin(t * .08) * .18 + i * (.08 * worldWeight(5) + .015);
    });
    this.beams.forEach((mesh, i) => {
      const mat = mesh.material as THREE.MeshBasicMaterial;
      const sweep = fan ? Math.sin(fan.progress * Math.PI) : 0;
      mat.color.copy(this.colors[(i + (fan?.variant ?? 0)) % 3]);
      mat.opacity = ((fan?.envelope ?? 0) * .18 + (riser?.envelope ?? 0) * .08) * power;
      mesh.visible = mat.opacity > .002;
      mesh.rotation.z = (i % 2 ? 1 : -1) * (.12 + Math.floor(i / 2) * .12 + sweep * .35 * settings.motion);
      mesh.scale.set(1, 6 + (riser?.progress ?? 0) * 3, 1);
    });
    this.floor.forEach((mesh, i) => {
      const progress = Math.max(0, (floor?.progress ?? 0) - i * .08);
      const mat = mesh.material as THREE.MeshBasicMaterial; mat.color.copy(this.colors[i % 3]);
      mat.opacity = (floor?.envelope ?? 0) * (1 - progress) * .6 * power;
      mesh.visible = mat.opacity > .002;
      mesh.scale.setScalar(.5 + progress * (5 + i) * settings.motion);
      mesh.rotation.z = i * .3 + t * .08;
    });
    const uniforms = (this.sparks.material as THREE.ShaderMaterial).uniforms;
    uniforms.uProgress.value = burst?.progress ?? 0; uniforms.uPower.value = (burst?.envelope ?? 0) * power;
    uniforms.uVariant.value = burst?.variant ?? 0; uniforms.uMotion.value = settings.motion; uniforms.uPixel.value = pixelRatio;
    this.sparks.visible = uniforms.uPower.value > .001;
    this.sparks.geometry.setDrawRange(0, settings.quality === 'balanced' ? 1200 : 2400);
    const cometMat = this.comets.material as THREE.MeshBasicMaterial;
    cometMat.color.copy(this.colors[2]); cometMat.opacity = (comet?.envelope ?? 0) * .7 * power; this.comets.visible = cometMat.opacity > .002;
    for (let i = 0; i < 32; i++) {
      const age = Math.max(0, (comet?.progress ?? 0) - (i % 8) * .025), side = i < 16 ? -1 : 1;
      this.dummy.position.set(side * (2 + age * 5 * settings.motion), 1 + Math.sin(age * Math.PI) * 3 + Math.floor(i / 8) * .35, -3 - random(i) * 3);
      this.dummy.rotation.set(0, 0, side * (Math.PI * .3 - age));
      this.dummy.scale.set(.02 + (1 - i % 8 / 8) * .025, .12 + age * .25, .025); this.dummy.updateMatrix(); this.comets.setMatrixAt(i, this.dummy.matrix);
    }
    this.comets.instanceMatrix.needsUpdate = true;
    return this.state;
  }
}
