import * as THREE from 'three';
import { planShow, sampleShow } from './show.mjs';

const material = (color: THREE.Color) => new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide, forceSinglePass: true });
const random = (n: number) => { const x = Math.sin(n * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); };
type Settings = { intensity: number; motion: number; effects: number; environment: string; quality: string };

/** Fixed GPU buffers and analytic cue lifetimes keep the show seekable. */
export class Spectacle {
  plan = planShow(undefined);
  state = sampleShow(this.plan, 0);
  floor: THREE.Mesh[] = [];
  sparks: THREE.Points;
  private dummy = new THREE.Object3D();
  comets: THREE.InstancedMesh;
  constructor(geometry: THREE.Group, foreground: THREE.Group, private colors: THREE.Color[]) {
    for (let i = 0; i < 4; i++) {
      const mesh = new THREE.Mesh(new THREE.RingGeometry(.94, 1, i % 2 ? 6 : 96), material(colors[i % 3]));
      mesh.rotation.x = -Math.PI / 2; mesh.position.y = .012 + i * .004; geometry.add(mesh); this.floor.push(mesh);
    }
    const count = 2400, positions = new Float32Array(count * 3), seeds = new Float32Array(count);
    for (let i = 0; i < count; i++) { seeds[i] = random(i); positions[i * 3] = random(i + count); positions[i * 3 + 1] = random(i + count * 2); positions[i * 3 + 2] = random(i + count * 3); }
    const particleGeometry = new THREE.BufferGeometry(); particleGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3)); particleGeometry.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 1));
    this.sparks = new THREE.Points(particleGeometry, new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      uniforms: { uProgress: { value: 0 }, uPower: { value: 0 }, uVariant: { value: 0 }, uMotion: { value: 1 }, uPixel: { value: 1 }, uPixels: { value: 1000 }, uA: { value: colors[0] }, uB: { value: colors[2] } },
      vertexShader: `attribute float aSeed;uniform float uProgress,uPower,uVariant,uMotion,uPixel,uPixels;varying float vAlpha,vSeed;
        void main(){float a=position.x*6.28318+uVariant;float h=position.y*2.-1.;float spread=sqrt(1.-h*h);float age=uProgress;
          vec3 dir=vec3(cos(a)*spread,h,sin(a)*spread);
          float speed=2.+position.z*5.;vec3 p=vec3(0.,1.5,-2.);
          p+=dir*(.2+age*speed*uMotion);p.y-=age*age*1.5*uMotion;
          vec4 mv=modelViewMatrix*vec4(p,1.);gl_Position=projectionMatrix*mv;
          gl_PointSize=max(1.,(.022+aSeed*.030)*uPixel*uPixels/max(1.,-mv.z));
          vAlpha=uPower*(1.-age)*(.3+aSeed*.7);vSeed=aSeed;}`,
      fragmentShader: 'uniform vec3 uA,uB;varying float vAlpha,vSeed;void main(){float r=length(gl_PointCoord-.5)*2.;if(r>1.)discard;gl_FragColor=vec4(mix(uA,uB,vSeed)*1.7,pow(1.-r,2.)*vAlpha);}'
    }));
    this.sparks.frustumCulled = false; foreground.add(this.sparks);
    this.comets = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 6, 4), material(colors[2]), 32); this.comets.frustumCulled = false; foreground.add(this.comets);
  }
  setAnalysis(data: any) { this.plan = planShow(data); }

  /** Pixels per world unit, one unit away, in the pass being drawn. */
  pixels(pixels: number) { (this.sparks.material as THREE.ShaderMaterial).uniforms.uPixels.value = pixels; }

  update(time: number, _frame: any, settings: Settings) {
    this.state = sampleShow(this.plan, time, settings.environment);
    const state = this.state, t = time * settings.motion;
    const power = settings.effects * settings.intensity * (settings.motion < .5 ? .3 : 1);
    const strongest = (type: string) => state.active.filter(e => e.type === type).sort((a, b) => b.envelope - a.envelope)[0];
    const burst = strongest('burst'), floor = strongest('floor'), comet = strongest('comet');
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
    uniforms.uVariant.value = burst?.variant ?? 0; uniforms.uMotion.value = settings.motion; uniforms.uPixel.value = 1;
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
