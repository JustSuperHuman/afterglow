import * as THREE from 'three';
import { activeSegments, arrange, phaseAt, smooth } from './choreography.mjs';
import { motionCatalog } from './motions.mjs';
import { type RigRest } from './retarget';

type Pose = { q: Float32Array; p: Float32Array };
type BlendReference = { a: Float32Array; b: Float32Array; signs: number[] };
type BlendPath = { start: number; step: number; indices: Map<number, number>; frames: BlendReference[] };
type Contact = { points: THREE.Vector3[]; anchors: THREE.Vector3[]; weights: number[] };
type Signature = { rotations: number[]; velocities: number[]; contacts: number[] };
type Profile = {
  id: string; label: string; family: string; energy: number; upper?: boolean; routine?: boolean; styles?: string[]; fullBody?: boolean; collection?: string;
  beats: number; sampler: PoseSampler; ground: number; contacts: Contact[];
  signature: (phase: number) => Signature;
};
export type DirectorOptions = { style: string; complexity: number; fluidity: number; pace: string; jointSync: number };
const mod = (x: number, n = 1) => ((x % n) + n) % n;
const clamp = THREE.MathUtils.clamp;
const signatureJoints = ['hips', 'spine', 'spine2', 'head', 'leftarm', 'leftforearm', 'lefthand', 'rightarm', 'rightforearm', 'rightupleg', 'rightleg', 'leftupleg', 'leftleg'];
const copyPose = (p: Pose): Pose => ({ q: p.q.slice(), p: p.p.slice() });

class PoseSampler {
  readonly animated = new Set<number>();
  duration: number;
  seam: number;
  cycle: number;
  private tracks: { index: number; size: number; property: 'q' | 'p'; interpolant: THREE.Interpolant }[] = [];
  private tail: Pose;
  private a = new THREE.Quaternion();
  private b = new THREE.Quaternion();
  constructor(readonly clip: THREE.AnimationClip, private rest: Pose, names: Map<string, number>) {
    this.duration = Math.max(.05, clip.duration); this.seam = Math.min(.32, this.duration * .12); this.cycle = this.duration - this.seam;
    this.tail = copyPose(rest);
    for (const track of clip.tracks) {
      const split = track.name.lastIndexOf('.'), index = names.get(track.name.slice(0, split)), property = track.name.slice(split + 1);
      if (index === undefined || !['quaternion', 'position'].includes(property)) continue;
      if (property === 'quaternion') this.animated.add(index);
      const factory = track as THREE.KeyframeTrack & { createInterpolant: () => THREE.Interpolant };
      this.tracks.push({ index, size: property === 'quaternion' ? 4 : 3, property: property === 'quaternion' ? 'q' : 'p', interpolant: factory.createInterpolant() });
    }
  }
  exact(time: number, out: Pose) {
    out.q.set(this.rest.q); out.p.set(this.rest.p);
    for (const track of this.tracks) {
      const values = track.interpolant.evaluate(clamp(time, 0, this.duration));
      for (let j = 0; j < track.size; j++) out[track.property][track.index * track.size + j] = values[j];
    }
  }
  sample(phase: number, out: Pose) {
    const time = mod(phase) * this.cycle;
    this.exact(time, out);
    if (time < this.seam) {
      this.exact(this.cycle + time, this.tail);
      const mix = smooth(time / this.seam);
      for (let i = 0; i < out.q.length; i += 4) this.a.fromArray(this.tail.q, i).slerp(this.b.fromArray(out.q, i), mix).normalize().toArray(out.q, i);
      for (let i = 0; i < out.p.length; i++) out.p[i] = THREE.MathUtils.lerp(this.tail.p[i], out.p[i], mix);
    }
  }
}

/** Deterministic pose composition: no accumulated playback delta or spring state.
 * Every blend, planted foot and follow-through can be reconstructed after a seek.
 */
export class Choreographer {
  profiles: Profile[] = [];
  sequence: any[] = [];
  data: any;
  /** Backup dancers perform the plan without replacing the lead's published one. */
  publishes = true;
  state = { pace: .5, move: 'Listening groove', accent: 0, combo: 'Breathe & flow', role: 'calm', next: '', tension: 0, release: 0, build: 0, gap: 0, vocal: 0, blended: false, progress: 0 };
  private nodes: THREE.Object3D[];
  private keys: string[];
  private names: Map<string, number>;
  private rest: Pose;
  private first: Pose;
  private second: Pose;
  private upper: Pose;
  private idlePose: Pose;
  private idle?: PoseSampler;
  private qA = new THREE.Quaternion();
  private qB = new THREE.Quaternion();
  private axes: THREE.Quaternion[];
  private floor: number;
  private feet: THREE.Object3D[];
  private toes: THREE.Object3D[];
  private upperMask: number[];
  private preview: any;
  private lastOptions = '';
  private transitionRefs = new Map<number, BlendPath>();
  private upperRefs = new Map<number, BlendReference>();

  constructor(private performer: THREE.Object3D, private rig: RigRest, clips: THREE.AnimationClip[], metadata = motionCatalog) {
    this.keys = [...rig.keys()]; this.nodes = [...rig.values()].map(b => b.node);
    this.names = new Map(this.nodes.map((node, i) => [node.name, i]));
    this.rest = { q: new Float32Array(this.nodes.length * 4), p: new Float32Array(this.nodes.length * 3) };
    this.nodes.forEach((node, i) => { node.quaternion.toArray(this.rest.q, i * 4); node.position.toArray(this.rest.p, i * 3); });
    this.axes = [...rig.values()].map(b => b.world.clone());
    this.first = copyPose(this.rest); this.second = copyPose(this.rest); this.upper = copyPose(this.rest); this.idlePose = copyPose(this.rest);
    this.feet = ['leftfoot', 'rightfoot'].flatMap(key => rig.get(key)?.node ? [rig.get(key)!.node] : []);
    this.toes = ['lefttoebase', 'righttoebase'].flatMap(key => rig.get(key)?.node ? [rig.get(key)!.node] : []);
    performer.updateMatrixWorld(true);
    this.floor = Math.min(...[...this.feet, ...this.toes].map(f => f.getWorldPosition(new THREE.Vector3()).y), .06);
    this.upperMask = this.keys.map(key => /arm|hand|finger|thumb|index|middle|ring|pinky/.test(key) ? .95 : /shoulder/.test(key) ? .8 : key === 'spine2' ? .38 : key === 'spine1' ? .2 : key === 'spine' ? .08 : key === 'head' || key === 'neck' ? .25 : 0);
    this.profiles = clips.map((clip, i) => {
      const meta = metadata[i] ?? { id: `imported-${i}`, label: clip.name, family: 'flow', energy: .5 };
      const sampler = new PoseSampler(clip, this.rest, this.names);
      const profile: Profile = { ...meta, beats: Math.max(4, Math.round(sampler.cycle * 2 / 4) * 4), sampler, ground: 0, contacts: [], signature: () => ({ rotations: [], velocities: [], contacts: [] }) };
      this.measureContacts(profile);
      const cache = new Map<number, Signature>();
      profile.signature = phase => {
        const key = Math.round(mod(phase) * 10000);
        if (cache.has(key)) return cache.get(key)!;
        const pose = copyPose(this.rest), after = copyPose(this.rest);
        sampler.sample(phase, pose); sampler.sample(phase + .035 / sampler.cycle, after);
        const rotations: number[] = [], velocities: number[] = [];
        for (const name of signatureJoints) {
          const index = this.keys.indexOf(name);
          if (index < 0) { rotations.push(0, 0, 0, 1); velocities.push(0); continue; }
          rotations.push(...pose.q.slice(index * 4, index * 4 + 4));
          velocities.push(this.qA.fromArray(pose.q, index * 4).angleTo(this.qB.fromArray(after.q, index * 4)) / .035);
        }
        const signature = { rotations, velocities, contacts: profile.contacts.map(c => this.contactAt(c, phase).weight) }; cache.set(key, signature); return signature;
      };
      return profile;
    });
    this.apply(this.rest);
    this.preview = { bpm: 110, offset: 0, duration: 128 * 60 / 110, cues: [], phrases: [{ start: 0, end: 1000, pace: 1, energy: .55, kind: 'groove' }] };
  }

  setIdle(clip: THREE.AnimationClip) { this.idle = new PoseSampler(clip, this.rest, this.names); }

  plan(data: any, options: DirectorOptions) {
    this.prepare(arrange(data ?? this.preview, this.profiles, options), data, options);
    if (data && this.publishes) data.choreography = this.sequence;
    return this.sequence;
  }

  /** Perform another director's plan. Backup dancers share the lead's motion
   * library order, so the same sequence indices address the same takes. */
  adopt(sequence: any[], data: any, options: DirectorOptions) {
    if (sequence.some(s => !this.profiles[s.motion] || !this.profiles[s.upper])) return this.plan(data, options);
    this.prepare(sequence, data, options);
    return this.sequence;
  }

  private prepare(sequence: any[], data: any, options: DirectorOptions) {
    this.data = data;
    this.sequence = sequence;
    this.transitionRefs.clear(); this.upperRefs.clear();
    for (const segment of this.sequence) if (segment.upperWeight > 0) {
      const beat = (segment.startBeat + segment.endBeat) / 2;
      this.profiles[segment.motion].sampler.sample(phaseAt(segment, beat), this.first);
      this.profiles[segment.upper].sampler.sample(phaseAt(segment, beat, true), this.second);
      this.upperRefs.set(segment.index, this.reference(this.first, this.second));
    }
    for (let i = 1; i < this.sequence.length; i++) {
      const beat = this.sequence[i].startBeat;
      this.sampleSegment(this.sequence[i - 1], beat, this.first); this.sampleSegment(this.sequence[i], beat, this.second);
      this.transitionRefs.set(i, this.transitionPath(i, data?.bpm ?? 110));
    }
    this.lastOptions = `${options.style}/${options.complexity}/${options.pace}`;
  }

  private apply(pose: Pose) {
    for (let i = 0; i < this.nodes.length; i++) { this.nodes[i].quaternion.fromArray(pose.q, i * 4).normalize(); this.nodes[i].position.fromArray(pose.p, i * 3); }
  }

  private reference(a: Pose, b: Pose): BlendReference {
    return { a: a.q.slice(), b: b.q.slice(), signs: this.nodes.map((_, i) => this.qA.fromArray(a.q, i * 4).dot(this.qB.fromArray(b.q, i * 4)) < 0 ? -1 : 1) };
  }

  private transitionPath(index: number, bpm: number): BlendPath {
    const left = this.sequence[index - 1], right = this.sequence[index];
    const indices = new Map<number, number>();
    for (const segment of [left, right]) for (const motion of [segment.motion, segment.upper]) {
      if (motion === undefined) continue;
      for (const node of this.profiles[motion].sampler.animated) if (!indices.has(node)) indices.set(node, indices.size);
    }
    // Cover the largest fluidity setting, independently of playback history.
    // Lift each moving quaternion continuously outward from the blend midpoint;
    // a fixed midpoint hemisphere alone can flip during a complete turn.
    const half = 28, step = bpm / 60 / 60, center = right.startBeat;
    const frames: BlendReference[] = new Array(half * 2 + 1);
    const sample = (frame: number, previous?: BlendReference) => {
      const beat = center + (frame - half) * step;
      this.sampleSegment(left, beat, this.first); this.sampleSegment(right, beat, this.second);
      const ref: BlendReference = { a: new Float32Array(indices.size * 4), b: new Float32Array(indices.size * 4), signs: [] };
      for (const [node, slot] of indices) {
        this.qA.fromArray(this.first.q, node * 4); this.qB.fromArray(this.second.q, node * 4);
        const orient = (q: THREE.Quaternion, values: Float32Array, offset: number) => {
          if (q.x * values[offset] + q.y * values[offset + 1] + q.z * values[offset + 2] + q.w * values[offset + 3] < 0) q.set(-q.x, -q.y, -q.z, -q.w);
        };
        if (previous) { orient(this.qA, previous.a, slot * 4); orient(this.qB, previous.b, slot * 4); }
        else if (this.qA.dot(this.qB) < 0) this.qB.set(-this.qB.x, -this.qB.y, -this.qB.z, -this.qB.w);
        this.qA.toArray(ref.a, slot * 4); this.qB.toArray(ref.b, slot * 4); ref.signs[slot] = 1;
      }
      frames[frame] = ref;
    };
    sample(half);
    for (let frame = half + 1; frame < frames.length; frame++) sample(frame, frames[frame - 1]);
    for (let frame = half - 1; frame >= 0; frame--) sample(frame, frames[frame + 1]);
    return { start: center - half * step, step, indices, frames };
  }

  private mix(a: Pose, b: Pose, amount: number, mask?: number[], reference?: BlendReference, indices?: Map<number, number>) {
    for (let i = 0; i < this.nodes.length; i++) {
      let w = amount * (mask?.[i] ?? 1);
      if (w <= 0) continue;
      this.qA.fromArray(a.q, i * 4); this.qB.fromArray(b.q, i * 4);
      const slot = indices ? indices.get(i) : i;
      if (reference && slot !== undefined) {
        // A turn may cross 180 degrees during a blend. Choosing the shortest
        // quaternion arc afresh each frame flips that arc and snaps the hips.
        // Fix the hemisphere at the planned transition and preserve its path.
        const sign = (q: THREE.Quaternion, values: Float32Array) => q.x * values[slot * 4] + q.y * values[slot * 4 + 1] + q.z * values[slot * 4 + 2] + q.w * values[slot * 4 + 3] < 0 ? -1 : 1;
        const sa = sign(this.qA, reference.a), sb = sign(this.qB, reference.b) * reference.signs[slot];
        this.qA.set(this.qA.x * sa, this.qA.y * sa, this.qA.z * sa, this.qA.w * sa);
        this.qB.set(this.qB.x * sb, this.qB.y * sb, this.qB.z * sb, this.qB.w * sb);
        const dot = clamp(this.qA.dot(this.qB), -1, 1), angle = Math.acos(dot);
        // Two continuing turns can become antipodal in quaternion space late
        // in a transition. Their long arc then has no stable axis. Hand off
        // smoothly to the incoming motion before that singularity is reached.
        if (indices) w += (1 - w) * smooth(w / .7) * smooth((-dot - .2) / .6);
        if (dot < -.9999) this.qB.set(-this.qA.y, this.qA.x, -this.qA.w, this.qA.z);
        const wa = dot > .9999 ? 1 - w : dot < -.9999 ? Math.cos(Math.PI * w) : Math.sin((1 - w) * angle) / Math.sin(angle);
        const wb = dot > .9999 ? w : dot < -.9999 ? Math.sin(Math.PI * w) : Math.sin(w * angle) / Math.sin(angle);
        this.qA.set(this.qA.x * wa + this.qB.x * wb, this.qA.y * wa + this.qB.y * wb, this.qA.z * wa + this.qB.z * wb, this.qA.w * wa + this.qB.w * wb).normalize().toArray(a.q, i * 4);
      } else this.qA.slerp(this.qB, w).normalize().toArray(a.q, i * 4);
      if (!mask) for (let j = 0; j < 3; j++) a.p[i * 3 + j] = THREE.MathUtils.lerp(a.p[i * 3 + j], b.p[i * 3 + j], w);
    }
  }

  private sampleSegment(segment: any, beat: number, out: Pose) {
    this.profiles[segment.motion].sampler.sample(phaseAt(segment, beat), out);
    if (segment.upperWeight > 0) {
      this.profiles[segment.upper].sampler.sample(phaseAt(segment, beat, true), this.upper);
      // Full-body transitions carry this masked pose with them; no independent
      // upper-body reset or sudden mask switch at the bar line.
      this.mix(out, this.upper, segment.upperWeight, this.upperMask, this.upperRefs.get(segment.index));
    }
  }

  update(time: number, frame: any, options: DirectorOptions) {
    if (!this.sequence.length || this.lastOptions !== `${options.style}/${options.complexity}/${options.pace}`) this.plan(this.data, options);
    const bpm = this.data?.bpm ?? 110, beat = frame?.beatPosition ?? mod(time * 110 / 60, 128);
    const active = activeSegments(this.sequence, beat, bpm, options.fluidity);
    if (!active.length) return this.state;
    const current = active.reduce((a, b) => b.weight > a.weight ? b : a).segment;
    this.sampleSegment(active[0].segment, beat, this.first);
    if (active.length > 1) {
      this.sampleSegment(active[1].segment, beat, this.second);
      const path = this.transitionRefs.get(active[1].segment.index);
      const reference = path?.frames[clamp(Math.round((beat - path.start) / path.step), 0, path.frames.length - 1)];
      this.mix(this.first, this.second, active[1].weight, undefined, reference, path?.indices);
    }
    const motionEnergy = frame?.motionEnergy ?? .55;
    // Idle belongs to recovery and preparation. Mixing an unrelated idle into
    // a traveling groove can flip its shortest rotation arc during a half turn.
    const idleContext = active.reduce((sum, entry) => sum + entry.weight * (['calm', 'release'].includes(entry.segment.role) ? 1 : entry.segment.role === 'rise' ? .5 : 0), 0);
    const danceWeight = this.idle ? 1 - (1 - smooth((motionEnergy - .025) / .48)) * idleContext : 1;
    if (this.idle) { this.idle.sample(time / this.idle.cycle * .6, this.idlePose); this.mix(this.first, this.idlePose, 1 - danceWeight); }
    this.apply(this.first);

    const impacts = this.data?.cues.filter((c: any) => c.type === 'impact') ?? [];
    const measured = !!this.data?.builds;
    let tension = 0, release = 0, since = Infinity;
    for (const cue of impacts) {
      const distance = (time - cue.time) * bpm / 60;
      if (distance >= 0) since = Math.min(since, distance);
      // A measured build supplies its own tension curve; older analyses fall
      // back to the generic 16-count anticipation.
      if (!measured) tension = Math.max(tension, distance < 0 ? smooth(1 + distance / 16) : 1 - smooth(distance / 1.5));
      else if (distance >= 0) tension = Math.max(tension, 1 - smooth(distance / 1.5));
      release = Math.max(release, distance < 0 ? smooth(1 + distance / .4) : 1 - smooth(distance / 6));
    }
    const build = measured ? frame?.build ?? 0 : 0, gap = frame?.gap ?? 0;
    if (measured) tension = Math.max(tension, build);
    const amount = options.jointSync * Math.min(1, motionEnergy * 1.5);
    const pulse = (lag: number) => Math.exp(-Math.pow((mod(beat - lag + .5) - .5) / .15, 2));
    // Measured drum hits land accents on syncopations and fills; the grid
    // pulse keeps a light floor under them and serves older analyses.
    const hits = frame?.kickHit !== undefined && (this.data?.hits?.kick?.times.length ?? 0) > 0;
    const kick = (hits ? Math.max(frame.kickHit, pulse(0) * .3) : pulse(0)) * amount * Math.min(1, (frame?.bass ?? .4) * 1.3);
    const snare = (hits ? Math.max(frame.snareHit, pulse(.07) * .3) : pulse(.07)) * amount * Math.min(1, (frame?.treble ?? .3) * 1.5);
    const sway = Math.sin(beat * Math.PI * .5) * amount * (1 + (frame?.vocal ?? 0) * .6);
    // Build: coil down and in as tension gathers, with shoulder and arm pops
    // riding the snare roll; hold the coil through the gap.
    const coil = build * options.jointSync * (1 + gap * .35);
    const roll = build > .05 ? (hits ? frame.snareHit : Math.exp(-Math.pow((mod(beat * (frame?.roll ?? 1) + .5) - .5) / .14, 2))) * build * options.jointSync * (1 - gap) : 0;
    // Drop: a short, sharp opening of the chest and arms with a small hop.
    const burst = since < 1.5 ? Math.exp(-since / .45) * (1 - Math.exp(-since / .04)) * options.jointSync : 0;
    const syllable = (frame?.vocalHit ?? 0) * options.jointSync, side = Math.round(beat * 2) % 2 ? 1 : -1;
    // Anatomical axes are transformed through each target's bind orientation.
    // This preserves the same small accents on Mixamo and the remapped Chibi.
    this.accent('hips', kick * .022 + tension * .015 + coil * .03, sway * .025, sway * .025);
    this.accent('spine', -pulse(.035) * amount * .027 + tension * .02 + coil * .06 - burst * .05, -sway * .025, -sway * .018);
    this.accent('spine1', -pulse(.065) * amount * .022 + coil * .04 - burst * .06, sway * .014, Math.sin(beat * Math.PI * .5 - .35) * amount * .014);
    this.accent('spine2', -snare * .038 - release * .022 + coil * .03 - burst * .09, sway * .016, snare * .018 + syllable * .02 * side);
    this.accent('leftshoulder', 0, 0, pulse(.09) * amount * .03 + roll * .07 + coil * .03 - burst * .04);
    this.accent('rightshoulder', 0, 0, -pulse(.09) * amount * .03 - roll * .07 - coil * .03 + burst * .04);
    this.accent('leftarm', 0, 0, roll * .09 + burst * .22);
    this.accent('rightarm', 0, 0, -roll * .09 - burst * .22);
    this.accent('head', pulse(.13) * amount * .03 + kick * .025 + coil * .05 - burst * .1, -sway * .015, -sway * .012 + syllable * .07 * side);
    // Knee bounce on the kick and the drop hop, resolved through foot IK below.
    const bounce = kick * .03 * (1 - build) * (current.role === 'suspense' ? 0 : 1);
    const hop = since < .6 ? Math.sin(Math.PI * since / .6) * .06 * options.jointSync * (release > .3 ? 1 : 0) : 0;

    let ground = 0;
    for (const entry of active) ground += this.profiles[entry.segment.motion].ground * entry.weight;
    this.performer.position.y = ground * danceWeight;
    const facing = active.reduce((sum, entry) => {
      const progress = clamp((beat - entry.segment.startBeat) / (entry.segment.endBeat - entry.segment.startBeat), 0, 1);
      return sum + (entry.segment.facing ?? 0) * Math.sin(Math.PI * progress) ** 2 * entry.weight;
    }, 0);
    this.performer.rotation.y = (Math.sin(beat * Math.PI / 32) * .10 + facing) * danceWeight;
    this.performer.updateMatrixWorld(true);
    const sole = [...this.feet, ...this.toes].map(f => f.getWorldPosition(new THREE.Vector3()).y);
    if (sole.length) {
      // Smooth one-sided correction leaves genuine airtime intact. The old
      // minimum-foot alignment cancelled every jump and jerked at support swaps.
      const penetration = this.floor - Math.min(...sole);
      this.performer.position.y += Math.log1p(Math.exp(clamp(penetration * 65, -40, 40))) / 65;
    }
    // Planted feet keep this support height; the bounce bends the knees and
    // the hop lifts the whole body with the feet released from their plants.
    const support = this.performer.position.y, airborne = clamp(hop / .03, 0, 1);
    this.performer.position.y += hop - bounce * danceWeight;
    this.performer.updateMatrixWorld(true);
    for (let leg = 0; leg < this.feet.length; leg++) {
      let weight = 0; const anchor = new THREE.Vector3();
      for (const entry of active) {
        const profile = this.profiles[entry.segment.motion], contact = profile.contacts[leg];
        if (!contact) continue;
        const sample = this.contactAt(contact, phaseAt(entry.segment, beat));
        const w = sample.weight * entry.weight * danceWeight;
        anchor.addScaledVector(sample.point, w); weight += w;
      }
      if (weight > .01) {
        anchor.divideScalar(weight); anchor.applyQuaternion(this.performer.quaternion);
        const foot = this.feet[leg], now = foot.getWorldPosition(new THREE.Vector3());
        anchor.y += support - ground * danceWeight;
        const delta = anchor.clone().sub(now); if (delta.length() > .12) anchor.copy(now).add(delta.setLength(.12));
        this.plant(leg === 0 ? 'left' : 'right', anchor, Math.min(.8, weight * .8) * (1 - airborne));
      }
    }
    this.performer.updateMatrixWorld(true);
    this.state = { pace: options.pace === 'half' ? .5 : options.pace === 'full' ? 1 : current.pace, move: current.label, accent: kick + snare, combo: current.combo, role: current.role, next: this.sequence[current.index + 1]?.label ?? 'Final pose', tension, release, build, gap, vocal: frame?.vocal ?? 0, blended: active.length > 1 || current.upperWeight > 0, progress: clamp((beat - current.startBeat) / (current.endBeat - current.startBeat), 0, 1) };
    return this.state;
  }

  private accent(key: string, x: number, y: number, z: number) {
    const index = this.keys.indexOf(key); if (index < 0) return;
    const restWorld = this.axes[index], delta = new THREE.Quaternion().setFromEuler(new THREE.Euler(x, y, z));
    delta.premultiply(restWorld.clone().invert()).multiply(restWorld);
    this.nodes[index].quaternion.multiply(delta).normalize();
  }

  private measureContacts(profile: Profile) {
    if (this.feet.length !== 2) return;
    // Long routines need the same contact sampling density as short loops.
    const samples = profile.routine ? Math.max(96, Math.ceil(profile.sampler.cycle * 30)) : 96, minima: number[] = [];
    profile.contacts = this.feet.map(() => ({ points: [], anchors: [], weights: [] }));
    for (let i = 0; i < samples; i++) {
      profile.sampler.sample(i / samples, this.first); this.apply(this.first); this.performer.updateMatrixWorld(true);
      const soles = [...this.feet, ...this.toes].map(f => f.getWorldPosition(new THREE.Vector3()).y);
      minima.push(Math.min(...soles));
      this.feet.forEach((foot, leg) => profile.contacts[leg].points.push(foot.getWorldPosition(new THREE.Vector3())));
    }
    profile.ground = this.floor - [...minima].sort((a, b) => a - b)[Math.floor(samples * .12)];
    for (const contact of profile.contacts) {
      for (const point of contact.points) point.y += profile.ground;
      const low = [...contact.points].map(p => p.y).sort((a, b) => a - b)[Math.floor(samples * .12)];
      for (let i = 0; i < samples; i++) {
        const before = contact.points[mod(i - 1, samples)], after = contact.points[(i + 1) % samples];
        const speed = Math.hypot(after.x - before.x, after.z - before.z) * samples / (profile.sampler.cycle * 2);
        contact.weights.push((1 - smooth((contact.points[i].y - low) / .10)) * (1 - smooth(speed / .65)));
      }
      // A contact anchors to the weighted center of its low-velocity stance,
      // not the previous rendered frame, so scrubbing gives the same foot plant.
      for (let i = 0; i < samples; i++) {
        const anchor = new THREE.Vector3(); let total = 0;
        for (let direction = -1; direction <= 1; direction += 2) for (let j = direction < 0 ? 0 : 1; j < samples / 4; j++) {
          const index = mod(i + j * direction, samples), w = contact.weights[index];
          if (w < .12) break;
          anchor.addScaledVector(contact.points[index], w); total += w;
        }
        contact.anchors.push(total ? anchor.divideScalar(total) : contact.points[i].clone());
      }
    }
  }

  private contactAt(contact: Contact, phase: number) {
    const x = mod(phase) * contact.points.length, i = Math.floor(x), j = (i + 1) % contact.points.length, t = x - i;
    return { weight: THREE.MathUtils.lerp(contact.weights[i], contact.weights[j], t), point: contact.anchors[i].clone().lerp(contact.anchors[j], t) };
  }

  private plant(side: string, target: THREE.Vector3, weight: number) {
    const upper = this.rig.get(`${side}upleg`)?.node, lower = this.rig.get(`${side}leg`)?.node, ankle = this.rig.get(`${side}foot`)?.node;
    if (!upper || !lower || !ankle) return;
    const a = upper.getWorldPosition(new THREE.Vector3()), b = lower.getWorldPosition(new THREE.Vector3()), c = ankle.getWorldPosition(new THREE.Vector3());
    const footRotation = ankle.getWorldQuaternion(new THREE.Quaternion());
    const goal = c.clone().lerp(target, weight), direction = goal.clone().sub(a);
    const l1 = a.distanceTo(b), l2 = b.distanceTo(c), distance = clamp(direction.length(), Math.abs(l1 - l2) + .001, l1 + l2 - .001);
    if (l1 < .001 || l2 < .001 || !Number.isFinite(distance)) return;
    direction.normalize();
    const pole = b.clone().sub(a).addScaledVector(direction, -b.clone().sub(a).dot(direction));
    if (pole.lengthSq() < 1e-7) pole.set(0, 0, 1).addScaledVector(direction, -direction.z);
    pole.normalize();
    const along = (l1 * l1 - l2 * l2 + distance * distance) / (2 * distance);
    const knee = a.clone().addScaledVector(direction, along).addScaledVector(pole, Math.sqrt(Math.max(0, l1 * l1 - along * along)));
    const rotate = (bone: THREE.Object3D, from: THREE.Vector3, to: THREE.Vector3) => {
      const delta = new THREE.Quaternion().setFromUnitVectors(from.normalize(), to.normalize());
      const world = bone.getWorldQuaternion(new THREE.Quaternion()).premultiply(delta);
      bone.quaternion.copy(bone.parent!.getWorldQuaternion(new THREE.Quaternion()).invert().multiply(world)); bone.updateWorldMatrix(false, true);
    };
    rotate(upper, b.clone().sub(a), knee.clone().sub(a));
    const newB = lower.getWorldPosition(new THREE.Vector3()), newC = ankle.getWorldPosition(new THREE.Vector3());
    rotate(lower, newC.sub(newB), goal.clone().sub(newB));
    ankle.quaternion.copy(ankle.parent!.getWorldQuaternion(new THREE.Quaternion()).invert().multiply(footRotation));
  }
}
