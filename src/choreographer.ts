import * as THREE from 'three';
import { LEAD, activeSegments, arrange, phaseAt, smooth, spliceLive } from './choreography.mjs';
import { moveCatalog } from './moves.mjs';
import { motionRhythm } from './motion-rhythm.mjs';
import { type FloorPlan, type RigRest } from './retarget';

type Pose = { q: Float32Array; p: Float32Array };
type BlendReference = { a: Float32Array; b: Float32Array; signs: number[] };
type Track = { index: number; size: number; property: 'q' | 'p'; source: THREE.KeyframeTrack & { createInterpolant: () => THREE.Interpolant }; interpolant?: THREE.Interpolant };
type BlendPath = { start: number; step: number; indices: Map<number, number>; frames: BlendReference[] };
/** Where a foot belongs through a take, some 30 samples a second: x, y, z of its ankle and how firmly it is held there. */
type Contact = { anchors: Float32Array; weights: Float32Array };
/** What the feet do through one take, for one character's proportions. */
export type Measured = { ground: number; contacts: Contact[]; travel: Float32Array; samples: number };
type Signature = { rotations: ArrayLike<number>; velocities: ArrayLike<number>; contacts: number[] };
type Rhythm = { beats: number; cycle: number; start: number; tempo: number; loop: boolean; by: string };
type Profile = {
  id: string; label: string; family: string; energy: number; upper?: boolean; routine?: boolean; styles?: string[]; fullBody?: boolean; collection?: string;
  /** One clip count is exactly one beat, danced at `tempo` BPM. */
  counted?: boolean;
  /** Keyed for a style: the parts of a song it was made for. */
  roles?: string[]; style?: string; mirrored?: boolean; mirrorOf?: number;
  /** Measured rhythm (motion-rhythm.mjs): the BPM danced, whether the clip loops cleanly, and what placed its beat. */
  tempo?: number; loop?: boolean; by?: string;
  beats: number; sampler: PoseSampler; ground: number; contacts: Contact[]; samples: number;
  /** The body's path over the floor (x, z pairs), rebuilt from the supporting foot. */
  travel: Float32Array;
  signature: (phase: number) => Signature;
};
/** One joint on the way from the performer to a toe, posed outside the scene graph. */
type Link = { node: THREE.Object3D; index: number; parent: number; p: THREE.Vector3; q: THREE.Quaternion; s: number };
type Leg = { upper: number; lower: number; ankle: number; toe: number };
export type DirectorOptions = { style: string; complexity: number; fluidity: number; pace: string; jointSync: number; seed?: number };
const mod = (x: number, n = 1) => ((x % n) + n) % n;
const clamp = (x: number, a: number, b: number) => x < a ? a : x > b ? b : x;
const signatureJoints = ['hips', 'spine', 'spine2', 'head', 'leftarm', 'leftforearm', 'lefthand', 'rightarm', 'rightforearm', 'rightupleg', 'rightleg', 'leftupleg', 'leftleg'];
const copyPose = (p: Pose): Pose => ({ q: p.q.slice(), p: p.p.slice() });
const optionsKey = (o: DirectorOptions) => `${o.style}/${o.complexity}/${o.pace}/${o.seed ?? 0}`;
/** Everything a transition's prepared blend path depends on. */
const blendKey = (a: any, b: any) => [a, b].map(s => [s.motion, s.phase, s.upper, s.upperPhase, s.upperWeight, s.startBeat, s.endBeat, s.rate, s.hold, s.groove, s.snap, s.swing, s.lag].join(',')).join('|');
/** Farthest a captured dance may carry the body from its mark, in stage units (the lead stands 2.5 tall). Keyed moves stay near their mark by design. */
const ROAM = .4;

class PoseSampler {
  readonly animated = new Set<number>();
  duration: number;
  seam: number;
  cycle: number;
  /** Seconds into the clip of phase 0: the take's first beat. */
  start: number;
  private tracks: Track[] = [];
  private subsets = new Map<Uint8Array, Track[]>();
  private tail: Pose;
  private a = new THREE.Quaternion();
  private b = new THREE.Quaternion();
  constructor(readonly clip: THREE.AnimationClip, private rest: Pose, names: Map<string, number>, rhythm?: Rhythm) {
    this.duration = Math.max(.05, clip.duration);
    this.cycle = rhythm ? Math.min(rhythm.cycle, this.duration) : this.duration - Math.min(.32, this.duration * .12);
    // A clip that ends exactly where it began needs no crossfade.
    this.seam = rhythm?.loop ? 0 : Math.min(.32, this.duration - this.cycle); this.start = rhythm?.start ?? 0;
    this.tail = copyPose(rest);
    for (const track of clip.tracks) {
      const split = track.name.lastIndexOf('.'), index = names.get(track.name.slice(0, split)), property = track.name.slice(split + 1);
      if (index === undefined || !['quaternion', 'position'].includes(property)) continue;
      if (property === 'quaternion') this.animated.add(index);
      // Reading a track's keyframes retargets that joint, so it waits until the joint is posed.
      this.tracks.push({ index, size: property === 'quaternion' ? 4 : 3, property: property === 'quaternion' ? 'q' : 'p', source: track as Track['source'] });
    }
  }
  /** `joints` limits the work to the marked joints; the rest keep their rest pose. */
  private select(joints?: Uint8Array) {
    if (!joints) return this.tracks;
    let tracks = this.subsets.get(joints);
    if (!tracks) this.subsets.set(joints, tracks = this.tracks.filter(t => joints[t.index]));
    return tracks;
  }
  exact(time: number, out: Pose, joints?: Uint8Array) {
    out.q.set(this.rest.q); out.p.set(this.rest.p);
    const at = clamp(time, 0, this.duration), tracks = this.select(joints);
    for (let i = 0; i < tracks.length; i++) {
      const track = tracks[i], values = (track.interpolant ??= track.source.createInterpolant()).evaluate(at), target = out[track.property], offset = track.index * track.size;
      target[offset] = values[0]; target[offset + 1] = values[1]; target[offset + 2] = values[2]; if (track.size === 4) target[offset + 3] = values[3];
    }
  }
  sample(phase: number, out: Pose, joints?: Uint8Array) {
    const time = mod(this.start + phase * this.cycle, this.cycle);
    this.exact(time, out, joints);
    if (time >= this.seam) return;
    this.exact(this.cycle + time, this.tail, joints);
    const mix = smooth(time / this.seam);
    for (const { index, size } of this.select(joints)) {
      if (size === 4) this.a.fromArray(this.tail.q, index * 4).slerp(this.b.fromArray(out.q, index * 4), mix).normalize().toArray(out.q, index * 4);
      else for (let i = index * 3; i < index * 3 + 3; i++) out.p[i] = this.tail.p[i] + (out.p[i] - this.tail.p[i]) * mix;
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
  state = { flavor: '', pace: .5, move: 'Listening groove', accent: 0, combo: 'Breathe & flow', role: 'calm', next: '', tension: 0, release: 0, build: 0, gap: 0, vocal: 0, blended: false, progress: 0 };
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
  private qC = new THREE.Quaternion();
  private vA = new THREE.Vector3();
  private vB = new THREE.Vector3();
  private vC = new THREE.Vector3();
  private vD = new THREE.Vector3();
  private vE = new THREE.Vector3();
  private vF = new THREE.Vector3();
  private vG = new THREE.Vector3();
  private vH = new THREE.Vector3();
  private vK = new THREE.Vector3();
  private euler = new THREE.Euler();
  private anchor = new THREE.Vector3();
  /** Scratch for planning, kept apart from the frame being drawn. */
  private probeA: Pose;
  private probeB: Pose;
  private probeUpper: Pose;
  private accents: Record<string, { index: number; world: THREE.Quaternion; inverse: THREE.Quaternion }> = {};
  private floor: number;
  /** Height of the hips when standing. */
  private stature = 1;
  private links: Link[] = [];
  private legs: Leg[] = [];
  private legJoints: Uint8Array;
  private signatureMask: Uint8Array;
  private upperMask: number[];
  private preview: any;
  private lastOptions = '';
  private transitionRefs = new Map<number, BlendPath>();
  private blendCache = new Map<string, BlendPath>();
  private liveSession = -1;
  private upperRefs = new Map<number, BlendReference>();
  private impacts: { source: any; count: number; times: number[] } = { source: undefined, count: 0, times: [] };

  /** `measures` lets dancers who wear the same character share what was measured of each take. */
  constructor(private performer: THREE.Object3D, private rig: RigRest, clips: THREE.AnimationClip[], metadata: any[] = moveCatalog, private measures = new Map<number, Measured>()) {
    this.keys = [...rig.keys()]; this.nodes = [...rig.values()].map(b => b.node);
    this.names = new Map(this.nodes.map((node, i) => [node.name, i]));
    this.rest = { q: new Float32Array(this.nodes.length * 4), p: new Float32Array(this.nodes.length * 3) };
    this.nodes.forEach((node, i) => { node.quaternion.toArray(this.rest.q, i * 4); node.position.toArray(this.rest.p, i * 3); });
    [...rig.entries()].forEach(([key, bone], index) => { this.accents[key] = { index, world: bone.world.clone(), inverse: bone.world.clone().invert() }; });
    this.first = copyPose(this.rest); this.second = copyPose(this.rest); this.upper = copyPose(this.rest); this.idlePose = copyPose(this.rest);
    this.probeA = copyPose(this.rest); this.probeB = copyPose(this.rest); this.probeUpper = copyPose(this.rest);
    this.legJoints = new Uint8Array(this.nodes.length); this.linkLegs();
    this.signatureMask = Uint8Array.from(this.keys, key => signatureJoints.includes(key) ? 1 : 0);
    this.reach(this.rest); this.floor = Math.min(this.sole(), .06);
    this.stature = this.links[this.links.findIndex(link => link.index >= 0 && this.keys[link.index] === 'hips')]?.p.y ?? 1;
    this.upperMask = this.keys.map(key => /arm|hand|finger|thumb|index|middle|ring|pinky/.test(key) ? .95 : /shoulder/.test(key) ? .8 : key === 'spine2' ? .38 : key === 'spine1' ? .2 : key === 'spine' ? .08 : key === 'head' || key === 'neck' ? .25 : 0);
    this.profiles = clips.map((clip, i) => this.profile(clip, metadata[i] ?? { id: `imported-${i}`, label: clip.name, family: 'flow', energy: .5 }, i));
    this.apply(this.rest);
    this.preview = { bpm: 110, offset: 0, duration: 128 * 60 / 110, cues: [], phrases: [{ start: 0, end: 1000, pace: 1, energy: .55, kind: 'groove' }] };
  }

  private profile(clip: THREE.AnimationClip, meta: any, take: number): Profile {
    // The measured rhythm belongs to the shared take; a clip of another length is a different recording.
    const known = meta.authored ? { beats: meta.beats, cycle: clip.duration, start: 0, tempo: meta.tempo, loop: true, by: 'authored' } : (motionRhythm as Record<string, Rhythm>)[meta.id];
    const rhythm = known && known.cycle <= clip.duration + .02 ? known : undefined;
    const sampler = new PoseSampler(clip, this.rest, this.names, rhythm), cache = new Map<number, Signature>();
    let measured: Measured | undefined;
    const foot = () => { if (!measured && !(measured = this.measures.get(take))) this.measures.set(take, measured = this.measure(sampler, !!meta.routine, clip.userData.floor as FloorPlan | undefined)); return measured; };
    const profile: Profile = {
      ...meta, ...(rhythm && { tempo: rhythm.tempo, loop: rhythm.loop, by: rhythm.by }), beats: rhythm?.beats ?? Math.max(4, Math.round(sampler.cycle * 2 / 4) * 4), sampler,
      // Measured on first use: a backup only needs the takes in its plan.
      get ground() { return foot().ground; }, get contacts() { return foot().contacts; }, get travel() { return foot().travel; }, get samples() { return foot().samples; },
      signature: phase => {
        const key = Math.round(mod(phase) * 10000), held = cache.get(key); if (held) return held;
        sampler.sample(phase, this.probeA, this.signatureMask); sampler.sample(phase + .035 / sampler.cycle, this.probeB, this.signatureMask);
        const rotations = new Float32Array(signatureJoints.length * 4), velocities = new Float32Array(signatureJoints.length);
        signatureJoints.forEach((name, joint) => {
          const index = this.accents[name]?.index; if (index === undefined) { rotations[joint * 4 + 3] = 1; return; }
          this.qA.fromArray(this.probeA.q, index * 4).toArray(rotations, joint * 4);
          velocities[joint] = this.qA.angleTo(this.qB.fromArray(this.probeB.q, index * 4)) / .035;
        });
        const signature = { rotations, velocities, contacts: profile.contacts.map(c => this.contactAt(profile, c, phase)) }; cache.set(key, signature); return signature;
      },
    };
    return profile;
  }

  /** Measure every take ahead of time, a few milliseconds between frames, so planning a dance never stalls one. */
  async warm(breathe: () => Promise<unknown>, slice = 5) {
    let started = performance.now();
    for (const profile of this.profiles) { void profile.ground; if (performance.now() - started > slice) { await breathe(); started = performance.now(); } }
  }

  /** Dance on another mark: a dancer is prepared off stage, then steps into the performer's place. */
  stepIn(performer: THREE.Object3D) { this.performer = performer; }

  setIdle(clip: THREE.AnimationClip) { this.idle = new PoseSampler(clip, this.rest, this.names); }

  /**
   * A routine another system cues over the planned dance (marshmallow mode's team
   * dances, workouts and partner routines). `time` is seconds into the clip; loops
   * wrap at the clip's seam. At weight 1 the routine also owns grounding and facing.
   */
  routine?: { sampler: PoseSampler; time: number; loop: boolean; weight: number };
  sampler(clip: THREE.AnimationClip) { return new PoseSampler(clip, this.rest, this.names); }

  plan(data: any, options: DirectorOptions) {
    let sequence = arrange(data ?? this.preview, this.profiles, options);
    // Live input replans as it hears more; the move being danced carries on.
    if (data?.live && this.liveSession === data.session && this.sequence.length)
      sequence = spliceLive(this.sequence, sequence, data.keepBeat, data.urgent, { offset: data.offset, period: 60 / data.bpm });
    this.liveSession = data?.live ? data.session : -1;
    this.prepare(sequence, data, options);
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
    this.transitionRefs.clear(); this.upperRefs.clear(); this.impacts.source = undefined;
    this.lastOptions = optionsKey(options);
    // Measure the chosen takes now, not on the frame that first shows them.
    for (const segment of sequence) void this.profiles[segment.motion].ground;
  }

  private apply(pose: Pose) {
    for (let i = 0; i < this.nodes.length; i++) { this.nodes[i].quaternion.fromArray(pose.q, i * 4).normalize(); this.nodes[i].position.fromArray(pose.p, i * 3); }
  }

  /** The hemisphere each joint blends across while an upper body is layered on, fixed at the segment's middle. */
  private upperReference(segment: any): BlendReference {
    let reference = this.upperRefs.get(segment.index);
    if (!reference) {
      const beat = (segment.startBeat + segment.endBeat) / 2;
      this.profiles[segment.motion].sampler.sample(phaseAt(segment, beat), this.probeA);
      this.profiles[segment.upper].sampler.sample(phaseAt(segment, beat, true), this.probeB);
      const a = this.probeA.q, b = this.probeB.q;
      this.upperRefs.set(segment.index, reference = { a: a.slice(), b: b.slice(), signs: this.nodes.map((_, i) => this.qA.fromArray(a, i * 4).dot(this.qB.fromArray(b, i * 4)) < 0 ? -1 : 1) });
    }
    return reference;
  }

  /**
   * The prepared blend into segment `index`, built the first time it is needed.
   * It depends only on the two segments, so building it late, after a seek, or
   * reusing it across live replans gives the same path.
   */
  private transition(index: number): BlendPath {
    let path = this.transitionRefs.get(index);
    if (path) return path;
    const key = blendKey(this.sequence[index - 1], this.sequence[index]);
    path = this.blendCache.get(key);
    if (!path) {
      path = this.transitionPath(index, this.data?.bpm ?? 110);
      if (this.blendCache.size > 96) this.blendCache.delete(this.blendCache.keys().next().value!);
      this.blendCache.set(key, path);
    }
    this.transitionRefs.set(index, path);
    return path;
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
    const half = 14, step = bpm / 60 / 30, center = right.startBeat;
    const frames: BlendReference[] = new Array(half * 2 + 1), signs = new Array(indices.size).fill(1);
    const { qA, qB } = this;
    for (const segment of [left, right]) if (segment.upperWeight > 0) this.upperReference(segment);
    const orient = (q: THREE.Quaternion, values: Float32Array, offset: number) => {
      if (q.x * values[offset] + q.y * values[offset + 1] + q.z * values[offset + 2] + q.w * values[offset + 3] < 0) q.set(-q.x, -q.y, -q.z, -q.w);
    };
    const sample = (frame: number, previous?: BlendReference) => {
      const beat = center + (frame - half) * step;
      this.sampleSegment(left, beat, this.probeA, this.probeUpper); this.sampleSegment(right, beat, this.probeB, this.probeUpper);
      const ref: BlendReference = { a: new Float32Array(indices.size * 4), b: new Float32Array(indices.size * 4), signs };
      for (const [node, slot] of indices) {
        qA.fromArray(this.probeA.q, node * 4); qB.fromArray(this.probeB.q, node * 4);
        if (previous) { orient(qA, previous.a, slot * 4); orient(qB, previous.b, slot * 4); }
        else if (qA.dot(qB) < 0) qB.set(-qB.x, -qB.y, -qB.z, -qB.w);
        qA.toArray(ref.a, slot * 4); qB.toArray(ref.b, slot * 4);
      }
      frames[frame] = ref;
    };
    sample(half);
    for (let frame = half + 1; frame < frames.length; frame++) sample(frame, frames[frame - 1]);
    for (let frame = half - 1; frame >= 0; frame--) sample(frame, frames[frame + 1]);
    return { start: center - half * step, step, indices, frames };
  }

  private mix(a: Pose, b: Pose, amount: number, mask?: number[], reference?: BlendReference, indices?: Map<number, number>) {
    const { qA, qB } = this, aq = a.q, bq = b.q, ap = a.p, bp = b.p;
    for (let i = 0; i < this.nodes.length; i++) {
      let w = amount * (mask ? mask[i] : 1);
      if (w <= 0) continue;
      const o = i * 4;
      if (aq[o] !== bq[o] || aq[o + 1] !== bq[o + 1] || aq[o + 2] !== bq[o + 2] || aq[o + 3] !== bq[o + 3]) {
        qA.set(aq[o], aq[o + 1], aq[o + 2], aq[o + 3]); qB.set(bq[o], bq[o + 1], bq[o + 2], bq[o + 3]);
        const slot = indices ? indices.get(i) : i;
        if (reference && slot !== undefined) {
          // A turn may cross 180 degrees during a blend. Choosing the shortest
          // quaternion arc afresh each frame flips that arc and snaps the hips.
          // Fix the hemisphere at the planned transition and preserve its path.
          const r = slot * 4, ra = reference.a, rb = reference.b;
          const sa = qA.x * ra[r] + qA.y * ra[r + 1] + qA.z * ra[r + 2] + qA.w * ra[r + 3] < 0 ? -1 : 1;
          const sb = (qB.x * rb[r] + qB.y * rb[r + 1] + qB.z * rb[r + 2] + qB.w * rb[r + 3] < 0 ? -1 : 1) * reference.signs[slot];
          qA.set(qA.x * sa, qA.y * sa, qA.z * sa, qA.w * sa); qB.set(qB.x * sb, qB.y * sb, qB.z * sb, qB.w * sb);
          const dot = clamp(qA.dot(qB), -1, 1), angle = Math.acos(dot);
          // Two continuing turns can become antipodal in quaternion space late
          // in a transition. Their long arc then has no stable axis. Hand off
          // smoothly to the incoming motion before that singularity is reached.
          if (indices) w += (1 - w) * smooth(w / .7) * smooth((-dot - .2) / .6);
          if (dot < -.9999) qB.set(-qA.y, qA.x, -qA.w, qA.z);
          const wa = dot > .9999 ? 1 - w : dot < -.9999 ? Math.cos(Math.PI * w) : Math.sin((1 - w) * angle) / Math.sin(angle);
          const wb = dot > .9999 ? w : dot < -.9999 ? Math.sin(Math.PI * w) : Math.sin(w * angle) / Math.sin(angle);
          qA.set(qA.x * wa + qB.x * wb, qA.y * wa + qB.y * wb, qA.z * wa + qB.z * wb, qA.w * wa + qB.w * wb).normalize().toArray(aq, o);
        } else {
          // Facing half a turn apart there is no shortest way round: a light layer would swing
          // the hips from one side to the other in a single frame, so it steps back instead.
          const aligned = smooth(Math.abs(qA.dot(qB)) / .35);
          w = w * aligned + smooth(w * 2 - 1) * (1 - aligned);
          qA.slerp(qB, w).normalize().toArray(aq, o);
        }
      }
      if (!mask) for (let j = i * 3; j < i * 3 + 3; j++) ap[j] += (bp[j] - ap[j]) * w;
    }
  }

  private sampleSegment(segment: any, beat: number, out: Pose, upper = this.upper) {
    // Resolved first: building it uses the planning scratch poses.
    const reference = segment.upperWeight > 0 ? this.upperReference(segment) : undefined;
    this.profiles[segment.motion].sampler.sample(phaseAt(segment, beat), out);
    if (reference) {
      this.profiles[segment.upper].sampler.sample(phaseAt(segment, beat, true), upper);
      // Full-body transitions carry this masked pose with them; no independent
      // upper-body reset or sudden mask switch at the bar line.
      this.mix(out, upper, segment.upperWeight, this.upperMask, reference);
    }
  }

  /** When the song's drops land, refreshed as live input hears more. */
  private impactTimes() {
    const cues = this.data?.cues, held = this.impacts;
    if (held.source !== cues || held.count !== (cues?.length ?? 0)) this.impacts = { source: cues, count: cues?.length ?? 0, times: (cues ?? []).filter((c: any) => c.type === 'impact').map((c: any) => c.time) };
    return this.impacts.times;
  }

  update(time: number, frame: any, options: DirectorOptions) {
    if (!this.sequence.length || this.lastOptions !== optionsKey(options)) this.plan(this.data, options);
    const bpm = this.data?.bpm ?? 110, beat = frame?.beatPosition ?? mod(time * 110 / 60, 128);
    // Keyed poses are complete on the beat, so their dancer moves off a moment before it.
    const now = this.sequence[0].led ? beat + LEAD * bpm / 60 : beat;
    const active = activeSegments(this.sequence, now, bpm, options.fluidity);
    if (!active.length) return this.state;
    const current = active.reduce((a, b) => b.weight > a.weight ? b : a).segment;
    this.sampleSegment(active[0].segment, now, this.first);
    if (active.length > 1) {
      this.sampleSegment(active[1].segment, now, this.second);
      const path = this.transition(active[1].segment.index);
      const reference = path.frames[clamp(Math.round((now - path.start) / path.step), 0, path.frames.length - 1)];
      this.mix(this.first, this.second, active[1].weight, undefined, reference, path.indices);
    } else {
      // Prepare the next blend a little ahead, so no frame pays for it as it starts.
      const next = this.sequence[current.index + 1];
      if (next && next.startBeat - now < 2.5 && next.startBeat > now) this.transition(next.index);
    }
    const motionEnergy = frame?.motionEnergy ?? .55;
    // Idle belongs to recovery and preparation. Mixing an unrelated idle into
    // a traveling groove can flip its shortest rotation arc during a half turn.
    const idleContext = active.reduce((sum, entry) => sum + entry.weight * (['calm', 'release'].includes(entry.segment.role) ? 1 : entry.segment.role === 'rise' ? .5 : 0), 0);
    let danceWeight = this.idle ? 1 - (1 - smooth((motionEnergy - .025) / .48)) * idleContext : 1;
    if (this.idle) { this.idle.sample(time / this.idle.cycle * .6, this.idlePose); this.mix(this.first, this.idlePose, 1 - danceWeight); }
    const routine = this.routine;
    if (routine && routine.weight > 0) {
      if (routine.loop) routine.sampler.sample(routine.time / routine.sampler.cycle, this.second); else routine.sampler.exact(routine.time, this.second);
      this.mix(this.first, this.second, routine.weight);
      // The planned dance's footholds, ground height and facing sway give way to the routine.
      danceWeight *= 1 - routine.weight;
    }
    this.apply(this.first);

    const impacts = this.impactTimes();
    const measured = !!this.data?.builds;
    let tension = 0, release = 0, since = Infinity;
    for (let i = 0; i < impacts.length; i++) {
      const distance = (time - impacts[i]) * bpm / 60;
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
    // The style's touch, crossfaded with the moves it belongs to.
    let bouncing = 0, hitting = 0, swaying = 0;
    for (const { segment, weight } of active) { bouncing += (segment.bounce ?? 0) * weight; hitting += (segment.hit ?? 0) * weight; swaying += (segment.sway ?? 0) * weight; }
    const touch = amount * (current.role === 'suspense' ? 0 : 1) * danceWeight;
    bouncing *= touch * (1 - build * .6); hitting *= touch; swaying *= touch;
    // Jack: chest over the beat, hips answering half a count later.
    const jack = Math.cos(beat * Math.PI * 2) * bouncing, answer = Math.cos((beat - .3) * Math.PI * 2) * bouncing;
    // Pop: the muscles contract with the drum and let go before the next one.
    const pop = (hits ? Math.max(frame.kickHit * .8, frame.snareHit, pulse(.02) * .55) : pulse(.02)) * hitting;
    // Roll: hips draw a figure of eight over two beats; the ribs counter it.
    const roll8 = Math.sin(beat * Math.PI) * swaying, turn8 = Math.sin(beat * Math.PI * 2 + .6) * swaying;
    // Anatomical axes are transformed through each target's bind orientation.
    // This preserves the same small accents on Mixamo and the remapped Chibi.
    this.accent('hips', kick * .022 + tension * .015 + coil * .03 - answer * .028, sway * .025 + turn8 * .045, sway * .025 + roll8 * .06);
    this.accent('spine', -pulse(.035) * amount * .027 + tension * .02 + coil * .06 - burst * .05 + jack * .035 - pop * .03, -sway * .025 - turn8 * .04, -sway * .018 - roll8 * .05);
    this.accent('spine1', -pulse(.065) * amount * .022 + coil * .04 - burst * .06 + answer * .03 - pop * .035, sway * .014, Math.sin(beat * Math.PI * .5 - .35) * amount * .014 - roll8 * .03);
    this.accent('spine2', -snare * .038 - release * .022 + coil * .03 - burst * .09 + jack * .04 - pop * .06, sway * .016 + turn8 * .025, snare * .018 + syllable * .02 * side);
    this.accent('neck', pop * .05 - jack * .02, 0, 0);
    this.accent('leftshoulder', 0, 0, pulse(.09) * amount * .03 + roll * .07 + coil * .03 - burst * .04 + pop * .06);
    this.accent('rightshoulder', 0, 0, -pulse(.09) * amount * .03 - roll * .07 - coil * .03 + burst * .04 - pop * .06);
    this.accent('leftarm', 0, 0, roll * .09 + burst * .22 - pop * .07);
    this.accent('rightarm', 0, 0, -roll * .09 - burst * .22 + pop * .07);
    this.accent('head', pulse(.13) * amount * .03 + kick * .025 + coil * .05 - burst * .1 + answer * .035, -sway * .015 - turn8 * .02, -sway * .012 - roll8 * .025 + syllable * .07 * side);
    // Knee bounce on the kick and the drop hop, resolved through foot IK below.
    const bounce = kick * .03 * (1 - build) * (current.role === 'suspense' ? 0 : 1) + bouncing * .034 * (.5 + .5 * Math.cos((beat - .06) * Math.PI * 2)) + pop * .016;
    const hop = since < .6 ? Math.sin(Math.PI * since / .6) * .06 * options.jointSync * (release > .3 ? 1 : 0) : 0;

    // Everything below works in the performer's own frame, then the scene graph
    // is refreshed once.
    const place = this.performer.position;
    let ground = 0, x = 0, z = 0;
    for (const { segment, weight } of active) {
      const profile = this.profiles[segment.motion]; ground += profile.ground * weight;
      const at = mod(phaseAt(segment, now)) * profile.samples, i = Math.floor(at) % profile.samples, j = (i + 1) % profile.samples, u = at - Math.floor(at), path = profile.travel;
      x += (path[i * 2] + (path[j * 2] - path[i * 2]) * u) * weight; z += (path[i * 2 + 1] + (path[j * 2 + 1] - path[i * 2 + 1]) * u) * weight;
    }
    let facing = 0;
    for (const { segment, weight } of active) {
      const progress = clamp((now - segment.startBeat) / (segment.endBeat - segment.startBeat), 0, 1);
      facing += (segment.facing ?? 0) * Math.sin(Math.PI * progress) ** 2 * weight;
    }
    this.performer.rotation.y = (Math.sin(beat * Math.PI / 32) * .10 + facing) * danceWeight;
    place.set(x * danceWeight, ground * danceWeight, z * danceWeight).applyQuaternion(this.performer.quaternion);
    this.reach();
    if (this.legs.length) {
      // Smooth one-sided correction leaves genuine airtime intact. The old
      // minimum-foot alignment cancelled every jump and jerked at support swaps.
      const penetration = this.floor - this.sole();
      place.y += Math.log1p(Math.exp(clamp(penetration * 65, -40, 40))) / 65;
    }
    // Planted feet keep this support height; the bounce bends the knees and
    // the hop lifts the whole body with the feet released from their plants.
    const support = place.y, airborne = clamp(hop / .03, 0, 1);
    place.y += hop - bounce * danceWeight;
    this.reach();
    for (let leg = 0; leg < this.legs.length; leg++) {
      let weight = 0, lift = 0; const anchor = this.anchor.set(0, 0, 0);
      // Between two keyed moves the feet change places one after the other, stepping rather than skating.
      const change = active.length > 1 && active.every(entry => entry.segment.authored) ? smooth(clamp(active[1].weight * 1.5 - (leg ? .5 : 0), 0, 1)) : -1;
      for (const entry of active) {
        const profile = this.profiles[entry.segment.motion], contact = profile.contacts[leg];
        if (!contact) continue;
        const w = this.contactAt(profile, contact, phaseAt(entry.segment, now), this.vA) * (change < 0 ? entry.weight : entry === active[0] ? 1 - change : change) * danceWeight;
        if (change > 0 && change < 1) {
          if (entry === active[0]) this.vC.copy(this.vA).setY(w / (1 - change));
          else lift = Math.min(.09, Math.hypot(this.vA.x - this.vC.x, this.vA.z - this.vC.z) * .35) * Math.min(this.vC.y, w / change) * 4 * change * (1 - change);
        }
        anchor.addScaledVector(this.vA, w); weight += w;
      }
      if (weight > .01) {
        anchor.divideScalar(weight); anchor.x -= x * (1 - danceWeight); anchor.z -= z * (1 - danceWeight);
        anchor.applyQuaternion(this.performer.quaternion);
        anchor.y += support - ground * danceWeight + lift;
        const at = this.links[this.legs[leg].ankle].p, delta = this.vA.copy(anchor).sub(at), reach = delta.length();
        if (reach > .12) anchor.copy(at).addScaledVector(delta, .12 / reach);
        this.plant(this.legs[leg], anchor, Math.min(.9, weight * .95) * (1 - airborne));
      }
    }
    this.performer.updateMatrixWorld(true);
    const state = this.state;
    state.pace = options.pace === 'half' ? .5 : options.pace === 'full' ? 1 : current.pace; state.move = current.label; state.accent = kick + snare; state.combo = current.combo; state.role = current.role; state.flavor = current.flavorLabel ?? '';
    state.next = this.sequence[current.index + 1]?.label ?? 'Final pose'; state.tension = tension; state.release = release; state.build = build; state.gap = gap; state.vocal = frame?.vocal ?? 0;
    state.blended = active.length > 1 || current.upperWeight > 0; state.progress = clamp((beat - current.startBeat) / (current.endBeat - current.startBeat), 0, 1);
    return state;
  }

  private accent(key: string, x: number, y: number, z: number) {
    const axis = this.accents[key]; if (!axis) return;
    this.qA.setFromEuler(this.euler.set(x, y, z)).premultiply(axis.inverse).multiply(axis.world);
    this.nodes[axis.index].quaternion.multiply(this.qA).normalize();
  }

  /** The joints between the performer and each toe, parents first. */
  private linkLegs() {
    const at = new Map<THREE.Object3D, number>(), rigIndex = new Map(this.nodes.map((node, i) => [node, i]));
    const add = (node: THREE.Object3D): number => {
      const held = at.get(node); if (held !== undefined) return held;
      const parent = node.parent && node.parent !== this.performer ? add(node.parent) : -1, index = rigIndex.get(node) ?? -1;
      this.links.push({ node, index, parent, p: new THREE.Vector3(), q: new THREE.Quaternion(), s: 1 }); at.set(node, this.links.length - 1);
      if (index >= 0) this.legJoints[index] = 1;
      return this.links.length - 1;
    };
    for (const side of ['left', 'right']) {
      const joint = (name: string) => this.rig.get(`${side}${name}`)?.node, upper = joint('upleg'), lower = joint('leg'), ankle = joint('foot'), toe = joint('toebase');
      if (!upper || !lower || !ankle || ![upper, lower, ankle].every(node => { let o: THREE.Object3D | null = node; while (o && o !== this.performer) o = o.parent; return !!o; })) continue;
      this.legs.push({ upper: add(upper), lower: add(lower), ankle: add(ankle), toe: toe ? add(toe) : -1 });
    }
  }

  /** Pose the leg joints from `pose`, or from the scene's bones under the performer's placement, starting at link `from`. */
  private reach(pose?: Pose, from = 0) {
    const root = this.performer;
    for (let i = from; i < this.links.length; i++) {
      const link = this.links[i], parent = link.parent >= 0 ? this.links[link.parent] : undefined;
      if (pose && link.index >= 0) { link.p.fromArray(pose.p, link.index * 3); link.q.fromArray(pose.q, link.index * 4).normalize(); } else { link.p.copy(link.node.position); link.q.copy(link.node.quaternion); }
      link.s = link.node.scale.x;
      if (parent) { link.p.multiplyScalar(parent.s).applyQuaternion(parent.q).add(parent.p); link.q.premultiply(parent.q); link.s *= parent.s; }
      else if (!pose) { link.p.applyQuaternion(root.quaternion).add(root.position); link.q.premultiply(root.quaternion); }
    }
  }

  private sole() {
    let y = Infinity;
    for (const leg of this.legs) { y = Math.min(y, this.links[leg.ankle].p.y); if (leg.toe >= 0) y = Math.min(y, this.links[leg.toe].p.y); }
    return y;
  }

  /**
   * Learn how a take meets the floor. Dance clips arrive with their travel over
   * the floor removed, which leaves every step skating in place. The foot that
   * carries the weight cannot move, so its motion under the hips is the body's
   * travel in reverse: rebuild that path, keep it near the mark, and find where
   * each foot stands along it.
   */
  private measure(sampler: PoseSampler, long: boolean, plan?: FloorPlan): Measured {
    const feet = this.legs.length, samples = plan ? plan.x.length : Math.max(long ? 96 : 48, Math.ceil(sampler.cycle * 30)), dt = sampler.cycle / samples;
    const points = this.legs.map(() => new Float32Array(samples * 3)), minima = new Float32Array(samples), travel = new Float32Array(samples * 2);
    const contacts: Contact[] = points.map(() => ({ anchors: new Float32Array(samples * 3), weights: new Float32Array(samples) }));
    if (feet !== 2) return { ground: 0, contacts: [] as Contact[], travel, samples };
    for (let i = 0; i < samples; i++) {
      sampler.sample(i / samples, this.probeA, this.legJoints); this.reach(this.probeA);
      minima[i] = this.sole(); this.legs.forEach((leg, foot) => this.links[leg.ankle].p.toArray(points[foot], i * 3));
    }
    const low = (values: Float32Array) => values.slice().sort()[Math.floor(samples * .12)];
    const ground = this.floor - low(minima);
    for (const p of points) for (let i = 1; i < p.length; i += 3) p[i] += ground;
    if (plan) return this.follow(plan, points, ground, contacts, travel);
    const floors = points.map(p => low(Float32Array.from({ length: samples }, (_, i) => p[i * 3 + 1])));
    const lift = (foot: number, i: number) => points[foot][i * 3 + 1] - floors[foot];
    // The lower foot carries the weight; two level feet share it, and a jump carries on without either.
    const pace = new Float32Array(samples * 2);
    for (let i = 0; i < samples; i++) {
      const a = lift(0, i), b = lift(1, i), share = 1 / (1 + Math.exp(clamp((a - b) / .018, -30, 30))), total = 1 - smooth((Math.min(a, b) - .06) / .12);
      const before = mod(i - 1, samples), after = (i + 1) % samples;
      for (let axis = 0; axis < 2; axis++) {
        const move = (foot: number) => points[foot][after * 3 + axis * 2] - points[foot][before * 3 + axis * 2];
        pace[i * 2 + axis] = -(move(0) * share + move(1) * (1 - share)) / 2 * total;
      }
    }
    // Integrate, then hold the path near its mark: drop the loop's drift and the
    // slow wander, and ease the largest steps back inside the roaming radius.
    for (let axis = 0; axis < 2; axis++) {
      let at = 0, drift = 0; for (let i = 0; i < samples; i++) drift += pace[i * 2 + axis];
      const path = new Float64Array(samples); for (let i = 0; i < samples; i++) { path[i] = at; at += pace[i * 2 + axis] - drift / samples; }
      const half = Math.min(Math.floor(samples / 2), Math.round(1.6 / dt)), window = 2 * half + 1;
      let sum = 0; for (let j = -half; j <= half; j++) sum += path[mod(j, samples)];
      for (let i = 0; i < samples; i++) { travel[i * 2 + axis] = path[i] - sum / window; sum += path[mod(i + half + 1, samples)] - path[mod(i - half, samples)]; }
    }
    for (let i = 0; i < samples; i++) { const r = Math.hypot(travel[i * 2], travel[i * 2 + 1]), k = r > 1e-5 ? ROAM * Math.tanh(r / ROAM) / r : 1; travel[i * 2] *= k; travel[i * 2 + 1] *= k; }
    const reach = Math.min(Math.floor(samples / 4), Math.round(.6 / dt));
    points.forEach((p, foot) => {
      for (let i = 0; i < samples; i++) { p[i * 3] += travel[i * 2]; p[i * 3 + 2] += travel[i * 2 + 1]; }
      const { anchors, weights } = contacts[foot];
      for (let i = 0; i < samples; i++) {
        const before = mod(i - 1, samples), after = (i + 1) % samples, speed = Math.hypot(p[after * 3] - p[before * 3], p[after * 3 + 2] - p[before * 3 + 2]) / (dt * 2);
        weights[i] = (1 - smooth(lift(foot, i) / .10)) * (1 - smooth(speed / .9));
      }
      // A contact anchors to the weighted center of its low-velocity stance,
      // not the previous rendered frame, so scrubbing gives the same foot plant.
      for (let i = 0; i < samples; i++) {
        let x = 0, y = 0, z = 0, total = 0;
        for (let direction = -1; direction <= 1; direction += 2) for (let j = direction < 0 ? 0 : 1; j < reach; j++) {
          const index = mod(i + j * direction, samples), w = weights[index]; if (w < .12) break;
          const near = w * (1 - j / reach); x += p[index * 3] * near; y += p[index * 3 + 1] * near; z += p[index * 3 + 2] * near; total += near;
        }
        if (total) { anchors[i * 3] = x / total; anchors[i * 3 + 1] = y / total; anchors[i * 3 + 2] = z / total; } else for (let k = 0; k < 3; k++) anchors[i * 3 + k] = p[i * 3 + k];
      }
    });
    return { ground, contacts, travel, samples };
  }

  /**
   * A keyed move brings its own floor plan, so nothing has to be inferred and the
   * feet may slide or pivot as they were keyed. The plan is scaled to the dancer's
   * hip height; how much wider or narrower than the plan they stand is their own build.
   */
  private follow(plan: FloorPlan, points: Float32Array[], ground: number, contacts: Contact[], travel: Float32Array): Measured {
    const samples = plan.x.length, size = this.stature, turn = (i: number) => Array.isArray(plan.turn) ? plan.turn[i] : plan.turn ?? 0;
    for (let i = 0; i < samples; i++) { travel[i * 2] = plan.x[i] * size; travel[i * 2 + 1] = plan.z[i] * size; }
    [plan.left, plan.right].forEach((foot, side) => {
      const p = points[side], { anchors, weights } = contacts[side]; let x = 0, z = 0, total = 0;
      for (let i = 0; i < samples; i++) {
        const a = turn(i), dx = p[i * 3] - (foot.x[i] - plan.x[i]) * size, dz = p[i * 3 + 2] - (foot.z[i] - plan.z[i]) * size, w = foot.firm[i];
        x += (dx * Math.cos(a) - dz * Math.sin(a)) * w; z += (dx * Math.sin(a) + dz * Math.cos(a)) * w; total += w;
      }
      if (total) { x /= total; z /= total; }
      for (let i = 0; i < samples; i++) {
        const a = turn(i);
        anchors[i * 3] = foot.x[i] * size + x * Math.cos(a) + z * Math.sin(a); anchors[i * 3 + 1] = p[i * 3 + 1]; anchors[i * 3 + 2] = foot.z[i] * size - x * Math.sin(a) + z * Math.cos(a);
        weights[i] = foot.firm[i];
      }
    });
    return { ground, contacts, travel, samples };
  }

  /** How firmly a foot is planted at `phase`; with `out`, also where. */
  private contactAt(profile: Profile, contact: Contact, phase: number, out?: THREE.Vector3) {
    const n = profile.samples, x = mod(phase) * n, i = Math.floor(x) % n, j = (i + 1) % n, t = x - Math.floor(x), a = contact.anchors, w = contact.weights;
    out?.set(a[i * 3] + (a[j * 3] - a[i * 3]) * t, a[i * 3 + 1] + (a[j * 3 + 1] - a[i * 3 + 1]) * t, a[i * 3 + 2] + (a[j * 3 + 2] - a[i * 3 + 2]) * t);
    return w[i] + (w[j] - w[i]) * t;
  }

  /** Bend one leg so its ankle meets `target`, keeping the knee's plane and the foot's own angle. */
  private plant(leg: Leg, target: THREE.Vector3, weight: number) {
    const { vB: a, vC: b, vD: c, vE: goal, vF: direction, vG: pole, vH: knee, vK: v } = this, links = this.links, upper = links[leg.upper], lower = links[leg.lower], ankle = links[leg.ankle];
    a.copy(upper.p); b.copy(lower.p); c.copy(ankle.p); const foot = this.qC.copy(ankle.q);
    goal.copy(c).lerp(target, weight); direction.copy(goal).sub(a);
    const l1 = a.distanceTo(b), l2 = b.distanceTo(c), distance = clamp(direction.length(), Math.abs(l1 - l2) + .001, l1 + l2 - .001);
    if (l1 < .001 || l2 < .001 || !Number.isFinite(distance)) return;
    direction.normalize();
    pole.copy(b).sub(a); pole.addScaledVector(direction, -pole.dot(direction));
    if (pole.lengthSq() < 1e-7) pole.set(0, 0, 1).addScaledVector(direction, -direction.z);
    pole.normalize();
    const along = (l1 * l1 - l2 * l2 + distance * distance) / (2 * distance);
    knee.copy(a).addScaledVector(direction, along).addScaledVector(pole, Math.sqrt(Math.max(0, l1 * l1 - along * along)));
    this.aim(leg.upper, b.sub(a), knee.sub(a));
    this.aim(leg.lower, c.copy(ankle.p).sub(lower.p), v.copy(goal).sub(lower.p));
    this.turnTo(leg.ankle, foot);
  }
  /** Turn a link so that `from` points along `to`, and carry everything below it. */
  private aim(link: number, from: THREE.Vector3, to: THREE.Vector3) {
    this.turnTo(link, this.qA.setFromUnitVectors(from.normalize(), to.normalize()).multiply(this.links[link].q));
  }
  private turnTo(link: number, world: THREE.Quaternion) {
    const { node, parent } = this.links[link];
    if (parent >= 0) node.quaternion.copy(this.qB.copy(this.links[parent].q).invert()).multiply(world); else node.quaternion.copy(world);
    this.reach(undefined, link);
  }
}
