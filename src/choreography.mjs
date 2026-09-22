import { clamp } from './analysis.mjs';
import { combinationNames } from './motions.mjs';

export const smooth = x => { x = clamp(x); return x * x * x * (x * (x * 6 - 15) + 10); };
const fract = x => x - Math.floor(x);
const noise = x => fract(Math.sin(x * 127.1 + 311.7) * 43758.5453);
const pools = {
  calm: ['listening', 'rumba', 'body-wave', 'arm-wave'],
  groove: ['slide-step', 'salsa', 'snake', 'hiphop', 'rib-pops', 'samba-flow', 'samba-accents', 'robot', 'tutting', 'ymca', 'chicken-dance', 'twist', 'shuffle', 'african-rainbow'],
  rise: ['arm-wave', 'body-wave', 'slide-step', 'samba-flow'],
  lift: ['raise-roof', 'kick-step', 'arm-wave', 'locking', 'ymca', 'boxing-bounce', 'capoeira-ginga'],
  suspense: ['tutting', 'arm-wave', 'locking'],
  // The last counts of a build, at double time, before the gap.
  surge: ['running-man', 'kick-step', 'locking', 'rib-pops', 'freestyle', 'raise-roof', 'robot'],
  impact: ['uprock', 'kick-step', 'locking', 'running-man', 'raise-roof', 'side-kick', 'roundhouse', 'spinning-back-kick', 'eight-punch', 'crazy-legs', 'brooklyn-uprock'],
  drive: ['running-man', 'kick-step', 'uprock', 'hiphop', 'soul-spin', 'freestyle', 'samba-accents', 'locking', 'jab-cross', 'eight-punch', 'roundhouse', 'shuffle', 'crazy-legs', 'brooklyn-uprock'],
  answer: ['tutting', 'body-wave', 'robot', 'rib-pops', 'salsa', 'locking', 'boxing-bounce', 'capoeira-ginga', 'chicken-dance', 'twist', 'african-rainbow'],
  release: ['body-wave', 'rumba', 'salsa', 'arm-wave', 'listening'],
};
// Acts are counted by drops. Signature moves are held back until the drop that
// debuts them, so the vocabulary grows through the song instead of spending
// every showstopper in the first chorus. Unlisted moves are available from Act 1.
export const debutAct = {
  'uprock': 2, 'raise-roof': 2, 'soul-spin': 2, 'side-kick': 2, 'roundhouse': 2, 'brooklyn-uprock': 2,
  'thriller-strut': 2, 'k-pop': 2, 'charleston': 2, 'house-shuffle': 2, 'olodum': 2, 'african-rainbow': 2,
  'spinning-back-kick': 3, 'eight-punch': 3, 'crazy-legs': 3, 'capoeira-kicks': 3, 'thriller-finale': 3, 'robot-remix': 3,
};
export const actNames = ['Opening', 'First drop', 'Second drop', 'Finale'];
// Songs with fewer than three drops spread the tiers over the drops they have;
// their last drop still opens the finale vocabulary. Without any drop, the
// song's thirds take the place of acts.
export function actAt(impacts, beat, span = { startBeat: 0, endBeat: 1 }) {
  if (!impacts.length) return clamp(1 + Math.floor(3 * (beat - span.startBeat) / Math.max(1e-6, span.endBeat - span.startBeat)), 1, 3);
  const reached = impacts.filter(c => c.beat <= beat + 1e-6).length;
  return impacts.length >= 3 ? reached : Math.ceil(reached * 3 / impacts.length);
}
const unlocked = (id, act) => (debutAct[id] ?? 1) <= Math.max(1, act);
const motifs = [
  { name: 'Glide / isolate / release', counts: [8, 4, 4], families: ['footwork', 'arms', 'flow'], groove: .08 },
  { name: 'Call / answer / reprise', counts: [4, 4, 4, 4], families: ['hits', 'latin', 'hits', 'turn'], groove: -.06 },
  { name: 'Travel / double accent', counts: [8, 4, 2, 2], families: ['footwork', 'reach', 'hits', 'arms'], groove: .10 },
  { name: 'Wave / turn / resolve', counts: [4, 8, 4], families: ['flow', 'turn', 'latin'], groove: -.08 },
  { name: 'Lock / step / counterpoint', counts: [4, 4, 8], families: ['hits', 'footwork', 'latin'], groove: .06 },
  { name: 'Long-form flow', counts: [8, 8], families: ['latin', 'flow'], groove: 0 },
];

function motifAt(beat, style) {
  const phrase = Math.max(0, Math.floor(beat / 16));
  const index = style === 'flow' ? [0, 3, 5][phrase % 3] : style === 'street' ? [1, 2, 4, 0][phrase % 4] : phrase % motifs.length;
  const motif = motifs[index], local = ((beat % 16) + 16) % 16;
  let edge = 0, slot = 0;
  while (slot < motif.counts.length - 1 && local >= edge + motif.counts[slot]) edge += motif.counts[slot++];
  return { ...motif, index, phrase, slot, family: motif.families[slot] };
}

// Integrate a smooth slowdown into the final count instead of freezing a frame
// abruptly. Its velocity and acceleration reach zero at the held pose.
export function travel(segment, beat) {
  let x = beat - segment.startBeat;
  const length = segment.endBeat - segment.startBeat;
  if (segment.hold && x > length - segment.hold) {
    const u = clamp((x - length + segment.hold) / segment.hold);
    x = length - segment.hold + segment.hold * (u - 2.5 * u ** 4 + 3 * u ** 5 - u ** 6);
  }
  // A small, monotone syncopation: zero displacement and zero additional
  // velocity at whole counts, so longer phrases breathe without clock jumps.
  const groove = segment.hold ? 0 : (segment.groove ?? 0) * Math.sin(Math.PI * x) ** 3;
  return (x + groove) * segment.rate;
}

export function phaseAt(segment, beat, upper = false) {
  return (upper ? segment.upperPhase : segment.phase) + travel(segment, beat) / (upper ? segment.upperBeats : segment.nativeBeats);
}

// Reserve uninterrupted musical spans before adding the short call/answer
// accents. A long take starts at its beginning, keeps its own arms and travels
// through the original sequence instead of jumping to a new eighth every bar.
function sectionRoutines(data, profiles, options, impacts, toBeat) {
  if (data.silent) return [];
  const span = { startBeat: toBeat(0), endBeat: toBeat(data.duration) };
  const style = options.style ?? 'cinematic';
  const candidates = profiles.map((p, motion) => ({ ...p, motion })).filter(p =>
    p.routine && p.beats >= 16 && (!p.styles || p.styles.includes(style)) &&
    !(style === 'flow' && !['flow', 'latin'].includes(p.family)));
  if (!candidates.length) return [];
  const sections = [];
  for (const phrase of data.phrases) {
    if (phrase.energy < .16 || !['drop', 'groove'].includes(phrase.kind)) continue;
    const start = Math.max(toBeat(0), toBeat(phrase.start)), end = Math.min(toBeat(data.duration), toBeat(phrase.end));
    const previous = sections.at(-1);
    if (previous && previous.kind === phrase.kind && Math.abs(previous.end - start) < .001 && previous.pace === phrase.pace) previous.end = end;
    else sections.push({ start, end, kind: phrase.kind, energy: phrase.energy, pace: phrase.pace });
  }
  const windows = [], uses = new Map();
  for (const section of sections) {
    let spans = [[section.start, section.end]];
    // Preserve the complete anticipation and the first four impact counts.
    for (const impact of impacts) spans = spans.flatMap(([a, b]) => {
      const left = impact.beat - 16, right = impact.beat + 4;
      if (right <= a || left >= b) return [[a, b]];
      return [[a, Math.min(b, left)], [Math.max(a, right), b]].filter(([a, b]) => b - a >= 16);
    });
    for (const [a, b] of spans) {
      let start = Math.ceil(a / 4) * 4;
      while (b - start >= 16) {
        const available = Math.min(64, Math.floor((b - start) / 4) * 4);
        const subdivision = data.bpm < 95 && section.kind === 'drop' ? 2 : 1;
        // Takes are recorded near 120 BPM. Double subdivision on half-time bass
        // music may not push a whole routine more than 10% past its recording,
        // where fast arm snaps would exceed what the body can follow.
        const baseRate = Math.min(132 / data.bpm, options.pace === 'half' ? .5 : options.pace === 'full' ? subdivision : (section.pace <= .5 ? .5 : 1) * subdivision);
        let best;
        const act = actAt(impacts, start, span);
        for (const p of candidates) {
          if (!unlocked(p.id, act)) continue;
          if (p.family === 'martial' && (section.kind !== 'drop' || section.energy < .55)) continue;
          const counts = Math.min(available, Math.max(16, Math.ceil(p.beats / baseRate / 4) * 4));
          // Prefer a whole take that fits. Slower user-selected pace can use a
          // substantial excerpt, but never speed up just to squeeze it in.
          const completion = Math.min(1, counts * baseRate / p.beats);
          if (completion < .45) continue;
          const cost = (uses.get(p.id) ?? 0) * 1.2 + (windows.at(-1)?.motion === p.motion ? 2 : 0) +
            (1 - completion) * .6 + Math.abs(p.energy - section.energy) * .5 + noise(start * 7 + p.motion * 31) * .4 +
            (debutAct[p.id] === act && !uses.has(p.id) ? -.9 : 0);
          if (!best || cost < best.cost) best = { motion: p.motion, counts, cost, rate: Math.min(baseRate, p.beats / counts) };
        }
        if (!best) break;
        const p = profiles[best.motion];
        windows.push({ startBeat: start, endBeat: start + best.counts, motion: best.motion, rate: best.rate, role: section.kind === 'drop' ? 'drive' : 'groove' });
        uses.set(p.id, (uses.get(p.id) ?? 0) + 1);
        start += best.counts + 8; // Let short accents answer each sustained take.
      }
    }
  }
  return windows;
}

export function arrange(data, profiles, options = {}) {
  if (!profiles.length) return [];
  const style = options.style ?? 'cinematic', complexity = options.complexity ?? .8;
  const period = 60 / data.bpm, toBeat = time => (time - data.offset) / period;
  const startBeat = toBeat(0), endBeat = toBeat(data.duration);
  const impacts = data.cues.filter(c => c.type === 'impact').map(c => ({ ...c, beat: toBeat(c.time) }));
  const routines = sectionRoutines(data, profiles, options, impacts, toBeat);
  const points = new Set([startBeat, endBeat]);
  for (let b = 0; b < endBeat; b += 16) {
    const motif = motifAt(b, style);
    let edge = b;
    for (const count of motif.counts) { if (edge > startBeat && edge < endBeat) points.add(edge); edge += count; }
  }
  const builds = (data.builds ?? []).map(b => ({ ...b, gapBeat: b.gap !== null && b.gap !== undefined ? toBeat(b.gap) : b.endBeat - 1 }));
  for (const c of impacts) for (const distance of [-16, -8, -4, -1, 0, 4, 8, 16, 32]) {
    const b = c.beat + distance; if (b > startBeat && b < endBeat) points.add(b);
  }
  // A measured build replaces the generic countdown: its start, the surge
  // four counts out, and the gap where the dancer freezes.
  for (const build of builds) {
    const impact = impacts.find(c => Math.abs(c.beat - build.endBeat) < 1);
    if (!impact) continue;
    for (const b of [build.startBeat, impact.beat - 4, Math.min(impact.beat - .5, build.gapBeat)]) if (b > startBeat && b < endBeat) points.add(b);
    for (const b of [impact.beat - 16, impact.beat - 1]) if (b < build.startBeat || b > build.gapBeat) points.delete(b);
  }
  for (const p of data.phrases) for (const time of [p.start, p.end]) {
    const beat = toBeat(time); if (beat > startBeat && beat < endBeat) points.add(beat);
  }
  for (const routine of routines) {
    // Phrase times round-trip through seconds (e.g. 111.99999999999999).
    // Canonicalize both edges as well, or a microscopic segment kills blending.
    for (const point of points) if (point >= routine.startBeat - 1e-8 && point <= routine.endBeat + 1e-8) points.delete(point);
    points.add(routine.startBeat); points.add(routine.endBeat);
  }
  // Merge nearly coincident transient-aligned and regular count boundaries.
  const sorted = [...points].sort((a, b) => a - b), boundaries = [sorted[0]];
  for (const b of sorted.slice(1)) {
    if (b - boundaries.at(-1) < .3) {
      // Prefer the reserved edge to a nearby regular/transient count, without
      // leaving a millisecond-long accent immediately before the routine.
      const reserved = routines.some(r => r.startBeat === b || r.endBeat === b);
      if ((reserved || b === endBeat) && boundaries.length > 1) boundaries.pop();
      else if (b !== endBeat) continue;
    }
    boundaries.push(b);
  }
  const sequence = [], used = new Map();
  for (let i = 0; i < boundaries.length - 1; i++) {
    const start = boundaries[i], end = boundaries[i + 1], middle = (start + end) / 2;
    const routine = routines.find(r => Math.abs(r.startBeat - start) < 1e-8);
    const motif = motifAt(middle, style);
    if (style === 'club' && motif.slot % 2 === 1) motif.family = 'footwork';
    const time = data.offset + middle * period;
    const phrase = data.phrases.find(p => time >= p.start && time < p.end) ?? data.phrases.at(-1);
    const next = impacts.find(c => c.beat > middle), last = impacts.findLast(c => c.beat <= middle);
    const until = next ? next.beat - middle : Infinity, since = last ? middle - last.beat : Infinity;
    let role = phrase?.pace <= .5 ? 'calm' : 'groove';
    if (phrase?.kind === 'outro' || phrase?.kind === 'break') role = 'release';
    if (since < 4) role = 'impact'; else if (since < 32 && phrase?.kind === 'drop') role = Math.floor(since / 4) % 2 ? 'answer' : 'drive';
    else if (phrase?.kind === 'drop') role = i % 3 === 1 ? 'answer' : 'drive';
    const build = builds.find(b => next && Math.abs(next.beat - b.endBeat) < 1 && middle >= b.startBeat);
    if (build) role = middle >= build.gapBeat || until <= .5 ? 'suspense' : until <= 4 ? 'surge' : until <= 8 ? 'lift' : 'rise';
    else if (until <= 16) role = until <= 1 ? 'suspense' : until <= 8 ? 'lift' : 'rise';
    if (data.silent || (phrase?.energy ?? 0) < .025) role = 'calm';
    if (routine) role = routine.role;
    const energy = clamp(phrase?.energy ?? .4);
    const pace = role === 'calm' || role === 'release' ? .5 : role === 'rise' ? .7 : 1;
    // Slow half-time bass music still has energetic eighth-note footwork at the
    // drop. Quiet passages retain their slower count; no global speed boost.
    // A surge doubles its count so the body accelerates with the snare roll.
    const subdivision = (data.bpm < 95 && ['impact', 'drive', 'answer', 'lift'].includes(role) ? 2 : 1) * (role === 'surge' && data.bpm < 150 ? 2 : 1);
    const rate = routine?.rate ?? (options.pace === 'half' ? (role === 'surge' ? 1 : .5) : options.pace === 'full' ? subdivision : pace * subdivision);
    // Lead-line presence over this span: arms and flow carry a vocal.
    const vocal = data.vocal?.length ? meanOver(data.vocal, data.dt, Math.max(0, data.offset + start * period), data.offset + end * period) : 0;
    const singing = vocal > .55 && ['groove', 'answer', 'calm', 'release', 'rise'].includes(role);
    const previous = sequence.at(-1);
    const signature = previous ? profiles[previous.motion].signature(phaseAt(previous, start)) : null;
    let best, bestCost = Infinity;
    const act = actAt(impacts, middle, { startBeat, endBeat }), drop = impacts.filter(c => c.beat <= middle).length;
    const opened = pools[role].filter(id => unlocked(id, act));
    const permitted = opened.length ? opened : pools[role];
    const lastMartial = sequence.findLast(s => profiles[s.motion].family === 'martial');
    const martialAccent = !routine && energy >= .5 && ['cinematic', 'street'].includes(style) &&
      (!lastMartial || start - lastMartial.endBeat >= 8) &&
      (role === 'impact' || previous?.routine || motif.phrase % 3 === 1) &&
      profiles.some(p => p.family === 'martial' && !p.routine && permitted.includes(p.id) && p.beats <= (end - start) * rate + 1e-8);
    for (let m = 0; m < profiles.length; m++) {
      if (routine) break;
      const p = profiles[m], available = profiles.some(p => permitted.includes(p.id));
      if (available && !permitted.includes(p.id)) continue;
      if (!unlocked(p.id, act) && opened.length) continue;
      if (martialAccent && p.family !== 'martial') continue;
      if (p.styles && !p.styles.includes(style)) continue;
      // Resolve a complete planted gesture through steps/isolations before a
      // traveling turn; overlapping that turn with its recovery twists the hips.
      if (p.family === 'turn' && previous?.fullBody) continue;
      // Give recognizable gestures and strikes enough time to return to their
      // starting stance. Never enter a kick halfway through its extension.
      if (p.fullBody && p.beats > (end - start) * rate + 1e-8) continue;
      if (p.family === 'martial' && (energy < .5 || previous && profiles[previous.motion].family === 'martial')) continue;
      if (style === 'flow' && ['hits', 'turn'].includes(p.family) && role !== 'impact') continue;
      if (style === 'street' && p.family === 'latin' && profiles.length > 4) continue;
      for (let k = 0; k < (p.fullBody ? 1 : 8); k++) {
        const phase = k / 8, candidate = p.signature(phase);
        const match = signature ? signatureCost(signature, candidate) : 0;
        const repeat = previous?.motion === m ? 1.1 : sequence.slice(-10).reduce((sum, s, j, recent) => sum + (s.motion === m ? .12 + j / recent.length * .2 : 0), 0);
        const desired = role === 'impact' || role === 'drive' ? .9 : role === 'calm' || role === 'release' ? .25 : energy;
        const family = (p.family === motif.family ? -.22 : 0) + (singing && ['flow', 'arms'].includes(p.family) ? -.3 : 0);
        const club = style === 'club' && ['footwork', 'latin'].includes(p.family) ? -.35 : 0;
        const call = motif.index === 1 && motif.slot === 2 ? sequence.find(s => s.phrase === motif.phrase && s.slot === 0) : undefined;
        const reprise = call?.motion === m ? -.35 : 0;
        const playful = p.fullBody && p.family !== 'martial' ? -.18 : 0;
        // Whole-song freshness: every earlier use costs a little, and a move
        // debuting in this act is featured, strongly so on the drop itself.
        const worn = (used.get(m) ?? 0) * .07;
        const debut = debutAct[p.id] === act && !used.has(m) ? (role === 'impact' ? -.8 : -.4) : 0;
        const cost = match * 2.4 + Math.abs(p.energy - desired) * .5 + repeat + family + reprise + club + playful + worn + debut + noise(i * 103 + m * 13 + k) * .22;
        if (cost < bestCost) { bestCost = cost; best = { motion: m, phase }; }
      }
    }
    if (routine) { best = { motion: routine.motion, phase: 0 }; bestCost = 0; }
    best ??= { motion: i % profiles.length, phase: 0 };
    const chosen = profiles[best.motion];
    let upper = best.motion, upperPhase = best.phase, upperWeight = 0;
    if (!routine && !chosen.fullBody && complexity > .1 && chosen.family === 'footwork' && role !== 'suspense') {
      const upperPool = profiles.map((p, index) => ({ ...p, index })).filter(p => p.upper && p.index !== best.motion && unlocked(p.id, act) && Math.abs(p.energy - energy) < .5 && !(style === 'flow' && p.family === 'hits'));
      const selected = upperPool[Math.floor(noise(i * 79 + 11) * upperPool.length)];
      if (selected) {
        upper = selected.index; upperWeight = complexity * (role === 'impact' ? .32 : singing ? .7 : .52);
        let score = Infinity;
        for (let k = 0; k < 8; k++) { const cost = signatureCost(chosen.signature(best.phase), selected.signature(k / 8), true); if (cost < score) { score = cost; upperPhase = k / 8; } }
      }
    }
    used.set(best.motion, (used.get(best.motion) ?? 0) + 1);
    // Later acts open the body up: wider alternating facing in the finale.
    const reach = act >= 3 ? 1.5 : act === 2 ? 1.2 : 1;
    sequence.push({ ...best, index: i, act, drop, actName: actNames[Math.min(act, actNames.length - 1)], phrase: motif.phrase, slot: motif.slot, motif: motif.name, groove: ['calm', 'release', 'suspense'].includes(role) ? 0 : motif.groove, facing: chosen.family === 'turn' ? 0 : (motif.slot % 2 ? -1 : 1) * (style === 'street' ? .22 : .14) * reach, startBeat: start, endBeat: end, start: Math.max(0, data.offset + start * period), end: Math.min(data.duration, data.offset + end * period), role, combo: role === 'impact' && drop ? `Drop ${drop} · ${combinationNames.impact}` : ['groove', 'drive', 'answer'].includes(role) ? motif.name : combinationNames[role], energy, pace, rate, nativeBeats: chosen.beats, upper, upperPhase, upperBeats: profiles[upper].beats, upperWeight, hold: role === 'suspense' ? Math.min(build ? 2 : .8, end - start) : 0, vocal, matchCost: bestCost, label: chosen.label + (upperWeight ? ` + ${profiles[upper].label}` : '') });
    if (routine) Object.assign(sequence.at(-1), { routine: true, groove: 0, facing: 0, motif: 'Section routine', combo: `${chosen.label} / ${Math.round(end - start)} counts` });
    else if (chosen.fullBody) {
      const length = end - start, cycles = Math.max(1, Math.floor(length * rate / chosen.beats + 1e-8));
      Object.assign(sequence.at(-1), { fullBody: true, groove: 0, facing: 0, rate: cycles * chosen.beats / length, combo: role === 'impact' && drop ? `Drop ${drop} · ${chosen.label}` : `${chosen.family === 'martial' ? 'Martial accents' : 'Party moves'} / ${chosen.label}` });
    }
  }
  return sequence;
}

function meanOver(series, dt, a, b) {
  let sum = 0, n = 0;
  for (let i = Math.max(0, Math.floor(a / dt)); i < Math.min(series.length, Math.ceil(b / dt)); i += 4) { sum += series[i]; n++; }
  return n ? sum / n : 0;
}

export function signatureCost(a, b, upperOnly = false) {
  let cost = 0, weight = 0;
  for (let i = 0; i < Math.min(a.rotations.length, b.rotations.length); i += 4) {
    const joint = i / 4, w = upperOnly ? (joint >= 3 && joint < 9 ? 1 : .1) : joint >= 9 ? 1.5 : 1;
    const dot = Math.abs(a.rotations[i] * b.rotations[i] + a.rotations[i + 1] * b.rotations[i + 1] + a.rotations[i + 2] * b.rotations[i + 2] + a.rotations[i + 3] * b.rotations[i + 3]);
    cost += Math.acos(clamp(dot, -1, 1)) / Math.PI * w;
    cost += Math.min(2, Math.abs((a.velocities[joint] ?? 0) - (b.velocities[joint] ?? 0))) * .025 * w;
    weight += w;
  }
  return cost / Math.max(1, weight) + (upperOnly ? 0 : (a.contacts ?? []).reduce((sum, value, i) => sum + Math.abs(value - (b.contacts?.[i] ?? 0)) * .06, 0));
}

export function activeSegments(sequence, beat, bpm, fluidity = .8) {
  if (!sequence.length) return [];
  let lo = 0, hi = sequence.length - 1;
  while (lo < hi) { const mid = Math.ceil((lo + hi) / 2); if (sequence[mid].startBeat <= beat) lo = mid; else hi = mid - 1; }
  let left = lo, right = lo + 1;
  const width = index => Math.min((.32 + fluidity * .55) * bpm / 60, (sequence[index].endBeat - sequence[index].startBeat) * .7, (sequence[index - 1]?.endBeat - sequence[index - 1]?.startBeat || 4) * .7) * (sequence[index].role === 'impact' ? .6 : 1);
  if (lo > 0 && beat - sequence[lo].startBeat < width(lo) / 2) { left = lo - 1; right = lo; }
  if (right >= sequence.length) return [{ segment: sequence[lo], weight: 1 }];
  const w = width(right), mix = smooth((beat - sequence[right].startBeat) / Math.max(.01, w) + .5);
  if (mix <= 0) return [{ segment: sequence[left], weight: 1 }];
  if (mix >= 1) return [{ segment: sequence[right], weight: 1 }];
  return [{ segment: sequence[left], weight: 1 - mix }, { segment: sequence[right], weight: mix }];
}
