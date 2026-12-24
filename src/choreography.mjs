import { clamp } from './analysis.mjs';
import { combinationNames } from './motions.mjs';
import { castStyles, castable, danceStyles, styleOf, touchFor } from './styles.mjs';

export const smooth = x => { x = clamp(x); return x * x * x * (x * (x * 6 - 15) + 10); };
/**
 * How far ahead of the song a keyed dance runs, in seconds: a hit is seen when the limb stops, not while
 * it is still braking. Captured moves were placed on their beat as danced, and wait this long beside keyed ones.
 */
export const LEAD = .05;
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
  // Captured dances: seven open the show, the rest arrive with the later drops.
  'sunset-shuffle': 2, 'loft-house': 2, 'weekend-shuffle': 3,
  'disco-floor': 2, 'funk-locking': 2, 'solo-charleston': 3,
};
export const actNames = ['Opening', 'First drop', 'Second drop', 'Finale'];
// Songs with fewer than three drops spread the tiers over the drops they have;
// their last drop still opens the finale vocabulary. Without any drop, the
// song's thirds take the place of acts.
export function actAt(impacts, beat, span = { startBeat: 0, endBeat: 1 }) {
  // Live input cannot know how many drops are coming: each drop opens the next act.
  if (span.live) return Math.min(3, impacts.filter(c => c.beat <= beat + 1e-6).length);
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
  // Shapes the newer styles are built on; the first six serve every style.
  { name: 'Hit / hit / hold', counts: [4, 2, 2, 8], families: ['hits', 'arms', 'hits', 'footwork'], groove: 0 },
  { name: 'Eight-count phrases', counts: [8, 8], families: ['footwork', 'hits'], groove: 0 },
  { name: 'Call / response', counts: [4, 4, 8], families: ['hits', 'arms', 'footwork'], groove: 0 },
  { name: 'Phrase / two accents', counts: [8, 4, 4], families: ['footwork', 'hits', 'arms'], groove: 0 },
  { name: 'Held phrase', counts: [16], families: ['footwork'], groove: 0 },
];
/** Whether a style is danced with keyed moves, which carry their own timing. */
const isKeyed = style => !!danceStyles[style]?.keyed;
const sharedMotifs = 6;

// Moves keyed for a style (moves.mjs) say which parts of a song they were made
// for. Short of one, a move from a neighbouring part will do, nearest first.
const kin = {
  calm: ['release', 'groove'], release: ['calm', 'groove'], groove: ['answer', 'drive'], answer: ['groove', 'drive'], drive: ['answer', 'groove', 'impact'],
  rise: ['lift', 'calm', 'groove'], lift: ['rise', 'surge', 'answer'], surge: ['lift', 'drive'], suspense: ['rise', 'lift', 'calm'], impact: ['drive', 'surge'],
};
const stretch = (move, role) => { if (move.roles.includes(role)) return 0; const i = kin[role].findIndex(r => move.roles.includes(r)); return i < 0 ? undefined : .5 + i * .3; };
/** The move itself, whichever side it is danced on. */
const original = (p, index) => p.mirrorOf ?? index;

function motifAt(beat, styleAt, variety = .8) {
  const phrase = Math.max(0, Math.floor(beat / 16)), own = danceStyles[styleAt(phrase * 16)]?.motifs;
  let index = own ? own[phrase % own.length] : phrase % sharedMotifs;
  // Variety: hold a move through the phrase, change on the eights, or answer in fours every time.
  if (own) index = variety < .3 ? 10 : variety < .6 ? 7 : variety > .9 && index === 7 ? 8 + phrase % 2 : index;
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

// The style's touch reshapes time between counts and never across them: zero
// displacement on every whole count, so steps stay on the beat. A snap arrives
// early and settles there; swing plays the song's off-beats late.
function shape(count, beat, segment) {
  if (segment.snap) count -= segment.snap * Math.sin(2 * Math.PI * count) / (2 * Math.PI);
  if (segment.swing) count -= segment.swing * .045 * segment.rate * (1 - Math.cos(2 * Math.PI * beat));
  return count;
}

export function phaseAt(segment, beat, upper = false) {
  if (segment.lag) beat -= segment.lag;
  const phase = upper ? segment.upperPhase : segment.phase, beats = upper ? segment.upperBeats : segment.nativeBeats;
  return segment.snap || segment.swing ? shape(phase * beats + travel(segment, beat), beat, segment) / beats : phase + travel(segment, beat) / beats;
}

/**
 * How many of a take's own counts pass per beat: half, single or double time,
 * whichever keeps its steps near the speed they were danced at. `tempo` is the
 * take's measured BPM. Without one, the section's pace is used as it is.
 */
export function stepRate(bpm, tempo, pace = 1, { fastest = 1.36, slowest = .62 } = {}) {
  if (!tempo) return pace;
  let rate = pace >= 2 ? 2 : pace < .7 ? .5 : 1;
  while (rate > .5 && bpm * rate > tempo * fastest) rate /= 2;
  while (rate < 2 && bpm * rate < tempo * slowest && bpm * rate * 2 <= tempo * fastest) rate *= 2;
  return rate;
}
const speedCost = (bpm, tempo, rate) => tempo ? Math.min(1.2, Math.abs(Math.log2(bpm * rate / tempo))) : 0;
const fits = (p, style) => { const own = danceStyles[style]?.moves; return own ? own.has(p.id) : !p.styles || p.styles.includes(style); };

// Half, single or double time for a counted take: the pace the section asks
// for, halved while it would rush the steps more than 30% past the tempo they
// were danced at.
export function countedRate(bpm, tempo = 124, pace = 1) {
  let rate = pace >= 2 ? 2 : pace <= .5 ? .5 : 1;
  while (rate > .5 && bpm * rate > tempo * 1.3) rate /= 2;
  return rate;
}

// Reserve uninterrupted musical spans before adding the short call/answer
// accents. A long take starts at its beginning, keeps its own arms and travels
// through the original sequence instead of jumping to a new eighth every bar.
function sectionRoutines(data, profiles, options, impacts, toBeat, styleAt) {
  if (data.silent) return [];
  const span = { startBeat: toBeat(data.from ?? 0), endBeat: toBeat(data.duration), live: !!data.live };
  const style = options.style ?? 'cinematic', seed = options.seed ?? 0;
  // A take that ends where it began can go round again; anything else stops at its last count.
  const candidates = profiles.map((p, motion) => ({ ...p, motion, room: p.loop && p.beats < 24 ? p.beats * Math.ceil(24 / p.beats) : p.beats })).filter(p =>
    p.routine && p.room >= 16 && fits(p, style));
  if (!candidates.length) return [];
  const sections = [];
  for (const phrase of data.phrases) {
    if (phrase.energy < .16 || !['drop', 'groove'].includes(phrase.kind)) continue;
    const start = Math.max(span.startBeat, toBeat(phrase.start)), end = Math.min(toBeat(data.duration), toBeat(phrase.end));
    const previous = sections.at(-1);
    if (previous && previous.kind === phrase.kind && Math.abs(previous.end - start) < .001 && previous.pace === phrase.pace) previous.end = end;
    else sections.push({ start, end, kind: phrase.kind, energy: phrase.energy, pace: phrase.pace });
  }
  const windows = [], uses = new Map(), resume = new Map();
  for (const section of sections) {
    let spans = [[section.start, section.end]];
    // Preserve the complete anticipation and the first four impact counts.
    for (const impact of impacts) spans = spans.flatMap(([a, b]) => {
      const left = impact.beat - 16, right = impact.beat + (isKeyed(styleAt(impact.beat)) ? 8 : 4);
      if (right <= a || left >= b) return [[a, b]];
      return [[a, Math.min(b, left)], [Math.max(a, right), b]].filter(([a, b]) => b - a >= 16);
    });
    for (const [a, b] of spans) {
      let start = Math.ceil(a / 4) * 4;
      while (b - start >= 16) {
        const room = Math.floor((b - start) / 4) * 4;
        const subdivision = data.bpm < 95 && section.kind === 'drop' ? 2 : 1;
        const pace = options.pace === 'half' ? .5 : options.pace === 'full' ? subdivision : (section.pace <= .5 ? .5 : 1) * subdivision;
        // Takes without a measured tempo were recorded near 120 BPM. Double
        // subdivision on half-time bass music may not push a whole routine more
        // than 10% past that, where fast arm snaps outrun the body.
        const baseRate = Math.min(132 / data.bpm, pace), flavor = styleAt(start);
        let best;
        const act = actAt(impacts.filter(c => !c.expected), start, span);
        for (const p of candidates) {
          if (!unlocked(p.id, act) || !fits(p, flavor)) continue;
          if (p.family === 'martial' && (section.kind !== 'drop' || section.energy < .55)) continue;
          // An exact half, single or double rate lands every step on the beat.
          // A counted take may fill twice the span, and a later use carries on
          // from the phrase where the last one stopped.
          const rate = !p.tempo ? baseRate : options.pace === 'half' ? .5 : stepRate(data.bpm, p.tempo, pace, { fastest: 1.3, slowest: pace <= .5 ? .45 : .62 });
          const from = p.counted ? resume.get(p.id) ?? 0 : 0, left = Math.max(16, Math.floor((p.room - from) / rate / 4 + 1e-6) * 4);
          // Keyed styles: half a routine at a time, so the moves made for this part of the song get their turn in between.
          let counts = Math.min(room, p.roles ? 32 : p.counted && style !== 'cinematic' ? 128 : 64, left);
          // Showcase may change style before the span is over.
          while (counts > 16 && styleAt(start + counts - 1) !== flavor) counts -= 4;
          if (styleAt(start + counts - 1) !== flavor) continue;
          // Prefer a whole take that fits. Slower user-selected pace can use a
          // substantial excerpt, but never speed up just to squeeze it in. Any
          // 32 counts of a counted take already read as a routine.
          const completion = p.counted ? Math.min(1, counts / 32) : Math.min(1, counts * rate / p.beats);
          if (completion < .45) continue;
          const cost = (uses.get(p.id) ?? 0) * 1.2 + (windows.at(-1)?.motion === p.motion ? 2 : 0) +
            (1 - completion) * .6 + Math.abs(p.energy - section.energy) * .5 + noise(start * 7 + p.motion * 31 + seed * 911) * .4 +
            (debutAct[p.id] === act && !uses.has(p.id) ? -.9 : 0) + (p.counted ? -.1 : 0) +
            speedCost(data.bpm, p.tempo, rate) * .9 + (danceStyles[flavor]?.own?.includes(p.id) ? -.6 : 0) + (p.roles && from ? -2.5 : 0); // A keyed routine is finished before it is danced on the other side.
          if (!best || cost < best.cost) best = { motion: p.motion, counts, cost, from, rate: p.tempo ? rate : Math.min(rate, p.beats / counts) };
        }
        if (!best) break;
        const p = profiles[best.motion];
        windows.push({ startBeat: start, endBeat: start + best.counts, motion: best.motion, rate: best.rate, flavor, phase: best.from / p.beats, role: section.kind === 'drop' ? 'drive' : 'groove' });
        if (p.counted) {
          // Resume on the next eight-count phrase; start over once too little is left.
          const next = Math.ceil((best.from + best.counts * best.rate) / 8 - 1e-9) * 8;
          resume.set(p.id, p.beats - next >= 16 ? next : 0);
        }
        uses.set(p.id, (uses.get(p.id) ?? 0) + 1);
        start += best.counts + (p.roles ? 16 : 8); // Let short accents answer each sustained take.
      }
    }
  }
  return windows;
}

/**
 * Plan the whole dance. Every span between musical boundaries becomes a slot
 * with a role; a beam search then chooses the moves together rather than one at
 * a time, so a move is picked for where it leads as well as how it is reached.
 * `options.seed` gives another dance to the same song.
 */
export function arrange(data, profiles, options = {}) {
  if (!profiles.length) return [];
  // An imported library has none of a style's moves; it is danced as it comes.
  const known = new Set(profiles.map(p => p.id)), available = castable.filter(id => danceStyles[id].own.every(move => known.has(move)));
  const style = available.includes(options.style) ? options.style : 'cinematic', complexity = options.complexity ?? .8, seed = options.seed ?? 0;
  const period = 60 / data.bpm, toBeat = time => (time - data.offset) / period;
  // Tracked songs place each drop on a beat of their own grid; stay exactly on it.
  const cueBeat = time => { const beat = toBeat(time), whole = Math.round(beat); return data.beats?.length && Math.abs(beat - whole) < .4 ? whole : beat; };
  // Live input plans a window: from `data.from` to a horizon ahead of the beat.
  const startBeat = toBeat(data.from ?? 0), endBeat = toBeat(data.duration);
  const impacts = data.cues.filter(c => c.type === 'impact').map(c => ({ ...c, beat: cueBeat(c.time) }));
  // An expected (live, predicted) drop shapes the build like a real one, but
  // only a detected drop counts toward acts or triggers the release.
  const approaching = [...impacts, ...(data.expected ?? []).map(c => ({ ...c, beat: toBeat(c.time), expected: true }))].sort((a, b) => a.beat - b.beat);
  const cast = style === 'cinematic' && available.length ? castStyles(data, toBeat, seed, available) : undefined, styleAt = beat => cast ? cast(beat) : style;
  // One clock for the whole plan: with keyed moves in it, everything runs ahead by LEAD and captured moves hold back by as much.
  const led = cast ? available.some(isKeyed) : isKeyed(style), lag = led ? LEAD * data.bpm / 60 : 0;
  const routines = sectionRoutines(data, profiles, { ...options, style }, approaching, toBeat, styleAt);
  const points = new Set([startBeat, endBeat]);
  for (let b = 0; b < endBeat; b += 16) {
    const motif = motifAt(b, styleAt, complexity);
    let edge = b;
    for (const count of motif.counts) { if (edge > startBeat && edge < endBeat) points.add(edge); edge += count; }
  }
  const builds = (data.builds ?? []).map(b => ({ ...b, gapBeat: b.gap !== null && b.gap !== undefined ? toBeat(b.gap) : b.endBeat - 1 }));
  for (const c of approaching) for (const distance of [-16, -8, -4, -1, 0, 4, 8, 16, 32]) {
    const b = c.beat + distance; if (b > startBeat && b < endBeat) points.add(b);
  }
  // A measured build replaces the generic countdown: its start, the surge
  // four counts out, and the gap where the dancer freezes.
  for (const build of builds) {
    const impact = approaching.find(c => Math.abs(c.beat - build.endBeat) < 1);
    if (!impact) continue;
    for (const b of [build.startBeat, impact.beat - 4, Math.min(impact.beat - .5, build.gapBeat)]) if (b > startBeat && b < endBeat) points.add(b);
    for (const b of [impact.beat - 16, impact.beat - 1]) if (b < build.startBeat || b > build.gapBeat) points.delete(b);
  }
  for (const p of data.phrases) for (const time of [p.start, p.end]) {
    const beat = toBeat(time); if (beat > startBeat && beat < endBeat) points.add(beat);
  }
  // A keyed release takes a whole phrase to land and recover.
  for (const c of approaching) if (isKeyed(styleAt(c.beat))) for (const point of points) if (point > c.beat + 1e-6 && point < c.beat + 8 - 1e-6 && !approaching.some(o => Math.abs(o.beat - point) < 1e-6)) points.delete(point);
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
  const slots = [];
  for (let i = 0; i < boundaries.length - 1; i++) {
    const start = boundaries[i], end = boundaries[i + 1], middle = (start + end) / 2;
    const routine = routines.find(r => Math.abs(r.startBeat - start) < 1e-8);
    const motif = motifAt(middle, styleAt, complexity), flavor = routine?.flavor ?? styleAt(middle), keyed = isKeyed(flavor);
    const time = data.offset + middle * period;
    const phrase = data.phrases.find(p => time >= p.start && time < p.end) ?? data.phrases.at(-1);
    const next = approaching.find(c => c.beat > middle), last = impacts.findLast(c => c.beat <= middle);
    const until = next ? next.beat - middle : Infinity, since = last ? middle - last.beat : Infinity;
    let role = phrase?.pace <= .5 ? 'calm' : 'groove';
    if (phrase?.kind === 'outro' || phrase?.kind === 'break') role = 'release';
    if (since < 4 || keyed && last && Math.abs(last.beat - start) < .3) role = 'impact'; else if (since < 32 && phrase?.kind === 'drop') role = Math.floor(since / 4) % 2 ? 'answer' : 'drive';
    else if (phrase?.kind === 'drop') role = i % 3 === 1 ? 'answer' : 'drive';
    const build = builds.find(b => next && Math.abs(next.beat - b.endBeat) < 1 && middle >= b.startBeat);
    if (build) role = middle >= build.gapBeat || until <= .5 ? 'suspense' : until <= 4 ? 'surge' : until <= 8 ? 'lift' : 'rise';
    else if (until <= 16) role = until <= 1 ? 'suspense' : until <= 8 ? 'lift' : 'rise';
    if (data.silent || (phrase?.energy ?? 0) < .025) role = 'calm';
    if (routine) role = routine.role;
    const energy = clamp(phrase?.energy ?? .4);
    // Keyed moves are as slow as their part of the song already.
    const pace = keyed ? 1 : role === 'calm' || role === 'release' ? .5 : role === 'rise' ? .7 : 1;
    // Slow half-time bass music still has energetic eighth-note footwork at the
    // drop. Quiet passages retain their slower count; no global speed boost.
    // A surge doubles its count so the body accelerates with the snare roll.
    const subdivision = (data.bpm < 95 && ['impact', 'drive', 'answer', 'lift'].includes(role) ? 2 : 1) * (role === 'surge' && data.bpm < 150 ? 2 : 1);
    const count = options.pace === 'half' ? (role === 'surge' ? 1 : .5) : options.pace === 'full' ? subdivision : pace * subdivision;
    // Lead-line presence over this span: arms and flow carry a vocal.
    const vocal = data.vocal?.length ? meanOver(data.vocal, data.dt, Math.max(0, data.offset + start * period), data.offset + end * period) : 0;
    const act = actAt(impacts, middle, { startBeat, endBeat, live: !!data.live });
    // The section changes as this span ends: some styles finish on a held pose.
    const turn = !build && ['drive', 'answer', 'groove'].includes(role) && end - start >= 4 && data.phrases.some((p, j) => j && p.kind !== data.phrases[j - 1].kind && Math.abs(toBeat(p.start) - end) < .3);
    slots.push({
      i, start, end, middle, routine, motif, role, energy, pace, count, vocal, act, build, flavor, drop: impacts.filter(c => c.beat <= middle).length, since,
      singing: vocal > .55 && ['groove', 'answer', 'calm', 'release', 'rise'].includes(role),
      button: turn && noise(Math.round(end) * 17 + seed * 7) < styleOf(flavor).touch.button,
    });
  }

  let beam = [{ cost: 0, used: new Uint8Array(profiles.length), recent: [], martialEnd: -Infinity, hook: -1, parent: null, pick: null }];
  for (const slot of slots) beam = extend(beam, slot, { data, profiles, options, seed });
  const picks = []; for (let state = beam[0]; state.pick; state = state.parent) picks.unshift(state.pick);

  const sequence = [];
  picks.forEach((best, i) => {
    const { start, end, routine, motif, role, energy, pace, vocal, act, drop, flavor, build, singing, button } = slots[i], chosen = profiles[best.motion], { rate } = best;
    let upper = best.motion, upperPhase = best.phase, upperWeight = 0;
    const authored = !!chosen.roles;
    if (!routine && !chosen.fullBody && !chosen.counted && !chosen.routine && complexity > .1 && chosen.family === 'footwork' && role !== 'suspense') {
      const own = danceStyles[flavor]?.moves;
      const upperPool = profiles.map((p, index) => ({ ...p, index })).filter(p => p.upper && p.index !== best.motion && unlocked(p.id, act) && Math.abs(p.energy - energy) < .5 && speedCost(data.bpm, p.tempo, rate) < .55);
      const choices = own ? upperPool.filter(p => own.has(p.id)) : upperPool;
      const selected = choices[Math.floor(noise(Math.round(start) * 79 + 11 + seed * 5) * choices.length)];
      if (selected) {
        upper = selected.index; upperWeight = complexity * (role === 'impact' ? .32 : singing ? .7 : .52);
        let score = Infinity;
        for (const phase of entries(selected, start, rate)) { const cost = signatureCost(chosen.signature(best.phase), selected.signature(phase), true); if (cost < score) { score = cost; upperPhase = phase; } }
      }
    }
    // Later acts open the body up: wider alternating facing in the finale.
    const reach = act >= 3 ? 1.5 : act === 2 ? 1.2 : 1, touch = touchFor(flavor, role, energy);
    // Snapping concentrates a step into part of its count; never past what a body can do.
    const speed = chosen.tempo ? data.bpm * rate / chosen.tempo : 1, strike = chosen.family === 'martial';
    // Every style marks the count a little; a take with no clear beat of its own needs it more.
    const mark = role === 'calm' || role === 'release' || flavor === 'flow' ? .08 : chosen.by === 'weak' ? .36 : .2;
    const snap = authored || role === 'suspense' || strike || chosen.family === 'turn' ? 0 : Math.min(Math.max(touch.snap * (chosen.routine ? .75 : 1), mark), Math.max(0, 1.75 / speed - 1));
    sequence.push({ motion: best.motion, phase: best.phase, index: i, act, drop, actName: actNames[Math.min(act, actNames.length - 1)], phrase: motif.phrase, slot: motif.slot, motif: motif.name, groove: authored || ['calm', 'release', 'suspense'].includes(role) ? 0 : motif.groove, facing: authored || chosen.family === 'turn' ? 0 : (motif.slot % 2 ? -1 : 1) * (flavor === 'street' ? .22 : .14) * reach, startBeat: start, endBeat: end, start: Math.max(0, data.offset + start * period), end: Math.min(data.duration, data.offset + end * period), role, combo: role === 'impact' && drop ? `Drop ${drop} · ${combinationNames.impact}` : best.hook ? 'The hook returns' : ['groove', 'drive', 'answer'].includes(role) ? motif.name : role === 'surge' && rate < 2 ? 'The final push' : combinationNames[role], energy, pace, rate, nativeBeats: chosen.beats, upper, upperPhase, upperBeats: profiles[upper].beats, upperWeight, hold: role === 'suspense' ? Math.min(build ? 2 : .8, end - start) : button && !routine && !chosen.fullBody ? 2 : 0, vocal, matchCost: best.cost, label: chosen.label + (upperWeight ? ` + ${profiles[upper].label}` : ''), flavor, flavorLabel: danceStyles[flavor]?.moves ? styleOf(flavor).label : '', blend: styleOf(flavor).blend, authored, led, lag: authored ? 0 : lag, snap, swing: role === 'suspense' || strike ? 0 : touch.swing, bounce: touch.bounce, hit: touch.hit, sway: touch.sway });
    if (routine) Object.assign(sequence.at(-1), { routine: true, groove: 0, facing: 0, motif: 'Section routine', combo: `${chosen.label} / ${Math.round(end - start)} counts` });
    else if (chosen.fullBody) Object.assign(sequence.at(-1), { fullBody: true, groove: 0, facing: 0, combo: role === 'impact' && drop ? `Drop ${drop} · ${chosen.label}` : `${strike ? 'Martial accents' : 'Party moves'} / ${chosen.label}` });
  });
  return sequence;
}

const BEAM = 6, SHORTLIST = 16;
// Whole gestures loop an exact number of times, returning to their stance at the end.
const gestureRate = (p, length, rate) => { const cycles = Math.max(1, Math.floor(length * rate / p.beats + 1e-8)); return cycles * p.beats / length; };
/** Phases at which a take can be entered with its counts on the song's beat at `rate`. */
function entries(p, start, rate) {
  if (p.fullBody && !p.routine) return [0];
  let lead = fract(rate * start); if (lead < 1e-4 || lead > 1 - 1e-4) lead = 0;
  const step = p.mirrored ? 4 : p.counted || p.routine ? 8 : p.beats <= 12 ? 2 : 4, out = [];
  for (let count = 0; count + step / 2 <= p.beats; count += step) out.push((count + lead) / p.beats);
  return out;
}
/** Which moves suit a role in a style that brings its own vocabulary. */
const suits = {
  calm: p => p.energy <= .6, release: p => p.energy <= .65, rise: p => p.energy <= .75, suspense: p => ['hits', 'arms', 'flow', 'reach'].includes(p.family) && !p.counted,
  lift: p => p.energy >= .5, surge: p => p.energy >= .65 && !p.counted, impact: p => p.energy >= .8, drive: p => p.energy >= .7, groove: p => p.energy >= .4, answer: p => p.energy >= .35,
};
function poolFor(role, flavor, profiles) {
  const own = danceStyles[flavor]?.moves;
  if (!own) return new Set(pools[role]);
  const short = profiles.filter(p => own.has(p.id) && (!p.routine || p.counted)), suited = short.filter(suits[role]);
  return new Set((suited.length >= 2 ? suited : short).map(p => p.id));
}

/** Try every sensible move in one slot after each plan in the beam; keep the best few. */
function extend(beam, slot, { data, profiles, options, seed }) {
  const { start, end, role, energy, motif, act, routine, singing, flavor } = slot, length = end - start;
  const follow = (state, pick, cost) => {
    const p = profiles[pick.motion], move = original(p, pick.motion), used = state.used.slice(); used[move]++;
    const recent = [...state.recent.slice(-9), move];
    const call = motif.slot === 0 ? { phrase: motif.phrase, motion: move } : state.call;
    // The first full move after the first drop becomes the song's hook.
    const hook = state.hook < 0 && !routine && slot.drop === 1 && role !== 'impact' && p.family !== 'martial' && length >= 4 ? move : state.hook;
    const segment = { startBeat: start, endBeat: end, phase: pick.phase, rate: pick.rate, nativeBeats: p.beats };
    return { cost, used, recent, call, hook, landed: slot.role === 'impact' ? pick.motion : state.landed, hooked: pick.hook ? slot.drop : state.hooked, martialEnd: p.family === 'martial' ? end : state.martialEnd, segment, parent: state, pick };
  };
  if (routine) {
    const pick = { motion: routine.motion, phase: routine.phase ?? 0, rate: routine.rate, cost: 0 };
    return beam.map(state => follow(state, pick, state.cost));
  }
  const pool = poolFor(role, flavor, profiles), home = new Set(danceStyles[flavor]?.own);
  const open = id => unlocked(id, act), opened = profiles.some(p => pool.has(p.id) && open(p.id));
  const excerpts = ['groove', 'drive', 'answer', 'lift', 'impact'].includes(role);
  const desired = role === 'impact' || role === 'drive' || role === 'surge' ? .9 : role === 'calm' || role === 'release' ? .25 : energy;
  const quiet = ['calm', 'release', 'rise'].includes(role), choices = [];
  for (let m = 0; m < profiles.length; m++) {
    // Eight counts out of a long dance: any that was filmed to a count, and a style's own whose beat was measured.
    const p = profiles[m], excerpt = excerpts && (p.counted || p.routine && home.has(p.id) && p.tempo && p.by !== 'weak');
    if (p.roles) {
      const off = p.style === flavor && !p.routine ? stretch(p, role) : undefined; if (off === undefined) continue;
      const rate = options.pace === 'half' ? slot.count : stepRate(data.bpm, p.tempo, slot.count, role === 'surge' ? { fastest: Math.max(1.36, (p.fastest ?? 0) / p.tempo) } : undefined), danced = length * rate, phrase = p.mirrored ? 4 : p.beats;
      // Cutting a phrase short is fine while a build closes in, and nowhere else.
      const whole = danced > phrase - .1 && Math.abs(danced / phrase - Math.round(danced / phrase)) < .05 || ['lift', 'surge', 'suspense'].includes(role);
      choices.push({ m, p, rate, debut: 0, cost: Math.abs(p.energy - desired) * .3 + off + (p.family === motif.family ? -.12 : 0) + (singing && ['flow', 'arms', 'reach'].includes(p.family) ? -.2 : 0) + (role === 'surge' ? rate < slot.count ? .9 : 0 : speedCost(data.bpm, p.tempo, rate) * .8) + (whole ? 0 : .35) });
      continue;
    }
    if (!pool.has(p.id) && !excerpt || p.routine && !p.counted && !excerpt || opened && !open(p.id) || !fits(p, flavor)) continue;
    let rate = options.pace === 'half' ? slot.count : stepRate(data.bpm, p.tempo, slot.count, { fastest: role === 'surge' ? 2.25 : 1.36, slowest: quiet ? .42 : .62 });
    // Give recognizable gestures and strikes enough time to return to their
    // starting stance. Never enter a kick halfway through its extension.
    if (p.fullBody && p.beats > length * rate + 1e-8) continue;
    if (p.family === 'martial' && (energy < .5 || !['impact', 'drive', 'answer', 'lift', 'groove'].includes(role))) continue;
    const natural = rate; if (p.fullBody) rate = gestureRate(p, length, rate);
    const family = (p.family === motif.family ? -.22 : 0) + (singing && ['flow', 'arms'].includes(p.family) ? -.3 : 0);
    // A style's own dances come before the ones it borrows.
    const own = home.has(p.id) ? -.45 : 0;
    const playful = p.fullBody && p.family !== 'martial' ? -.28 : 0;
    const debut = debutAct[p.id] === act ? (role === 'impact' ? -.8 : -.4) : 0;
    const cost = Math.abs(p.energy - desired) * .5 + family + own + playful + speedCost(data.bpm, p.tempo, rate) * .8 + Math.abs(Math.log2(rate / natural)) * 1.2
      // The last push doubles the count, so it goes to a move whose steps can take it.
      + (role === 'surge' && rate < slot.count ? .9 : 0);
    choices.push({ m, p, rate, cost, debut, martial: p.family === 'martial' });
  }
  // Nothing suits: fall back to any open short move.
  if (!choices.length) for (let m = 0; m < profiles.length; m++) if (!profiles[m].fullBody && !profiles[m].roles && fits(profiles[m], flavor)) choices.push({ m, p: profiles[m], rate: slot.count, cost: 0, debut: 0 });
  if (!choices.length) choices.push({ m: slot.i % profiles.length, p: profiles[slot.i % profiles.length], rate: slot.count, cost: 0, debut: 0 });
  choices.sort((a, b) => a.cost + a.debut - b.cost - b.debut || a.m - b.m);
  const strikes = choices.filter(c => c.martial), steps = choices.filter(c => !c.martial).slice(0, SHORTLIST);
  const accents = energy >= .5 && ['cinematic', 'battle'].includes(flavor) && strikes.length > 0;
  for (const c of [...strikes, ...steps]) c.phases ??= entries(c.p, start, c.rate).map((phase, k) => ({ phase, k, signature: c.p.signature(phase) }));

  const ends = new Map();
  beam.forEach((state, rank) => {
    const previous = state.segment, before = state.pick ? profiles[state.pick.motion] : undefined;
    const signature = previous ? before.signature(phaseAt(previous, start)) : null;
    const martialAccent = accents && before?.family !== 'martial' && start - state.martialEnd >= 8 &&
      (role === 'impact' || state.parent && slot.i && before?.routine && !before.counted || motif.phrase % 3 === 1);
    // Never the same move twice running, and never two strikes back to back.
    // Resolve a planted gesture through steps before a traveling turn;
    // overlapping that turn with its recovery twists the hips.
    // A keyed move may go straight round again on the other side, once.
    const last = state.recent.at(-1), twice = state.recent.length > 1 && state.recent.at(-2) === last;
    const otherSide = c => c.p.roles && state.pick && state.pick.motion !== c.m && original(c.p, c.m) === last;
    const allowed = c => state.pick?.motion !== c.m && !(twice && otherSide(c)) && !(c.martial && before?.family === 'martial') && !(c.p.family === 'turn' && before?.fullBody);
    let list = martialAccent ? strikes.filter(allowed) : []; if (!list.length) list = steps.filter(allowed).concat(flavor === 'battle' ? strikes.filter(allowed) : []);
    if (!list.length) list = steps.length ? steps : strikes;
    for (const c of list) {
      const move = original(c.p, c.m), again = otherSide(c) && ['groove', 'drive', 'calm', 'release'].includes(role);
      let repeat = 0; for (let j = 0; j < state.recent.length; j++) if (state.recent[j] === move) repeat += .16 + j / state.recent.length * .26;
      if (again) repeat = -.12;
      // A style lands every drop on its signature, but not on the same side twice.
      if (c.p.roles && role === 'impact' && state.landed === c.m) repeat += .5;
      // Whole-song freshness: every earlier use costs a little, and a move
      // debuting in this act is featured, strongly so on the drop itself.
      // Another eight counts of a long dance is hardly a repeat.
      const fresh = home.has(c.p.id) && c.p.beats >= 24 ? .35 : 1, worn = state.used[move] * .09 * fresh, debut = state.used[move] ? 0 : c.debut;
      const reprise = motif.index === 1 && motif.slot === 2 && state.call?.phrase === motif.phrase && state.call.motion === move ? -.35 : 0;
      // Each later drop brings the hook back once, like a chorus line.
      const hook = slot.drop > 1 && state.hook === move && state.hooked !== slot.drop && ['drive', 'answer'].includes(role) && slot.since > 3;
      const base = state.cost + c.cost + repeat * fresh + worn + debut + reprise + (hook ? -.9 : 0);
      for (const entry of c.phases) {
        const match = signature ? signatureCost(signature, entry.signature) : 0;
        const step = match * 2.4 + noise(Math.round(start * 4) * 25.7 + c.m * 13 + entry.k + seed * 911) * .22, cost = base + step;
        const key = c.m * 64 + entry.k, held = ends.get(key);
        if (!held || cost < held.cost - 1e-12) ends.set(key, { cost, rank, pick: { motion: c.m, phase: entry.phase, rate: c.rate, cost: cost - state.cost, hook } });
      }
    }
  });
  // Two entries of one move are nearly the same plan: keep the beam varied.
  const kept = new Map(), out = [];
  for (const end of [...ends.values()].sort((a, b) => a.cost - b.cost || a.pick.motion - b.pick.motion || a.pick.phase - b.pick.phase)) {
    const count = kept.get(end.pick.motion) ?? 0; if (count >= 2) continue;
    kept.set(end.pick.motion, count + 1); out.push(follow(beam[end.rank], end.pick, end.cost));
    if (out.length === BEAM) break;
  }
  return out;
}

/**
 * Live replanning keeps what is already being danced. Segments before `from`
 * stay as they were; the next plan takes over at `from`. A segment spanning
 * `from` finishes (a routine or gesture completes) unless `urgent` (a drop,
 * a build or a gap just arrived), when it hands over at `from`. Anything more
 * than 64 counts old is dropped.
 */
export function spliceLive(previous, next, from, urgent = false, clock = { offset: 0, period: .5 }) {
  const kept = previous.filter(s => s.startBeat < from && s.endBeat > from - 64).map(s => ({ ...s }));
  const spanning = kept.at(-1);
  let split = from;
  if (spanning && spanning.endBeat > from) {
    if (urgent) spanning.endBeat = from;
    else split = spanning.endBeat;
  } else if (spanning) split = spanning.endBeat;
  const incoming = next.filter(s => s.endBeat > split + 1).map(s => ({ ...s }));
  if (incoming.length) incoming[0].startBeat = split;
  else if (spanning) spanning.endBeat = Math.max(spanning.endBeat, next.at(-1)?.endBeat ?? spanning.endBeat);
  const time = beat => clock.offset + beat * clock.period;
  return [...kept, ...incoming].map((s, index) => ({ ...s, index, start: Math.max(0, time(s.startBeat)), end: time(s.endBeat) }));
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
  // However clipped the style, no change of move takes less than a quarter of a second.
  const width = index => Math.max(sequence[index].blend < 1 ? Math.min(.27 * bpm / 60, (sequence[index].endBeat - sequence[index].startBeat) * .7) : 0, Math.min((.32 + fluidity * .55) * bpm / 60, (sequence[index].endBeat - sequence[index].startBeat) * .7, (sequence[index - 1]?.endBeat - sequence[index - 1]?.startBeat || 4) * .7) * (sequence[index].role === 'impact' ? .6 : 1) * (sequence[index].blend ?? 1));
  if (lo > 0 && beat - sequence[lo].startBeat < width(lo) / 2) { left = lo - 1; right = lo; }
  if (right >= sequence.length) return [{ segment: sequence[lo], weight: 1 }];
  const w = width(right), mix = smooth((beat - sequence[right].startBeat) / Math.max(.01, w) + .5);
  if (mix <= 0) return [{ segment: sequence[left], weight: 1 }];
  if (mix >= 1) return [{ segment: sequence[right], weight: 1 }];
  return [{ segment: sequence[left], weight: 1 - mix }, { segment: sequence[right], weight: mix }];
}
