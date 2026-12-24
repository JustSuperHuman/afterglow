import { clamp } from './analysis.mjs';
import { moveCatalog } from './moves.mjs';

// A dance style is a vocabulary plus a way of moving. Ten are keyed in Blender
// (scripts/dances/styles) and nine are danced with captured moves (motions.mjs).
//   own     the moves that live in this style; every move lives in exactly one
//   moves   everything it may dance: a captured style borrows from its neighbours
//           for the parts of a song its own dances do not cover
//   tempo   where it sits most naturally
//   motifs  the phrase shapes it favours (see choreography.mjs)
//   blend   how long one move takes to become the next (1 flowing, .4 clipped)
//   parts   how well it suits each part of a song when Showcase casts one style
//           per section; `quiet` styles can also carry a near-silent passage
//   touch   how the song reaches the body on top of the moves:
//     snap    arrive early and lock on every count (0 flowing, 1 mechanical)
//     swing   the off-beat lands late, a shuffled triplet feel
//     bounce  knees and torso ride every beat
//     hit     chest, neck and arms contract on the drums
//     sway    hips and shoulders roll through the bar
//     button  share of section endings that finish on a held pose
// Keyed moves carry their own timing, so their styles never snap or swing.
const still = { snap: 0, swing: 0, bounce: 0, hit: 0, sway: 0, button: 0 };
const define = (label, note, options) => ({ label, note, blend: 1, ...options, touch: { ...still, ...options.touch } });
/** A style danced with its own keyed moves. */
const keyed = (id, label, note, options) => {
  const all = moveCatalog.filter(move => move.style === id);
  return [id, define(label, note, { ...options, keyed: true, tempo: all[0].tempo, own: all.filter(move => move.mirrorOf === undefined).map(move => move.id), moves: new Set(all.map(move => move.id)) })];
};
/** A style danced with captured moves. */
const captured = (id, label, note, { borrows, ...options }) => [id, define(label, note, { ...options, moves: new Set([...options.own, ...borrows]) })];

/** @typedef {{ label: string, note: string, blend: number, keyed?: boolean, tempo?: number, motifs?: number[], quiet?: boolean, parts?: Record<string, number>, touch: typeof still, own?: string[], moves?: Set<string> }} DanceStyle */
/** @type {Record<string, DanceStyle>} */
export const danceStyles = {
  cinematic: define('Showcase', 'A different style for every part of the song', { touch: { button: .6 } }),
  ...Object.fromEntries([
    keyed('vogue', 'Vogue', 'Catwalk, duckwalk, hands and dips', {
      blend: .62, motifs: [7, 8, 9], parts: { groove: .85, drop: .75, build: .4 }, touch: { hit: .3, button: 1 },
    }),
    keyed('waacking', 'Waacking', 'Whirling arms and sudden poses', {
      blend: .7, motifs: [7, 9, 8], parts: { groove: .75, drop: .8, build: .4 }, touch: { bounce: .2, hit: .2, button: .9 },
    }),
    keyed('krump', 'Krump', 'Stomps, chest pops and arm swings', {
      blend: .5, motifs: [9, 7, 8], parts: { drop: 1, build: .5, groove: .3 }, touch: { bounce: .2, hit: .55, button: .7 },
    }),
    keyed('tutting', 'Tutting', 'Right angles from wrist to fingertip', {
      blend: .42, motifs: [8, 9, 7], parts: { build: .9, groove: .65, drop: .4 }, touch: { hit: .2, button: 1 },
    }),
    keyed('liquid', 'Liquid', 'Waves that run hand to hand', {
      blend: 1, motifs: [7, 7, 9], quiet: true, parts: { release: .9, intro: .85, groove: .45 }, touch: { sway: .25, button: .3 },
    }),
    keyed('gliding', 'Gliding', 'Moonwalks, floats and toe spins', {
      blend: .8, motifs: [7, 9], quiet: true, parts: { intro: .8, groove: .7, release: .6, drop: .35 }, touch: { hit: .15, button: .8 },
    }),
    keyed('glitch', 'Glitch', 'Freeze frames, rewinds and reboots', {
      blend: .34, motifs: [8, 7, 9], parts: { build: .85, drop: .8, groove: .4 }, touch: { hit: .4, button: .9 },
    }),
    keyed('jumpstyle', 'Jumpstyle', 'Hops, kicks and running men', {
      blend: .55, motifs: [7, 7, 8], parts: { drop: .95, groove: .5, build: .35 }, touch: { bounce: .15, button: .5 },
    }),
    keyed('amapiano', 'Amapiano', 'Low legwork that answers the log drum', {
      blend: .72, motifs: [7, 8, 7], parts: { groove: .9, drop: .7, release: .3, intro: .3 }, touch: { bounce: .35, hit: .2, sway: .3, button: .4 },
    }),
    keyed('contemporary', 'Contemporary', 'Leaps, spirals and falls', {
      blend: 1.1, motifs: [7], quiet: true, parts: { release: 1, intro: .9, build: .6 }, touch: { sway: .15, button: .6 },
    }),
    captured('street', 'Hip-hop', 'Bounces, slides and arm combos', {
      tempo: 104, motifs: [1, 2, 4, 0], parts: { groove: .8, drop: .7, build: .35 }, touch: { snap: .3, bounce: .4, hit: .4, button: .7 },
      own: ['hiphop', 'freestyle', 'kick-step', 'slide-step', 'snake', 'hiphop-arms', 'block-party'],
      borrows: ['running-man', 'raise-roof', 'rib-pops', 'locking', 'robot', 'uprock', 'body-wave', 'arm-wave', 'soul-spin', 'shuffle', 'robot-remix', 'funk-locking', 'toprock', 'thriller-groove'],
    }),
    captured('battle', 'Breaking', 'Toprock, power kicks and freezes', {
      tempo: 112, motifs: [6, 2, 1, 7], parts: { drop: .92, groove: .3, build: .3 }, touch: { snap: .32, bounce: .35, hit: .45, button: 1 },
      own: ['toprock', 'uprock', 'brooklyn-uprock', 'crazy-legs', 'capoeira-ginga', 'capoeira-kicks', 'side-kick', 'roundhouse', 'spinning-back-kick', 'jab-cross', 'eight-punch', 'boxing-bounce'],
      borrows: ['freestyle', 'kick-step', 'soul-spin', 'locking', 'running-man', 'hiphop', 'block-party', 'body-wave', 'arm-wave'],
    }),
    captured('popping', 'Pop & lock', 'Hits, waves and robot isolations', {
      tempo: 100, motifs: [6, 4, 0, 7], parts: { build: .85, groove: .65, drop: .5 }, touch: { snap: .78, hit: 1, button: .9 },
      own: ['locking', 'funk-locking', 'robot', 'robot-remix', 'rib-pops', 'arm-wave', 'tutting'],
      borrows: ['snake', 'body-wave', 'slide-step', 'freestyle', 'hiphop', 'raise-roof', 'hiphop-arms', 'thriller-groove', 'slide-combo', 'block-party'],
    }),
    captured('flow', 'Smooth flow', 'Body waves, ballet lines and slow glides', {
      tempo: 92, motifs: [0, 3, 5], quiet: true, parts: { intro: .8, release: .8, groove: .3 }, touch: { sway: .55 },
      own: ['body-wave', 'ballet-flow', 'slide-combo', 'listening'],
      borrows: ['arm-wave', 'rumba', 'salsa', 'snake', 'samba-flow', 'slide-step', 'hiphop-arms', 'afoxe', 'african-rainbow', 'olodum'],
    }),
    captured('house', 'House', 'Fast feet over a jacking torso', {
      tempo: 124, motifs: [7, 0, 2], parts: { groove: .85, drop: .85, build: .4 }, touch: { snap: .12, bounce: 1, sway: .2, button: .4 },
      own: ['house-footwork', 'loft-house', 'house-shuffle', 'cutting-shapes', 'weekend-shuffle', 'sunset-shuffle', 'shuffle-classics', 'shuffle', 'running-man'],
      borrows: ['kick-step', 'slide-step', 'hiphop', 'salsa', 'soul-spin', 'raise-roof', 'body-wave', 'arm-wave', 'house-party'],
    }),
    captured('afro', 'Afro-Latin', 'Grounded steps, salsa and samba', {
      tempo: 110, motifs: [5, 3, 7], parts: { groove: .95, drop: .75, build: .5, release: .4 }, touch: { bounce: .55, sway: 1, button: .3 },
      own: ['afro-steps', 'african-rainbow', 'olodum', 'afoxe', 'samba-flow', 'samba-accents', 'salsa', 'rumba'],
      borrows: ['snake', 'body-wave', 'capoeira-ginga', 'capoeira-kicks', 'soul-spin', 'kick-step', 'raise-roof'],
    }),
    captured('disco', 'Disco', 'Charleston kicks and dance-floor points', {
      tempo: 116, motifs: [1, 2, 7], parts: { groove: .85, drop: .7, build: .45 }, touch: { swing: .8, bounce: .6, sway: .35, button: .7 },
      own: ['disco-floor', 'charleston', 'solo-charleston', 'shim-sham', 'soul-spin'],
      borrows: ['ymca', 'chicken-dance', 'raise-roof', 'crazy-legs', 'kick-step', 'slide-step', 'locking', 'rumba', 'body-wave', 'twist', 'shopping-cart', 'shuffle-classics', 'funk-locking'],
    }),
    captured('club', 'Party', 'The moves the whole room knows', {
      tempo: 120, motifs: [7, 1, 2], parts: { drop: .88, groove: .8, build: .5 }, touch: { bounce: .6, sway: .25, button: .5 },
      own: ['ymca', 'chicken-dance', 'twist', 'shopping-cart', 'raise-roof', 'house-party'],
      borrows: ['running-man', 'kick-step', 'slide-step', 'crazy-legs', 'hiphop', 'salsa', 'soul-spin', 'samba-flow', 'body-wave', 'k-pop', 'charleston', 'disco-floor'],
    }),
    captured('popstar', 'Pop star', 'Big arms, clean lines, chorus hooks', {
      tempo: 118, motifs: [1, 7, 3], parts: { groove: .75, drop: .8, build: .65 }, touch: { snap: .38, bounce: .3, hit: .35, sway: .15, button: .8 },
      own: ['k-pop', 'thriller-groove', 'thriller-strut', 'thriller-finale'],
      borrows: ['hiphop', 'raise-roof', 'arm-wave', 'tutting', 'body-wave', 'kick-step', 'running-man', 'rib-pops', 'soul-spin', 'freestyle', 'ymca', 'snake', 'hiphop-arms', 'shopping-cart', 'block-party', 'disco-floor'],
    }),
  ]),
};
/** How the studio lays the styles out: by the kind of dancing, not by where the moves came from. */
export const styleShelves = [
  { label: 'Street', styles: ['krump', 'battle', 'street'] },
  { label: 'Illusion', styles: ['tutting', 'popping', 'glitch', 'gliding', 'liquid', 'flow'] },
  { label: 'Club', styles: ['house', 'jumpstyle', 'amapiano', 'afro', 'disco', 'club'] },
  { label: 'Stage', styles: ['vogue', 'waacking', 'popstar', 'contemporary'] },
];
export const styleOf = id => danceStyles[id] ?? danceStyles.cinematic;
/** Styles Showcase can cast. */
export const castable = Object.keys(danceStyles).filter(id => danceStyles[id].moves);
/** Styles that sing: long lines for a section carried by the voice. */
const lyrical = ['vogue', 'waacking', 'contemporary', 'liquid', 'popstar', 'afro'];
/** Styles that come alive when the music is at its loudest. */
const fierce = ['krump', 'jumpstyle', 'battle'];
const number = id => [...id].reduce((sum, letter, i) => sum + letter.charCodeAt(0) * (i * 7 + 3), 0) % 997;
const fract = x => x - Math.floor(x);
const noise = x => fract(Math.sin(x * 91.7 + 47.3) * 24634.6345);
const part = kind => kind === 'break' || kind === 'outro' ? 'release' : kind === 'intro' || kind === 'ambient' ? 'intro' : kind;

/**
 * Showcase casts one style per section. Neighbouring sections contrast, each
 * drop gets a style the last one did not have, the song's own tempo favours
 * styles that live there, and a sung section leans on the lead line.
 */
export function castStyles(data, toBeat, seed = 0, cast = castable) {
  const sections = [], uses = new Map();
  for (const phrase of data.phrases) {
    const start = toBeat(phrase.start), end = toBeat(phrase.end), last = sections.at(-1);
    // Very long drops and grooves change style on the way.
    if (last && last.kind === phrase.kind && end - last.start <= 100) { last.end = end; last.energy = Math.max(last.energy, phrase.energy); last.vocal = Math.max(last.vocal, phrase.vocal ?? 0); }
    else sections.push({ start, end, kind: phrase.kind, energy: phrase.energy, vocal: phrase.vocal ?? 0 });
  }
  const lastOf = {}; let previous;
  for (const section of sections) {
    const role = part(section.kind), sung = section.vocal ?? 0;
    let best, bestScore = -Infinity;
    for (const id of cast) {
      const style = danceStyles[id], suits = style.parts[role] ?? 0;
      if (!suits || (data.silent || section.energy < .2 && role !== 'build') && !style.quiet) continue;
      const distance = Math.min(...[1, .5, 2].map(k => Math.abs(Math.log2(data.bpm * k / style.tempo)) + (k === 1 ? 0 : .12)));
      const score = suits - distance * 1.1 + noise(Math.round(section.start) * 3.7 + number(id) + seed * 57.3) * .55
        - (previous === id ? .7 : 0) - (lastOf[role] === id ? .6 : 0) - (uses.get(id) ?? 0) * .22 + (sung > .5 && lyrical.includes(id) ? .2 : 0)
        + (fierce.includes(id) ? (section.energy - .7) * .6 : 0);
      if (score > bestScore) { bestScore = score; best = id; }
    }
    section.style = best ?? cast.find(id => danceStyles[id].quiet) ?? cast[0]; lastOf[role] = section.style; previous = section.style; uses.set(section.style, (uses.get(section.style) ?? 0) + 1);
  }
  return beat => (sections.findLast(s => s.start <= beat + 1e-6) ?? sections[0])?.style ?? cast[0];
}

/** How a segment is danced: its style's touch, eased off in quiet passages. */
export function touchFor(styleId, role, energy) {
  const touch = styleOf(styleId).touch, quiet = role === 'calm' || role === 'release', amount = quiet ? .35 : .55 + .45 * clamp(energy * 1.4);
  return { snap: quiet ? touch.snap * .4 : touch.snap, swing: touch.swing, bounce: touch.bounce * amount, hit: touch.hit * amount, sway: touch.sway * (quiet ? .7 : amount) };
}
