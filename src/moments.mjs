import { clamp } from './analysis.mjs';

/**
 * Moments: effects that belong to one part of a song. Like the show's events
 * (show.mjs) they are scored from the analysis, never triggered per frame, so
 * a seek, a pause or an export always shows the same thing.
 * `gentle` moments also play in the overlay's soft-effects mode.
 */
export const momentCatalog = [
  { id: 'stardust', label: 'Stardust', note: 'Glitter while the song wakes', part: 'intro', gentle: true },
  { id: 'ribbons', label: 'Voice ribbons', note: 'Light that follows the voice', part: 'vocal', gentle: true },
  { id: 'ripples', label: 'Floor ripples', note: 'The floor answers every kick', part: 'groove' },
  { id: 'lasers', label: 'Laser fans', note: 'Beams sweep in for eight counts', part: 'groove' },
  { id: 'vortex', label: 'Vortex', note: 'Pulls the room toward the drop', part: 'build' },
  { id: 'countdown', label: 'Countdown rings', note: 'Four rings, one for each beat', part: 'build' },
  { id: 'blackout', label: 'Blackout', note: 'Lights out just before the drop', part: 'build' },
  { id: 'flames', label: 'Flame jets', note: 'Fire on the beat as the drop lands', part: 'drop' },
  { id: 'confetti', label: 'Confetti', note: 'Saved for the second drop on', part: 'drop' },
  { id: 'petals', label: 'Falling petals', note: 'Drifting down through the quiet', part: 'break', gentle: true },
  { id: 'fireworks', label: 'Fireworks', note: 'Shells over the last big section', part: 'finale' },
  { id: 'lanterns', label: 'Sky lanterns', note: 'Rising as the song says goodbye', part: 'finale', gentle: true },
];
export const momentParts = [
  { id: 'intro', label: 'Intro' }, { id: 'groove', label: 'Groove' }, { id: 'vocal', label: 'Vocals' }, { id: 'build', label: 'Build' },
  { id: 'drop', label: 'Drop' }, { id: 'break', label: 'Break' }, { id: 'finale', label: 'Finale' },
];
/** @typedef {{ type: string, time: number, duration: number, strength: number, variant: number, beats: number, attack: number, release: number }} Moment */

const smooth = x => { x = clamp(x); return x * x * (3 - 2 * x); };

/** @returns {Moment[]} */
export function planMoments(data) {
  if (!data || data.silent || !data.phrases?.length) return [];
  const beat = 60 / data.bpm, moments = [], end = data.duration;
  const impacts = (data.cues ?? []).filter(c => c.type === 'impact');
  const add = (type, time, until, strength, { variant = 0, attack = 1.2, release = 1.2 } = {}) => {
    const start = Math.max(0, time), duration = Math.min(until, end) - start;
    if (duration < Math.min(.25, beat * .5) || strength <= 0) return;
    moments.push({ type, time: start, duration, strength: clamp(strength), variant, beats: duration / beat, attack, release });
  };
  // Consecutive phrases of one kind are one part of the song.
  const parts = [];
  for (const p of data.phrases) {
    const last = parts.at(-1);
    if (last && last.kind === p.kind) { last.end = p.end; last.energy = Math.max(last.energy, p.energy); } else parts.push({ kind: p.kind, start: p.start, end: p.end, energy: p.energy });
  }
  // The last big section, wherever the song puts it.
  const loudest = parts.findLast(p => ['drop', 'groove'].includes(p.kind) && p.energy >= .5);
  let grooves = 0;
  parts.forEach((part, i) => {
    const { kind, start, energy } = part, stop = part.end;
    if (kind === 'intro' || kind === 'ambient') add('stardust', start, stop, .55 + energy * .4, { attack: 2, release: 2 });
    if (kind === 'break') add(i % 2 || energy > .35 ? 'petals' : 'stardust', start, stop, .7 + energy * .3, { variant: i, attack: 1.5, release: 2 });
    if (kind === 'outro' && i === parts.length - 1) add('lanterns', Math.max((impacts.at(-1)?.time ?? 0) + beat * 16, Math.min(start - beat * 4, stop - 14)), stop, .9, { attack: 2, release: .8 });
    if (energy < .2) return;
    if (kind === 'groove') { add('ripples', start, stop, .4 + energy * .5, { variant: grooves++ }); fans(start + beat * 8, stop, energy, 32, i); }
    if (kind === 'drop') { const drop = impacts.find(c => Math.abs(c.time - start) < beat * 4)?.time ?? start; add('ripples', drop + beat * 16, stop, .35 + energy * .4, { variant: i }); fans(drop + beat * 16, stop, energy, 16, i); }
  });
  // Laser fans come and go in eight-count phrases rather than running throughout.
  function fans(from, stop, energy, every, variant) {
    if (energy < .45) return;
    for (let t = from, n = 0; t + beat * 6 < stop; t += beat * every, n++) add('lasers', t, Math.min(stop, t + beat * 8), .45 + energy * .5, { variant: variant * 3 + n, attack: beat, release: beat * 1.5 });
  }
  impacts.forEach((cue, i) => {
    const build = data.builds?.find(b => Math.abs(b.end - cue.time) < beat * 1.5), last = i === impacts.length - 1;
    const start = Math.max(0, build ? Math.min(build.start, cue.time - beat * 4) : cue.time - beat * 8), gap = build?.gap ?? null;
    const dark = gap !== null && cue.time - gap > beat * .45 ? Math.max(gap, cue.time - beat * 4) : cue.time - beat;
    add('vortex', start, dark, .5 + cue.strength * .5, { variant: i, attack: Math.min(2, (dark - start) * .4), release: .12 });
    add('countdown', Math.max(start, dark - beat * 4), dark, .7 + cue.strength * .3, { variant: i, attack: .12, release: .1 });
    add('blackout', dark, cue.time, gap !== null ? 1 : .85, { variant: i, attack: .14, release: .03 });
    add('flames', cue.time, cue.time + beat * (last ? 16 : 8), .65 + cue.strength * .35, { variant: i, attack: .05, release: beat * 2 });
    // The first drop keeps something in reserve; later ones bring the confetti down.
    if (i > 0 || last) add('confetti', cue.time, cue.time + Math.max(6, beat * 16), .7 + cue.strength * .3, { variant: i, attack: .02, release: 1.6 });
  });
  if (loudest) {
    // Fireworks over the closing sixteen counts of the last big section.
    const drop = impacts.findLast(c => c.time <= loudest.end)?.time ?? loudest.start, from = Math.max(drop + beat * 16, loudest.end - beat * 16);
    if (loudest.end - from > beat * 6) add('fireworks', from, loudest.end + beat * 4, .75 + loudest.energy * .25, { variant: impacts.length, attack: .1, release: beat * 3 });
  }
  for (const [i, line] of (data.vocals ?? []).entries()) if (line.end - line.start > beat * 3) add('ribbons', line.start, line.end + .4, .45 + (line.strength ?? .6) * .55, { variant: i, attack: .7, release: .9 });
  // One spectacle at a time overhead: the lasers rest while the fireworks play.
  const finale = moments.find(m => m.type === 'fireworks');
  return moments.filter(m => m.type !== 'lasers' || !finale || m.time + m.duration <= finale.time || m.time >= finale.time + finale.duration).sort((a, b) => a.time - b.time || a.type.localeCompare(b.type));
}

/** Everything playing at `time`, each with its progress, age and fade. */
export function sampleMoments(moments, time) {
  const active = [];
  for (let i = 0; i < moments.length; i++) {
    const m = moments[i]; if (m.time > time) break;
    const age = time - m.time; if (age >= m.duration) continue;
    active.push({ ...m, age, progress: age / m.duration, envelope: smooth(age / Math.max(.01, Math.min(m.attack, m.duration * .5))) * smooth((m.duration - age) / Math.max(.01, Math.min(m.release, m.duration * .5))) * m.strength });
  }
  return active;
}

// How much of the standing scenery each part of a song brings out. The stage
// opens nearly bare, fills as the track does and empties for a break, so a drop
// has somewhere to arrive from and the timed effects have room around them.
const bare = { portal: 1, bars: 1, crystals: .55, loops: .8, floor: 1 };
export const scenery = {
  intro: { portal: .28, bars: 0, crystals: .12, loops: .35, floor: .45 },
  ambient: { portal: .2, bars: 0, crystals: .2, loops: .5, floor: .4 },
  groove: { portal: .58, bars: .8, crystals: .22, loops: .2, floor: .8 },
  build: { portal: .8, bars: .45, crystals: 0, loops: .55, floor: .6 },
  drop: { portal: 1, bars: 1, crystals: .75, loops: .3, floor: 1 },
  break: { portal: .16, bars: 0, crystals: .4, loops: .75, floor: .4 },
  outro: { portal: .34, bars: .2, crystals: .1, loops: .4, floor: .5 },
};
/** The scenery showing at `time`, crossfading with the show's scene changes. */
export function sampleScenery(scenes, time, out = { ...bare }) {
  let i = scenes.length - 1; while (i > 0 && scenes[i].start > time) i--;
  const scene = scenes[i], to = scenery[scene?.kind] ?? bare, from = scenery[scenes[Math.max(0, i - 1)]?.kind] ?? to;
  const mix = scene && i > 0 ? smooth((time - scene.start) / Math.max(.01, scene.transition)) : 1;
  for (const key in bare) out[key] = from[key] + (to[key] - from[key]) * mix;
  return out;
}
