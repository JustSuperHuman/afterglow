import { clamp } from './analysis.mjs';
import { planMoments } from './moments.mjs';
export { colorCycle } from './colors.mjs';

export const worlds = ['Nebula sanctuary', 'Aurora curtains', 'Hyperspace', 'Neon cathedral', 'Black sun', 'Prism garden', 'Outrun horizon', 'Copper bars', 'Plasma arcade', 'Checker tunnel'];
// The demoscene-era worlds lean retro, so the auto journey uses them as accents.
export { retroWorlds } from './retro.mjs';
// Journeys that keep to one family swap each world for its closest relative.
// The scene timing is unchanged, so crossfades still land on the same beats.
export const journeys = {
  auto: { name: 'Changes with the song' },
  'auto-classic': { name: 'Auto · classic worlds', map: [0, 1, 2, 3, 4, 5, 4, 3, 0, 2] },
  'auto-retro': { name: 'Auto · retro arcade', map: [8, 7, 9, 7, 6, 8, 6, 7, 8, 9] },
};
const smooth = x => { x = clamp(x); return x * x * (3 - 2 * x); };
// Retro worlds sit where their motion suits the phrase: swinging copper bars
// for builds, the outrun grid and tunnel for drops, a sunset outrun to close.
const choices = { intro: [0, 1, 5], ambient: [0, 1, 8], break: [1, 5, 8, 0], build: [3, 7, 4, 2], drop: [2, 6, 4, 9, 3, 5], groove: [5, 3, 8, 1, 2, 6], outro: [1, 6, 0, 5] };

/** @typedef {{type: string, time: number, duration: number, strength: number, variant: number}} ShowEvent */
/** @typedef {{scenes: {start: number, world: number, kind: string, transition: number}[], events: ShowEvent[], moments: import('./moments.mjs').Moment[]}} ShowPlan */

// A score, not a frame-triggered emitter. Seeking, export and playback all use
// the same finite events; there is no particle backlog after a seek.
/** @returns {ShowPlan} */
export function planShow(data) {
  if (!data) return { scenes: [], events: [], moments: [] };
  const period = 60 / data.bpm, scenes = [], events = [];
  const impacts = (data.cues ?? []).filter(c => c.type === 'impact');
  const add = (type, time, duration, strength, variant = 0) => {
    if (time < 0 || time >= data.duration || data.silent) return;
    events.push({ type, time, duration: Math.min(duration, data.duration - time), strength: clamp(strength), variant });
  };
  let lastWorld = -1;
  // Each phrase kind walks its own pool, so successive drops (or builds) visit
  // different worlds instead of repeating whatever the phrase index lands on.
  const visits = {};
  for (const [i, phrase] of data.phrases.entries()) {
    const pool = choices[phrase.kind] ?? choices.groove, n = visits[phrase.kind] = (visits[phrase.kind] ?? -1) + 1;
    let world = pool[n % pool.length];
    if (world === lastWorld) world = pool[(n + 1) % pool.length];
    // Start drop scenery on its refined impact, rather than an estimated bar.
    const impact = impacts.find(c => Math.abs(c.time - phrase.start) <= period * 4);
    const start = phrase.kind === 'drop' && impact ? impact.time : phrase.start;
    scenes.push({ start, world, kind: phrase.kind, transition: Math.min(period * (phrase.kind === 'drop' ? 1 : 4), (phrase.end - phrase.start) * .45) });
    lastWorld = world;
    if (phrase.energy < .08) continue;
    const busy = phrase.kind === 'drop', spacing = busy ? 4 : 8;
    // Local transients get first refusal; the beat grid provides a fallback.
    for (let beat = Math.ceil((phrase.start - data.offset) / period / spacing) * spacing; ; beat += spacing) {
      const nominal = data.offset + beat * period;
      if (nominal >= phrase.end) break;
      const anchor = data.beats?.find(b => b.index === beat);
      const time = anchor?.time ?? nominal;
      if (time < phrase.start || time >= phrase.end || impacts.some(c => Math.abs(c.time - time) < period * 2)) continue;
      const slot = Math.round(beat / spacing);
      add(busy ? ['fan', 'comet', 'floor', 'burst'][slot % 4] : ['fan', 'comet', 'floor'][slot % 3], time, period * (busy ? 3 : 4), phrase.energy * (busy ? .85 : .5), slot);
    }
    if (phrase.kind === 'build' && !impacts.some(c => c.time >= phrase.start && c.time <= phrase.end + period * 4)) add('riser', phrase.start, phrase.end - phrase.start, phrase.energy, i);
  }
  impacts.forEach((cue, i) => {
    // The riser spans the measured build when there is one.
    const build = data.builds?.find(b => Math.abs(b.end - cue.time) < period * 1.5);
    const start = Math.max(0, build ? Math.min(build.start, cue.time - period * 4) : cue.time - period * 8);
    add('riser', start, cue.time - start, cue.strength, i);
    add('burst', cue.time, period * 6, cue.strength, i);
    add('fan', cue.time, period * 4, cue.strength, i + 1);
    add('floor', cue.time, period * 4, cue.strength, i);
    add('comet', cue.time + period * 2, period * 4, cue.strength * .8, i);
  });
  scenes.sort((a, b) => a.start - b.start);
  events.sort((a, b) => a.time - b.time);
  return { scenes, events, moments: planMoments(data) };
}

/** @param {ShowPlan} plan */
export function sampleShow(plan, time, override = 'auto') {
  let lo = 0, hi = plan.scenes.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (plan.scenes[mid].start <= time) lo = mid + 1; else hi = mid; }
  const index = Math.max(0, lo - 1), scene = plan.scenes[index];
  const journey = journeys[override], map = journey?.map ?? worlds.map((_, i) => i);
  const fixed = Number(override), world = !journey && Number.isInteger(fixed) && fixed >= 0 && fixed < worlds.length ? fixed : map[scene?.world ?? 0];
  const previous = journey ? map[plan.scenes[Math.max(0, index - 1)]?.world ?? scene?.world ?? 0] : world;
  const mix = scene ? smooth((time - scene.start) / Math.max(.01, scene.transition)) : 1;
  const active = plan.events.filter(e => time >= e.time && time < e.time + e.duration).map(e => {
    const progress = (time - e.time) / Math.max(.001, e.duration);
    const envelope = e.type === 'riser' ? smooth(progress) : smooth(progress / .08) * (1 - smooth((progress - .15) / .85));
    return { ...e, progress, envelope: envelope * e.strength };
  });
  return { world, previous, mix, name: worlds[world], active, next: plan.events.find(e => e.time > time) };
}
