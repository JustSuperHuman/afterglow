// Retro backdrop clock and screen finish. Pure functions of song time, so the
// look after a seek, in an export and in the companion window is identical.
import { clamp } from './analysis.mjs';

/** Screen finishes. `always` is a constant presence; `world` scales with how
 * much of a retro world is on screen, so Auto stays clean in the classic worlds. */
export const finishLooks = {
  auto: { always: 0, world: 1, scan: .32, grain: .35, vignette: .35, hit: .5, track: .8, tape: 0 },
  crt: { always: 1, world: 0, scan: .3, grain: .2, vignette: .4, hit: .5, track: .6, tape: 0 },
  vhs: { always: 1, world: 0, scan: .22, grain: .6, vignette: .5, hit: .8, track: 1, tape: 1 },
  off: { always: 0, world: 0, scan: 0, grain: 0, vignette: 0, hit: 0, track: 0, tape: 0 },
};
/** Retro motion rates. Power-of-two ratios keep every cycle on the bar line. */
export const retroTempos = { half: .5, beat: 1, double: 2 };
export const retroWorlds = [6, 7, 8, 9];

/** Beats counted from the phrase grid, so 2/4/8-beat cycles restart on bar one. */
export function barAnchor(data) {
  const shift = data?.phraseShift ?? data?.downbeat ?? 0;
  return Number.isFinite(shift) ? shift : 0;
}

/** Retro clock in beats. Reduced motion runs at quarter speed, still bar-aligned. */
export function retroClock(beatPosition, anchor = 0, tempo = 'beat', reduced = false) {
  return (beatPosition - anchor) * (retroTempos[tempo] ?? 1) * (reduced ? .25 : 1);
}

/**
 * @param {{ finish?: string, finishStrength?: number, finishScan?: boolean, finishFringe?: boolean, finishTrack?: boolean, finishGrain?: boolean, intensity: number, effects: number }} settings
 * @param {{ world: number, previous: number, mix: number, active: { type: string, progress: number, envelope: number }[] }} show
 * @param {{ retro: number, kickHit: number, impact: number, clock: number, reduced: boolean, overlay: boolean }} input
 */
export function finishState(settings, show, { retro, kickHit, impact, clock, reduced, overlay }) {
  const look = overlay ? finishLooks.off : finishLooks[settings.finish] ?? finishLooks.auto;
  const strength = clamp(settings.finishStrength ?? 1, 0, 1.5), motion = reduced ? .3 : 1;
  const reach = clamp(look.always + look.world * clamp(retro)), presence = reach * strength;
  // Transitions into or out of a retro world ride a tracking band down the
  // screen over exactly the crossfade, which is one beat on drops.
  const isRetro = w => retroWorlds.includes(w);
  const crossing = show.mix > 0 && show.mix < 1 && show.world !== show.previous && (isRetro(show.world) !== isRetro(show.previous) || look.always > .5);
  let track = crossing ? Math.sin(show.mix * Math.PI) * .9 : 0, trackY = 1 - show.mix;
  // Tape mode also tears on each starburst, over its first ~3/4 beat.
  const burst = show.active.find(e => e.type === 'burst' && e.progress < .12);
  if (burst && look.tape > 0 && burst.envelope * look.tape > track) { track = burst.envelope * look.tape; trackY = 1 - burst.progress / .12; }
  const on = (flag) => flag !== false ? 1 : 0;
  return {
    scan: presence * look.scan * on(settings.finishScan),
    grain: presence * look.grain * on(settings.finishGrain),
    vignette: presence * look.vignette * on(settings.finishGrain),
    aberration: (presence * .15 + kickHit * presence * .35 + impact * look.hit * presence) * settings.intensity * motion * on(settings.finishFringe),
    track: track * look.track * strength * settings.effects * motion * on(settings.finishTrack),
    trackY,
    // A faint refresh bar rolls down once per bar, starting on the downbeat.
    roll: ((clock / 4) % 1 + 1) % 1,
    rollStrength: look.tape * presence * .5 * on(settings.finishScan),
  };
}
