// Deterministic synthetic dance tracks for analysis tests: kick, bass, hats,
// claps, snare rolls, risers and pads arranged by section, at 11,025 Hz.
export const rate = 11025;

function random(seed) { let s = seed >>> 0; return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296 * 2 - 1; }; }

/**
 * sections: [{ kind, beats }], kinds: intro, groove, build, gap-build (build
 * ending in a half-beat gap), drop, break, outro, silence.
 */
export function synthTrack(sections, { bpm = 128, seed = 7, gain = 1 } = {}) {
  const period = 60 / bpm, beats = sections.reduce((n, s) => n + s.beats, 0);
  const out = new Float32Array(Math.ceil(beats * period * rate) + rate);
  const noise = random(seed);
  const add = (time, length, fn) => { const a = Math.floor(time * rate), n = Math.floor(length * rate); for (let i = 0; i < n && a + i < out.length; i++) out[a + i] += fn(i / rate, i); };
  const kick = (t, amp) => add(t, .22, u => amp * Math.sin(2 * Math.PI * (50 * u + 70 * (1 - Math.exp(-u / .03)) * .03 / 1)) * Math.exp(-u / .12));
  const hat = (t, amp) => { let last = 0; add(t, .05, u => { const n = noise(), v = n - last; last = n; return amp * v * Math.exp(-u / .015); }); };
  const clap = (t, amp) => { let a = 0; add(t, .14, u => { const n = noise(); a = a * .6 + n * .4; return amp * (n - a) * Math.exp(-u / .05); }); };
  const bass = (t, length, amp) => add(t, length, u => amp * Math.sin(2 * Math.PI * 55 * u) * Math.min(1, u / .01) * Math.min(1, (length - u) / .02));
  const pad = (t, length, amp) => add(t, length, u => amp * (Math.sin(2 * Math.PI * 220 * u) + Math.sin(2 * Math.PI * 277 * u) + Math.sin(2 * Math.PI * 330 * u)) / 3);
  let beat = 0;
  for (const section of sections) {
    const start = beat * period, length = section.beats * period;
    for (let k = 0; k < section.beats; k++) {
      const t = start + k * period, bar = k % 4;
      switch (section.kind) {
        case 'intro': hat(t + period / 2, .08); if (k % 2) hat(t, .05); break;
        case 'groove': kick(t, .45); hat(t + period / 2, .12); if (bar % 2 === 1) clap(t, .18); bass(t + period / 2, period * .45, .18); break;
        case 'drop': kick(t, .8); hat(t + period / 2, .18); hat(t, .1); if (bar % 2 === 1) clap(t, .35); bass(t, period * .95, .55); break;
        case 'break': if (k % 2) hat(t + period / 2, .05); break;
        case 'outro': kick(t, .3); hat(t + period / 2, .08); break;
        case 'build': case 'gap-build': {
          const progress = k / section.beats, hits = progress < .5 ? 1 : progress < .75 ? 2 : 4;
          const gapped = section.kind === 'gap-build' && k === section.beats - 1;
          for (let h = 0; h < hits; h++) if (!gapped || h < hits / 2) clap(t + h * period / hits, .12 + .25 * progress);
          if (!gapped) { let last = 0; add(t, period, u => { const n = noise(), v = n - last * (1 - progress); last = n; return v * .06 * (progress + (u / period) / section.beats); }); }
          break;
        }
      }
    }
    if (['intro', 'break', 'build', 'gap-build'].includes(section.kind)) pad(start, section.kind === 'gap-build' ? length - period / 2 : length, section.kind === 'break' ? .12 : .06);
    if (section.kind === 'drop') pad(start, length, .1);
    beat += section.beats;
  }
  for (let i = 0; i < out.length; i++) out[i] = Math.tanh(out[i] * gain);
  return { samples: out, period, beats };
}

export const festival = [
  { kind: 'intro', beats: 32 }, { kind: 'groove', beats: 32 }, { kind: 'gap-build', beats: 16 },
  { kind: 'drop', beats: 32 }, { kind: 'break', beats: 32 }, { kind: 'build', beats: 16 },
  { kind: 'drop', beats: 32 }, { kind: 'break', beats: 16 }, { kind: 'gap-build', beats: 16 },
  { kind: 'drop', beats: 32 }, { kind: 'outro', beats: 16 },
];
/** Beats where festival's drops land. */
export const festivalDrops = [80, 160, 224];
