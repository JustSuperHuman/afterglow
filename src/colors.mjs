// Oklab transforms: Björn Ottosson's public-domain reference matrices.
// https://bottosson.github.io/posts/oklab/
export const palettes = {
  ultraviolet: ['#a079ff', '#ff4db8', '#61ebff'],
  aurora: ['#72f5d2', '#6e89ff', '#d1fff4'],
  inferno: ['#ffbc69', '#fa457d', '#fcdfac'],
  lagoon: ['#38c9ff', '#30e6b0', '#b7eaff'],
  sunset: ['#ff7193', '#ffc061', '#a18bff'],
  candy: ['#ff7ad2', '#8bbcff', '#ffe5a8'],
  citrus: ['#d6f65e', '#42dfc2', '#ff9bd8'],
  ember: ['#ff8252', '#ed568e', '#ffdc94'],
  moonstone: ['#83a7ff', '#c3afff', '#8beadd'],
};
const clamp = (x, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, x));
export const silkEase = x => { x = clamp(x); return x ** 3 * (x * (x * 6 - 15) + 10); };

export function toOklab([r, g, b]) {
  const l = Math.cbrt(.4122214708 * r + .5363325363 * g + .0514459929 * b);
  const m = Math.cbrt(.2119034982 * r + .6806995451 * g + .1073969566 * b);
  const s = Math.cbrt(.0883024619 * r + .2817188376 * g + .6299787005 * b);
  return [.2104542553 * l + .7936177850 * m - .0040720468 * s, 1.9779984951 * l - 2.4285922050 * m + .4505937099 * s, .0259040371 * l + .7827717662 * m - .8086757660 * s];
}
export function fromOklab([L, a, b]) {
  const l = (L + .3963377774 * a + .2158037573 * b) ** 3;
  const m = (L - .1055613458 * a - .0638541728 * b) ** 3;
  const s = (L - .0894841775 * a - 1.291485548 * b) ** 3;
  return [4.0767416621 * l - 3.3077115913 * m + .2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - .3413193965 * s, -.0041960863 * l - .7034186147 * m + 1.707614701 * s];
}

// Reduce chroma at the gamut edge, retaining hue and perceived lightness.
// Clipping RGB directly produces plateaus and sudden color-speed changes.
function inGamut(L, C, hue) {
  const rgb = chroma => fromOklab([L, Math.cos(hue) * chroma, Math.sin(hue) * chroma]);
  const valid = values => values.every(v => v >= 0 && v <= 1);
  let value = rgb(C);
  if (valid(value)) return value;
  let lo = 0, hi = C;
  for (let i = 0; i < 15; i++) { const mid = (lo + hi) / 2; if (valid(rgb(mid))) lo = mid; else hi = mid; }
  return rgb(lo).map(v => clamp(v));
}

export function colorCycle(beat, mode = 'phrase', reduced = false, pace = 1) {
  if (mode === 'locked') return 0;
  const position = Math.max(0, beat) * pace / (reduced ? 64 : 16);
  // Positive continuous velocity: no parked colors, bar-line resets or flashes.
  return mode === 'spectrum' ? position / 5 : (position - .045 * Math.sin(position * Math.PI * 2)) / 6;
}

export function mixColors(from, to, amount) {
  if (amount <= 0) return from.map(color => [...color]);
  if (amount >= 1) return to.map(color => [...color]);
  return from.map((color, i) => {
    const a = toOklab(color), b = toOklab(to[i]);
    const lab = a.map((value, j) => value + (b[j] - value) * amount);
    return inGamut(lab[0], Math.hypot(lab[1], lab[2]), Math.atan2(lab[2], lab[1]));
  });
}

/** Three related but independent color paths, sampled only from musical time.
 * Harmony and chroma evolve with hue, instead of rotating one fixed triad.
 * @param {number[][]} bases linear-sRGB palette values
 */
export function sampleColors(bases, beat, mode = 'phrase', reduced = false, pace = 1) {
  if (mode === 'locked') return bases.map(color => [...color]);
  const p = Math.max(0, beat) * pace / (reduced ? 64 : 16), turn = colorCycle(beat, mode, reduced, pace) * Math.PI * 2;
  const colors = bases.map((base, i) => {
    const [L, a, b] = toOklab(base), phase = i * 2.094;
    const harmony = Math.sin(p * .73 + phase) * (.28 + i * .19) + Math.sin(p * .31 - phase) * .24;
    const hue = Math.atan2(b, a) + turn + harmony;
    const lightness = clamp(L, .72, .87) + .018 * Math.sin(p * .46 + phase);
    const chroma = clamp(Math.hypot(a, b), .105, .18) * (.94 + .14 * Math.sin(p * .57 - phase));
    return inGamut(lightness, chroma, hue);
  });
  // Ease into the score at the beginning of a track, preserving the base mood.
  return mixColors(bases, colors, silkEase(p));
}
