import test from 'node:test';
import assert from 'node:assert/strict';
import { Color } from 'three';
import { palettes, toOklab, fromOklab, sampleColors, mixColors, silkEase } from '../src/colors.mjs';
const bases = name => palettes[name].map(hex => new Color(hex).toArray());
const distance = (a, b) => Math.hypot(...a.map((value, i) => value - b[i]));

test('perceptual color transforms preserve linear RGB and neutral lightness', () => {
  for (const rgb of [[0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1], [.12, .43, .79]]) assert.ok(distance(rgb, fromOklab(toOklab(rgb))) < 3e-7);
  const white = toOklab([1, 1, 1]); assert.ok(Math.abs(white[0] - 1) < 1e-7); assert.ok(Math.hypot(white[1], white[2]) < 1e-7);
});

test('nine palettes remain in gamut and change smoothly even at 240 BPM / 60 fps', () => {
  for (const name of Object.keys(palettes)) for (const mode of ['phrase', 'spectrum']) {
    const base = bases(name); let previous = sampleColors(base, 0, mode).map(toOklab);
    let largestStep = 0;
    for (let frame = 1; frame <= 3600; frame++) {
      const rgb = sampleColors(base, frame / 15, mode, false, 1.15);
      assert.ok(rgb.flat().every(v => Number.isFinite(v) && v >= 0 && v <= 1));
      const lab = rgb.map(toOklab);
      largestStep = Math.max(largestStep, ...lab.map((color, i) => distance(color, previous[i]))); previous = lab;
    }
    assert.ok(largestStep < .008, `${name}/${mode} perceptual step ${largestStep}`);
  }
});

test('the journey covers the spectrum, varies color harmony, and holds perceived lightness', () => {
  const base = bases('ultraviolet'), bins = new Set(), gaps = [], lightness = [];
  for (let beat = 16; beat <= 256; beat++) {
    const colors = sampleColors(base, beat).map(toOklab), hues = colors.map(c => Math.atan2(c[2], c[1]));
    bins.add(Math.floor((hues[0] + Math.PI) / (Math.PI * 2) * 12));
    gaps.push(Math.cos(hues[1] - hues[0])); lightness.push(colors[0][0]);
  }
  assert.equal(bins.size, 12);
  assert.ok(Math.max(...gaps) - Math.min(...gaps) > .3, 'Color relationships should evolve independently');
  assert.ok(Math.max(...lightness) - Math.min(...lightness) < .037, 'Hue cycling should not pump brightness');
});

test('seeking, fixed palettes, and manual fades retain exact endpoints', () => {
  const a = bases('candy'), b = bases('lagoon'), sample = sampleColors(a, 84);
  sampleColors(a, 900); assert.deepEqual(sampleColors(a, 84), sample);
  assert.deepEqual(sampleColors(a, 0), a); assert.deepEqual(sampleColors(a, 999, 'locked'), a);
  assert.deepEqual(mixColors(a, b, silkEase(0)), a); assert.deepEqual(mixColors(a, b, silkEase(1)), b);
  assert.ok(silkEase(.0001) < 1e-9); assert.ok(1 - silkEase(.9999) < 1e-9);
});
