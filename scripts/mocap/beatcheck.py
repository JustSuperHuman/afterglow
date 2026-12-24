"""How a solved take sits on its soundtrack's beat grid: hips' bounce and footfalls.

    python beatcheck.py VIDEO_ID [...]

Prints, against the kick-band grid (audiogrid.py): the phase of the hips' low
point at one and two bounces per beat, and where feet land within the beat.
A phase is a fraction of a beat after the kick; 'r' is how concentrated it is
(0 scattered, 1 identical every time).
"""
import json
import sys
from pathlib import Path

import numpy as np

from solve import Rig, lowpass
from timing import limb_speed, step_times

ROOT = Path(__file__).resolve().parents[2]


def circular(phases, weights=None):
    """Mean phase (-0.5..0.5 of the cycle) and resultant length."""
    w = np.ones(len(phases)) if weights is None else np.asarray(weights, float)
    vector = (np.exp(2j * np.pi * np.asarray(phases)) * w).sum() / max(w.sum(), 1e-9)
    return float(np.angle(vector) / (2 * np.pi)), float(abs(vector))


def check(video_id):
    take = np.load(ROOT / f'assets/reference/motions/takes/{video_id}.npz')
    grid = json.loads((ROOT / f'assets/reference/dance-videos/{video_id}/grid.json').read_text())
    fps, start, period = float(take['fps']), float(take['start']), 60 / grid['bpm']
    height, good = np.asarray(take['height'], float), take['good']
    out = {'id': video_id, 'bpm': round(grid['bpm'], 2), 'low_offset': grid['low']['offset'], 'full_offset': grid['full']['offset'],
           'full_minus_low_beats': round(((grid['full']['offset'] - grid['low']['offset']) / period + .5) % 1 - .5, 3)}
    time = start + np.arange(len(height)) / fps
    beat = (time - grid['low']['offset']) / period
    for name, per in (('hips_1x', 1), ('hips_2x', 2)):
        rows = []
        for a, b in take['shots']:
            size = int(8 * period * fps)
            for s in range(a, b - size + 1, int(2 * period * fps)):
                if good[s:s + size].mean() < .9:
                    continue
                h = height[s:s + size] - lowpass(height[s:s + size], fps, .7)
                vector = (h * np.exp(-2j * np.pi * per * beat[s:s + size])).mean()
                rows.append((((-np.angle(vector) / (2 * np.pi) + .5) % 1), abs(vector) * 2))
        rows = np.array(rows)
        mean, r = circular(rows[:, 0], rows[:, 1])
        # Phase of the low point in beats (a 2x bounce repeats every half beat).
        out[name] = {'low_phase_beats': round(mean / per, 3), 'r': round(r, 2), 'amp_cm': round(float(np.median(rows[:, 1])) * 100, 2), 'windows': len(rows)}
    rig = Rig()
    for name, per in (('still_1x', 1), ('still_2x', 2)):
        rows = []
        for a, b in take['shots']:
            size = int(8 * period * fps)
            if b - a < size:
                continue
            total = limb_speed({'quat': take['quat'][a:b], 'height': take['height'][a:b], 'fps': fps}, rig)
            for s in range(0, b - a - size + 1, int(2 * period * fps)):
                if good[a + s:a + s + size].mean() < .9:
                    continue
                v = total[s:s + size] - total[s:s + size].mean()
                vector = (v * np.exp(-2j * np.pi * per * beat[a + s:a + s + size])).mean()
                rows.append((((-np.angle(vector) / (2 * np.pi) + .5) % 1), abs(vector) * 2))
        rows = np.array(rows)
        mean, r = circular(rows[:, 0], rows[:, 1])
        # Where in the beat the limbs are slowest: the moment a step or a hit lands.
        out[name] = {'phase_beats': round(mean / per, 3), 'r': round(r, 2), 'amp': round(float(np.median(rows[:, 1])), 2)}
    steps = []
    for a, b in take['shots']:
        if b - a < fps * 2:
            continue
        part = {'quat': take['quat'][a:b], 'height': take['height'][a:b], 'fps': fps}
        steps += list(start + a / fps + step_times(part))
    steps = (np.array(steps) - grid['low']['offset']) / period
    for name, per in (('steps_1x', 1), ('steps_2x', 2), ('steps_4x', 4)):
        mean, r = circular(steps * per)
        out[name] = {'phase_beats': round(mean / per, 3), 'r': round(r, 2)}
    out['steps'] = len(steps)
    out['steps_per_beat'] = round(len(steps) / max(1e-9, (good.sum() / fps / period)), 2)
    return out


if __name__ == '__main__':
    for video_id in sys.argv[1:]:
        print(json.dumps(check(video_id)))
