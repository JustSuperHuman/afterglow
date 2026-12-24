"""Check the composed dances against the stage's 120 BPM count.

    python verify-dances.py

For every dance: the clip must last its counts plus the loop seam, carry every
track of the canonical rig, keep its soles on the floor, and move in time.
A bouncing dancer's hips are lowest just after the kick (HIP_LOW of a beat); the
clip's own bounce, measured at the stage's beat rate, must sit there across the
dance. A dance whose sources are placed by their landings (sources.json
"anchor": "landing") must instead have its limbs slowest LANDING before the
beats and off-beats.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from beatsync import HIP_LOW, LANDING
from solve import Rig, lowpass
from timing import landing_phase, limb_speed

ROOT = Path(__file__).resolve().parents[2]
rig = Rig()
failed = False
anchors = {v['id']: v.get('anchor', 'bounce') for v in json.loads((ROOT / 'scripts/mocap/sources.json').read_text(encoding='utf8'))['videos']}
for dance in json.loads((ROOT / 'scripts/mocap/dances.json').read_text(encoding='utf8'))['dances']:
    clip = json.loads((ROOT / f"assets/reference/motions/captured-dances/{dance['id']}.json").read_text())
    counts = sum(block['counts'] for block in dance['blocks'])
    tracks = {t['name']: t for t in clip['tracks']}
    height = np.array(tracks['Hips.position']['values']).reshape(-1, 3)[:, 1]
    frames = counts * 15
    # Phase of the hips' low point against the half-second beat, per 16-count window.
    phases, strength = [], []
    for start in range(0, frames - 16 * 15 + 1, 8 * 15):
        h = height[start:start + 16 * 15]
        h = h - lowpass(h, 30, .7)
        v = (h * np.exp(-2j * np.pi * np.arange(len(h)) / 15)).mean()
        low = (-np.angle(v) / (2 * np.pi) + .5) % 1
        phases.append(low if low < .5 else low - 1)
        strength.append(abs(v) * 2)
    phases, strength = np.array(phases), np.array(strength)
    mean = np.angle((np.exp(2j * np.pi * phases) * strength).sum()) / (2 * np.pi)
    def rotations(name):
        values = np.array(tracks[f'{name}.quaternion']['values']).reshape(-1, 4)
        # Joints that never move are stored with two keys.
        return R.from_quat(values if len(values) == len(height) else np.tile(values[0], (len(height), 1)))
    local = [rotations(name) for name in rig.names]
    world, position = rig.forward(local, hips=np.stack([np.zeros(len(height)), height, np.zeros(len(height))], 1))
    lowest = rig.sole_points(world, position)[:, :frames, 1].min()
    sound = abs(clip['duration'] - (counts / 2 + .32)) < 1e-9 and len(clip['tracks']) == 53 and lowest > -.06
    if all(anchors.get(block['src'], 'bounce') == 'landing' for block in dance['blocks']):
        # Where the limbs are slowest against the half-second beat, per 16-count window (known within half a beat).
        speed = limb_speed({'quat': np.stack([r.as_quat() for r in local], 1)[:frames], 'height': height[:frames], 'fps': 30}, rig)
        rows = np.array([landing_phase(speed[start:start + 16 * 15], 30, .5, start / 30) for start in range(0, frames - 16 * 15 + 1, 8 * 15)])
        landing = np.angle((np.exp(4j * np.pi * rows[:, 0]) * rows[:, 1]).sum()) / (4 * np.pi)
        ok = sound and abs(landing - LANDING) < .08
        timing = f"limbs land {landing * 500:+.0f} ms from the beat (target {LANDING * 500:+.0f} ms), 16-count windows {rows[:, 0].min() * 500:+.0f} to {rows[:, 0].max() * 500:+.0f} ms"
    else:
        ok = sound and abs(mean - HIP_LOW) < .08
        timing = (f"hips lowest {mean * 500:+.0f} ms after the beat (dancers: {HIP_LOW * 500:+.0f} ms), 16-count windows {phases.min() * 500:+.0f} to {phases.max() * 500:+.0f} ms | "
                  f"bounce {np.median(strength) * 100:.1f} cm")
    failed |= not ok
    print(f"{'ok  ' if ok else 'FAIL'} {dance['id']:<17} {counts} counts, {clip['duration']:.2f} s | {timing} | lowest sole {lowest * 100:+.1f} cm")
sys.exit(1 if failed else 0)
