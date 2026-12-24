"""Beat grid of a reference video and how the dancer sits on it."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from solve import Rig, lowpass

ROOT = Path(__file__).resolve().parents[2]


def refine_grid(onsets, bpm, span=2.0):
    """Tempo and phase that best explain percussive onsets as one steady grid."""
    onsets = np.asarray(onsets, float)
    best = (0, bpm, 0.0)
    for step in (.02, .002):
        for candidate in np.arange(best[1] - span, best[1] + span + 1e-9, step):
            period = 60 / candidate
            vector = np.exp(2j * np.pi * onsets / period).mean()
            if abs(vector) > best[0]:
                best = (abs(vector), candidate, (np.angle(vector) / (2 * np.pi)) % 1 * period)
        span = .06
    strength, bpm, offset = best
    return float(bpm), float(offset), float(strength)


def load_grid(video_id):
    beats = json.loads((ROOT / f'assets/reference/dance-videos/{video_id}/beats.json').read_text())
    bpm, offset, strength = refine_grid(beats['kicks'], beats['bpm'])
    return {'bpm': bpm, 'offset': offset, 'strength': strength, 'analyzer_bpm': beats['bpm'], 'analyzer_offset': beats['offset'], 'drops': beats['drops'], 'kicks': beats['kicks'], 'snares': beats['snares'], 'duration': beats['duration']}


def feet(take, rig=None):
    """Sole heights and horizontal foot speed per frame: arrays [T, 2] (left, right)."""
    rig = rig or Rig()
    quat = take['quat']
    local = [R.from_quat(quat[:, i]) for i in range(quat.shape[1])]
    hips = np.stack([np.zeros(len(quat)), take['height'], np.zeros(len(quat))], 1)
    world, position = rig.forward(local, hips=hips)
    soles = rig.sole_points(world, position)  # [6, T, 3]
    height = np.stack([soles[:3, :, 1].min(0), soles[3:, :, 1].min(0)], 1)
    ankle = np.stack([position[rig.index['LeftFoot']], position[rig.index['RightFoot']]], 1)  # [T, 2, 3]
    return height, ankle


def step_times(take, rig=None):
    """Moments a foot lands: sole height falls through 2.5 cm after being clearly off the floor."""
    fps = float(take['fps'])
    height, _ = feet(take, rig)
    times = []
    for side in range(2):
        h = height[:, side]
        airborne = False
        for t in range(1, len(h)):
            if h[t] > .05:
                airborne = True
            elif airborne and h[t] < .025:
                # Interpolate the crossing for sub-frame timing.
                span = h[t - 1] - h[t]
                times.append((t - 1 + ((h[t - 1] - .025) / span if span > 1e-6 else 0)) / fps)
                airborne = False
    return np.sort(np.array(times))


def bounce_phase(take, period, start=0.0):
    """Phase (in beats, -0.5..0.5) of the hips' lowest point relative to the beat, and its strength."""
    fps = float(take['fps'])
    h = np.asarray(take['height'], float)
    time = start + np.arange(len(h)) / fps
    h = h - lowpass(h, fps, .7)
    vector = (h * np.exp(-2j * np.pi * time / period)).mean()
    # h ~ A cos(2 pi (t - t_peak) / T) gives a vector of angle -2 pi t_peak / T;
    # the low point is half a period after the peak.
    low = (-np.angle(vector) / (2 * np.pi) + .5) % 1
    return float(low if low < .5 else low - 1), float(abs(vector) * 2)


MOVERS = ['LeftFoot', 'RightFoot', 'LeftHand', 'RightHand', 'LeftLeg', 'RightLeg', 'LeftForeArm', 'RightForeArm', 'Head']


def limb_speed(take, rig=None):
    """Summed speed of the limbs (m/s) per frame. It dips where a step or a hit lands."""
    rig = rig or Rig()
    quat = take['quat']
    local = [R.from_quat(quat[:, i]) for i in range(quat.shape[1])]
    hips = np.stack([np.zeros(len(quat)), take['height'], np.zeros(len(quat))], 1)
    _, position = rig.forward(local, hips=hips)
    total = np.zeros(len(quat))
    for name in MOVERS:
        total += np.linalg.norm(np.gradient(position[rig.index[name]], axis=0), axis=1) * float(take['fps'])
    return total


def landing_phase(speed, fps, period, start=0.0):
    """Phase (in beats, -0.25..0.25) at which the limbs are slowest, and its strength.

    Steps and hits land on beats and on the off-beats between them, so the dip
    repeats every half beat and the answer is only known within half a beat.
    """
    v = np.asarray(speed, float)
    time = start + np.arange(len(v)) / fps
    vector = ((v - v.mean()) * np.exp(-4j * np.pi * time / period)).mean()
    low = ((-np.angle(vector) / (2 * np.pi) + .5) % 1) / 2
    return float(low if low < .25 else low - .5), float(abs(vector) * 2)
