"""Shared helpers: takes on the canonical rig <-> three.js AnimationClip JSON."""
import json

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

from solve import Rig, continuous, normalize

SEAM = .32  # seconds the stage blends from a clip's tail back into its start
BEAT = .5   # the stage counts every shared clip at 120 BPM


def resample(quat, height, source_times, times):
    """Sample rig-local rotations [T, B, 4] and hip height at new times (slerp / linear)."""
    out = np.zeros((len(times), quat.shape[1], 4), np.float64)
    clipped = np.clip(times, source_times[0], source_times[-1])
    for b in range(quat.shape[1]):
        out[:, b] = Slerp(source_times, R.from_quat(quat[:, b]))(clipped).as_quat()
        out[:, b] = continuous(out[:, b])
    return out, np.interp(clipped, source_times, height)


def clip_json(rig, quat, height, fps=30, name='captured'):
    """A three.js AnimationClip (toJSON layout) on the canonical rig."""
    frames = len(quat)
    times = [round(i / fps, 5) for i in range(frames)]
    hips = rig.rest[rig.index['Hips']]
    position = np.stack([np.full(frames, hips[0]), height, np.full(frames, hips[2])], axis=1)
    tracks = [{'name': 'Hips.position', 'times': times, 'values': np.round(position, 5).reshape(-1).tolist(), 'type': 'vector'}]
    for track in rig.track_order[1:]:
        bone = rig.index[track.split('.')[0]]
        values = np.round(normalize(continuous(np.asarray(quat[:, bone], np.float64))), 6)
        if np.abs(values - values[0]).max() < 1e-6:
            # A joint that never moves (the relaxed fingers) needs a first and a last key only.
            tracks.append({'name': track, 'times': [times[0], times[-1]], 'values': np.concatenate([values[0], values[0]]).tolist(), 'type': 'quaternion'})
            continue
        tracks.append({'name': track, 'times': times, 'values': values.reshape(-1).tolist(), 'type': 'quaternion'})
    return {'name': name, 'duration': times[-1], 'tracks': tracks, 'blendMode': 2500}


def write_clip(path, clip):
    with open(path, 'w') as handle:
        json.dump(clip, handle, separators=(',', ':'))


__all__ = ['Rig', 'resample', 'clip_json', 'write_clip', 'SEAM', 'BEAT']
