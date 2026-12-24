"""Put a solved take on the stage's beat clock.

    python beatsync.py VIDEO_ID [...]

The soundtrack gives tempo and beat phase (audiogrid.py). The dancer's own
movement then removes audio/video offset and drift. Styles that bounce on every
beat (shuffle, house, party steps) use the bounce, which also settles beat
against off-beat: in the cleanest sources the hips reach their low point 0.06
of a beat after the kick, so the take is slid until its own low point sits
there. Styles without that bounce (Charleston, locking, toprock) are marked
"anchor": "landing" in sources.json: their limbs are slowest just before each
beat and off-beat, where a step or a hit lands, and the take is slid by less
than a quarter beat until that sits 0.04 of a beat ahead of the kick. Each
continuous shot is resampled at 15 frames per beat, i.e. 30 fps once a beat
lasts the half second the stage assumes for every shared clip (120 BPM).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

from solve import continuous
from timing import bounce_phase, landing_phase, limb_speed

ROOT = Path(__file__).resolve().parents[2]
TAKES = ROOT / 'assets/reference/motions/takes'
BEAT = ROOT / 'assets/reference/motions/beat'
PER_BEAT = 15
HIP_LOW = .06   # beats after the kick at which a bouncing dancer's hips are lowest
LANDING = -.04  # beats: the limbs are slowest just before the beat a step or a hit lands on


def motion_grid(take, grid, anchor='bounce'):
    """Beat position of source time t: beta(t) = t * rate - shift.

    anchor 'bounce': the hips are lowest HIP_LOW after integer beta.
    anchor 'landing': the limbs are slowest LANDING before each beat and off-beat,
    on the side of the soundtrack's own kick.
    """
    fps, start = float(take['fps']), float(take['start'])
    period, offset = 60 / grid['bpm'], grid['low']['offset']
    height, good = np.asarray(take['height'], float), take['good']
    # A bounce repeats every beat, a landing every half beat.
    cycle, target = (1, HIP_LOW) if anchor == 'bounce' else (.5, LANDING)
    rows = []
    for a, b in take['shots']:
        beats = (b - a) / fps / period
        if beats < 3.5:
            continue
        size = int(min(beats, 8) * period * fps)
        speed = limb_speed({'quat': take['quat'][a:b], 'height': height[a:b], 'fps': fps}) if anchor == 'landing' else None
        for s in range(a, b - size + 1, max(1, int(2 * period * fps))):
            if good[s:s + size].mean() < .9:
                continue
            if anchor == 'landing':
                low, amp = landing_phase(speed[s - a:s - a + size], fps, period, start + s / fps - offset)
            else:
                low, amp = bounce_phase({'height': height[s:s + size], 'fps': fps}, period, start + s / fps - offset)
            rows.append((start + (s + size / 2) / fps, low, amp))
    rows = np.array(rows)
    weight = rows[:, 2] / rows[:, 2].sum()
    mean = np.angle((np.exp(2j * np.pi * rows[:, 1] / cycle) * weight).sum()) / (2 * np.pi) * cycle
    if anchor == 'landing':
        # Half a beat either way looks the same to this cue: stay on the side of the kick.
        mean = (mean - target + cycle / 2) % cycle - cycle / 2 + target
    residual = (rows[:, 1] - mean + cycle / 2) % cycle - cycle / 2
    centre = (rows[:, 0] * weight).sum()
    constant, slope = float((residual * weight).sum()), 0.0
    # A long continuous take can drift against its soundtrack; short demo shots cannot show it.
    continuous_take = len(take['shots']) <= 6 and len(rows) >= 8
    if continuous_take:
        x = rows[:, 0] - centre
        w = weight.copy()
        for _ in range(4):
            slope_try = (w * x * residual).sum() / (w * x * x).sum()
            const_try = (w * residual).sum() / w.sum()
            error = residual - const_try - slope_try * x
            w = weight / (1 + (error / .08) ** 2)
        gain = 1 - (weight * error ** 2).sum() / (weight * (residual - constant) ** 2).sum()
        if gain > .3 and abs(slope_try) * np.ptp(rows[:, 0]) < .8 * cycle:
            constant, slope = float(const_try), float(slope_try)
    # phase(t) = mean + constant + slope * (t - centre); beta = (t - offset) / period - (phase(t) - target)
    rate = 1 / period - slope
    shift = offset / period + mean + constant - slope * centre - target
    spread = float(np.sqrt((weight * (residual - constant - slope * (rows[:, 0] - centre)) ** 2).sum()))
    info = {'anchor': anchor, 'drift_beats_per_min': float(slope * 60), 'spread_beats': spread, 'windows': int(len(rows))}
    if anchor == 'bounce':
        info |= {'hip_low_phase': float(mean + constant), 'bounce_m': float(np.median(rows[:, 2]))}
    else:
        info |= {'landing_phase': float(mean + constant), 'moved_beats': float(mean + constant - target)}
    return rate, shift, info


def resample(values, source_times, times, rotation):
    if rotation:
        out = np.zeros((len(times), values.shape[1], 4), np.float32)
        for b in range(values.shape[1]):
            out[:, b] = continuous(Slerp(source_times, R.from_quat(values[:, b]))(times).as_quat())
        return out
    return np.interp(times, source_times, values).astype(np.float32)


def sync(video_id):
    take = np.load(TAKES / f'{video_id}.npz')
    grid = json.loads((ROOT / f'assets/reference/dance-videos/{video_id}/grid.json').read_text())
    sources = json.loads((ROOT / 'scripts/mocap/sources.json').read_text(encoding='utf8'))['videos']
    anchor = next((v.get('anchor', 'bounce') for v in sources if v['id'] == video_id), 'bounce')
    rate, shift, info = motion_grid(take, grid, anchor)
    fps, start = float(take['fps']), float(take['start'])
    source = start + np.arange(len(take['height'])) / fps
    out = {'quat': [], 'quat_mirror': [], 'height': [], 'air': [], 'beat': [], 'shot': [], 'quality': []}
    shots = []
    unc = np.asarray(take['unc'], float)
    for index, (a, b) in enumerate(take['shots']):
        if b - a < 4:
            continue
        first = np.ceil((source[a] * rate - shift) * PER_BEAT) / PER_BEAT
        last = np.floor((source[b - 1] * rate - shift) * PER_BEAT) / PER_BEAT
        count = int(round((last - first) * PER_BEAT)) + 1
        if count < PER_BEAT * 2:
            continue
        beat = first + np.arange(count) / PER_BEAT
        times = (beat + shift) / rate
        segment = slice(a, b)
        out['quat'].append(resample(take['quat'][segment], source[segment], times, True))
        out['quat_mirror'].append(resample(take['quat_mirror'][segment], source[segment], times, True))
        out['height'].append(resample(take['height'][segment], source[segment], times, False))
        out['air'].append(resample(take['air'][segment], source[segment], times, False))
        quality = np.interp(times, source[segment], (take['good'][segment] & (unc[segment] < 2.2 * np.median(unc[take['good']]))).astype(float))
        out['quality'].append(quality.astype(np.float32))
        out['beat'].append(beat)
        out['shot'].append(np.full(count, len(shots)))
        shots.append({'shot': len(shots), 'frame': int(sum(len(x) for x in out['beat'][:-1])), 'frames': count, 'first_beat': float(first), 'beats': float(last - first),
                      'source_start': float(source[a]), 'source_end': float(source[b - 1]), 'quality': float(quality.mean())})
    meta = {'id': video_id, 'bpm': grid['bpm'], 'rate': rate, 'shift': shift, **info, 'shots': shots}
    BEAT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(BEAT / f'{video_id}.npz', **{k: np.concatenate(v) for k, v in out.items()}, meta=json.dumps(meta))
    (BEAT / f'{video_id}.json').write_text(json.dumps(meta, indent=1))
    return meta


if __name__ == '__main__':
    for video_id in sys.argv[1:]:
        meta = sync(video_id)
        lengths = [round(s['beats'], 1) for s in meta['shots']]
        print(video_id, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in meta.items() if k != 'shots'}), 'shot beats:', lengths[:60])
