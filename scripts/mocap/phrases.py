"""Table of eight-count phrases in a beat-synced take: tracking quality, facing and motion energy.

    python phrases.py VIDEO_ID COUNT_ONE [--span 8]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from solve import Rig

ROOT = Path(__file__).resolve().parents[2]


def table(video_id, count_one, span=8):
    data = np.load(ROOT / f'assets/reference/motions/beat/{video_id}.npz')
    meta = json.loads(str(data['meta']))
    rig = Rig()
    hips = rig.index['Hips']
    rows = []
    for shot in meta['shots']:
        if shot['beats'] < span:
            continue
        a, n = shot['frame'], shot['frames']
        quat, beat = data['quat'][a:a + n].astype(float), data['beat'][a:a + n]
        forward = R.from_quat(quat[:, hips]).apply([0, 0, 1])
        yaw = np.degrees(np.arctan2(forward[:, 0], forward[:, 2]))
        # Angular speed of the limbs, degrees per second at 120 BPM.
        speed = np.zeros(n)
        for name in ('LeftUpLeg', 'RightUpLeg', 'LeftLeg', 'RightLeg', 'LeftArm', 'RightArm', 'LeftForeArm', 'RightForeArm'):
            q = quat[:, rig.index[name]]
            speed[1:] += 2 * np.degrees(np.arccos(np.clip(np.abs(np.sum(q[1:] * q[:-1], axis=1)), 0, 1))) * 30 / 8
        first = np.ceil((beat[0] - count_one) / span) * span + count_one
        b = first
        while b + span <= beat[-1] + 1e-6:
            i, j = int(round((b - beat[0]) * 15)), int(round((b + span - beat[0]) * 15))
            turn = np.unwrap(np.radians(yaw[i:j + 1]))
            rows.append({'shot': shot['shot'], 'beat': int(round(b)), 'quality': float(data['quality'][a + i:a + j].mean()), 'yaw_start': float(yaw[i]), 'yaw_end': float(yaw[j]),
                         'turned': float(np.degrees(turn[-1] - turn[0])), 'facing_away': float((np.abs(yaw[i:j]) > 100).mean()), 'speed': float(speed[i:j].mean()), 'peak': float(np.percentile(speed[i:j], 99)),
                         'height': float(data['height'][a + i:a + j].mean()), 'air': float(data['air'][a + i:a + j].max()), 't': float((b + meta['shift']) / meta['rate'])})
            b += span
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('video'); parser.add_argument('count_one', type=int); parser.add_argument('--span', type=int, default=8)
    args = parser.parse_args()
    for r in table(args.video, args.count_one, args.span):
        print(f"s{r['shot']:<2} b{r['beat']:<4} t{r['t']:6.1f}  q{r['quality']:.2f}  yaw {r['yaw_start']:+5.0f}>{r['yaw_end']:+5.0f}  turned {r['turned']:+5.0f}  away {r['facing_away']:.2f}  speed {r['speed']:4.0f} peak {r['peak']:5.0f}  hips {r['height']:.2f} air {r['air']:.2f}")
