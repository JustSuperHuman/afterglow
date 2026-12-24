"""Pose-per-beat contact sheets of a beat-synced take, for choosing phrases.

    python beatsheet.py VIDEO_ID OUT_PREFIX [--shots a-b] [--mirror]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

from solve import Rig

ROOT = Path(__file__).resolve().parents[2]
CHAINS = [(['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head'], (235, 235, 235)),
          (['Spine2', 'LeftShoulder', 'LeftArm', 'LeftForeArm', 'LeftHand'], (60, 170, 255)), (['Spine2', 'RightShoulder', 'RightArm', 'RightForeArm', 'RightHand'], (255, 150, 60)),
          (['Hips', 'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase'], (60, 170, 255)), (['Hips', 'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase'], (255, 150, 60))]


def figure(canvas, positions, rig, ox, oy, scale=62):
    # Draw far limbs first using depth so crossings read correctly.
    for chain, colour in sorted(CHAINS, key=lambda c: np.mean([positions[rig.index[n]][2] for n in c[0]])):
        points = [(int(ox + positions[rig.index[n]][0] * scale), int(oy - positions[rig.index[n]][1] * scale)) for n in chain]
        for a, b in zip(points[:-1], points[1:]):
            cv2.line(canvas, a, b, colour, 2, cv2.LINE_AA)
    head = positions[rig.index['Head']]
    cv2.circle(canvas, (int(ox + head[0] * scale), int(oy - (head[1] + .1) * scale)), 6, (235, 235, 235), 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('video'); parser.add_argument('prefix')
    parser.add_argument('--shots', default=None); parser.add_argument('--mirror', action='store_true')
    parser.add_argument('--rows', type=int, default=14)
    args = parser.parse_args()
    data = np.load(ROOT / f'assets/reference/motions/beat/{args.video}.npz')
    meta = json.loads(str(data['meta']))
    rig = Rig()
    quat = data['quat_mirror' if args.mirror else 'quat']
    lo, hi = (int(v) for v in args.shots.split('-')) if args.shots else (0, len(meta['shots']) - 1)
    cells = []  # (label, positions or None, quality)
    for shot in meta['shots'][lo:hi + 1]:
        a, n = shot['frame'], shot['frames']
        beat = data['beat'][a:a + n]
        whole = np.where(np.abs(beat - np.round(beat)) < 1e-6)[0]
        local = [R.from_quat(quat[a + whole, i]) for i in range(quat.shape[1])]
        hips = np.stack([np.zeros(len(whole)), data['height'][a + whole], np.zeros(len(whole))], 1)
        _, position = rig.forward(local, hips=hips)
        row = [(f"s{shot['shot']} b{int(round(beat[w]))}", position[:, k], float(data['quality'][a + w])) for k, w in enumerate(whole)]
        # Start each shot on a new row of eight.
        while len(cells) % 8:
            cells.append(None)
        cells.extend(row)
    cw, ch = 118, 150
    pages = [cells[i:i + 8 * args.rows] for i in range(0, len(cells), 8 * args.rows)]
    for page_index, page in enumerate(pages):
        rows = (len(page) + 7) // 8
        canvas = np.full((rows * ch, 8 * cw, 3), 22, np.uint8)
        for i, cell in enumerate(page):
            if cell is None:
                continue
            x, y = (i % 8) * cw, (i // 8) * ch
            label, positions, quality = cell
            if quality < .7:
                cv2.rectangle(canvas, (x + 1, y + 1), (x + cw - 2, y + ch - 2), (40, 40, 160), -1)
            cv2.line(canvas, (x + 8, y + ch - 12), (x + cw - 8, y + ch - 12), (70, 70, 70), 1)
            figure(canvas, positions, rig, x + cw // 2, y + ch - 12)
            cv2.putText(canvas, label, (x + 4, y + 13), cv2.FONT_HERSHEY_SIMPLEX, .38, (190, 190, 190), 1, cv2.LINE_AA)
        out = f'{args.prefix}-{page_index}.png'
        cv2.imwrite(out, canvas)
        print(out)


if __name__ == '__main__':
    main()
