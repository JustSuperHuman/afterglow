"""When does the on-screen caption change? Step-by-step videos name each move as it starts.

    python labels.py VIDEO_ID X Y W H [--dark] [--save PREFIX]

X Y W H is the caption's box as fractions of the frame. Prints the time of
every change and the beat it falls on in the beat-synced take, which is where
a new step (and so a count one) begins. --save writes the caption crops.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def changes(video_id, box, save=None, dark=False):
    video = cv2.VideoCapture(str(ROOT / f'assets/reference/dance-videos/{video_id}/video.mp4'))
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    width, height = int(video.get(3)), int(video.get(4))
    x, y, w, h = int(box[0] * width), int(box[1] * height), int(box[2] * width), int(box[3] * height)
    meta = json.loads((ROOT / f'assets/reference/motions/beat/{video_id}.json').read_text())
    step = max(1, round(fps / 10))
    current, pending, found, frame = None, 0, [], 0
    while True:
        ok, image = video.read()
        if not ok:
            break
        if frame % step == 0:
            crop = cv2.cvtColor(image[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
            # Captions are flat bright text, or dark text on a pale card (--dark): keep that ink.
            mask = cv2.resize(((crop < 110) if dark else (crop > 215)).astype(np.float32), (96, 24), interpolation=cv2.INTER_AREA)
            if current is None:
                current = mask
            else:
                union = np.maximum(mask, current).sum()
                differs = union > 6 and np.abs(mask - current).sum() / union > .45
                if differs:
                    pending += 1
                else:
                    pending = 0
                    current = .8 * current + .2 * mask
                # A caption that stays different for 0.3 s is a new caption (a dancer's hand passing is not).
                if pending >= 3:
                    time = (frame - (pending - 1) * step) / fps
                    found.append({'time': round(time, 2), 'beat': round(time * meta['rate'] - meta['shift'], 2), 'ink': round(float(mask.sum()), 1)})
                    if save:
                        cv2.imwrite(f'{save}-{len(found):02d}.png', image[y:y + h, x:x + w])
                    current, pending = mask, 0
        frame += 1
    return found


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('video'); parser.add_argument('box', type=float, nargs=4); parser.add_argument('--save'); parser.add_argument('--dark', action='store_true')
    args = parser.parse_args()
    previous = None
    for row in changes(args.video, args.box, args.save, args.dark):
        gap = '' if previous is None else f"  +{row['beat'] - previous:.1f} beats"
        print(f"t {row['time']:7.2f}  beat {row['beat']:7.2f}  mod 8 {row['beat'] % 8:4.1f}  ink {row['ink']:6.1f}{gap}")
        previous = row['beat']
