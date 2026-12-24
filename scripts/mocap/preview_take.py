"""Write a stretch of a solved take as a clip for review.mjs (source timing, no beat warp).

    python preview_take.py TAKE.npz OUT.json [--start S] [--seconds N]
"""
import argparse

import numpy as np

from clipio import Rig, clip_json, resample, write_clip, SEAM

parser = argparse.ArgumentParser()
parser.add_argument('take'); parser.add_argument('out')
parser.add_argument('--start', type=float, default=0); parser.add_argument('--seconds', type=float, default=None)
args = parser.parse_args()
take = np.load(args.take)
fps = float(take['fps']); source = np.arange(len(take['quat'])) / fps
seconds = args.seconds or source[-1] - args.start
beats = max(4, int((seconds - SEAM) * 2 // 4) * 4)
times = args.start + np.arange(int(round((beats / 2 + SEAM) * 30)) + 1) / 30
quat, height = resample(take['quat'], take['height'], source, times)
write_clip(args.out, clip_json(Rig(), quat, height))
print(f'{args.out}: {beats} counts, {len(times)} frames')
