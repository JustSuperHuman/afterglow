"""Measure an exercise demo against its clip, on the character that performs it.

    python scripts/mocap/exercise_check.py [SLUG ...]

For every exercise in the last demo's program (exercise-demo.mjs writes it to
.cache/mocap/exercise-demo/program.json) the character is posed at every frame
exactly as the film shows it, and three things are measured on its skeleton:

  planted feet   how far the ball of each planted foot strays from its place
  steadiness     what a 2.5 Hz low-pass still removes from the hands and head:
                 frame-to-frame wobble rather than movement
  limb angles    the angle of each limb in the picture against the same limb
                 in the clip (the estimator's 2-D joints), frame by frame
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parents[2]
MM = 1750 / 2.5  # millimetres per stage unit for a performer 1.75 m tall
BONES = ['hips', 'neck', 'head', 'leftarm', 'leftforearm', 'lefthand', 'rightarm', 'rightforearm', 'righthand',
         'leftupleg', 'leftleg', 'leftfoot', 'lefttoebase', 'rightupleg', 'rightleg', 'rightfoot', 'righttoebase']
# Limb: (name, rig bone from, rig bone to, SMPL joint from, SMPL joint to)
LIMBS = [('left upper arm', 'leftarm', 'leftforearm', 16, 18), ('left forearm', 'leftforearm', 'lefthand', 18, 20),
         ('right upper arm', 'rightarm', 'rightforearm', 17, 19), ('right forearm', 'rightforearm', 'righthand', 19, 21),
         ('left thigh', 'leftupleg', 'leftleg', 1, 4), ('left shin', 'leftleg', 'leftfoot', 4, 7),
         ('right thigh', 'rightupleg', 'rightleg', 2, 5), ('right shin', 'rightleg', 'rightfoot', 5, 8)]


def wobble(track, fps=30):
    """What a 2.5 Hz low-pass, run round the loop, removes from a position track [T, 3] (mm rms)."""
    b, a = butter(2, 2.5 / (fps / 2))
    smooth = filtfilt(b, a, np.concatenate([track] * 3), axis=0)[len(track):2 * len(track)]
    return float(np.sqrt(((track - smooth) ** 2).sum(1).mean()))


program = json.loads((ROOT / '.cache/mocap/exercise-demo/program.json').read_text())
wanted = sys.argv[1:]
for entry in program:
    if wanted and entry['slug'] not in wanted:
        continue
    clip = ROOT / f"assets/reference/motions/exercises/clips/{entry['slug']}.json"
    frames = len(json.loads(clip.read_text())['contacts']) - 1
    times = ','.join(f'{i / 30:.5f}' for i in range(frames))
    command = ['node', 'scripts/mocap/review-still.mjs', '--clip', str(clip), '--model', entry['model'], '--mode', 'raw', '--planted', '1', '--theme', 'light',
               '--pulse', '0', '--width', '256', '--height', '256', '--times', times, '--probe', ','.join(BONES)] + (['--prop', entry['prop']] if entry.get('prop') else [])
    out = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    rows = json.loads(out.stdout.strip().split('\n')[-1])
    at = {bone: np.array([row['bones'][bone][:3] for row in rows]) * MM for bone in BONES}
    print(f"\n{entry['name']} on {entry['performer']} ({frames} frames)")
    for side in ('left', 'right'):
        ball, ankle = at[f'{side}toebase'], at[f'{side}foot']
        print(f"  {side} foot: ball of the foot strays {np.linalg.norm(ball - ball.mean(0), axis=1).max():.2f} mm, ankle {np.linalg.norm(ankle - ankle.mean(0), axis=1).max():.1f} mm (an ankle moves when its heel lifts)")
    print('  steadiness: ' + ', '.join(f"{name} {wobble(at[bone]):.2f} mm" for name, bone in [('left hand', 'lefthand'), ('right hand', 'righthand'), ('head', 'head'), ('hips', 'hips')]))
    capture = np.load(ROOT / f"assets/reference/motions/exercises/captured/{entry['slug']}.npz")
    seen = capture['joints2d'][:frames]
    usable = capture['valid'][:frames]
    differences = {}
    for name, a, b, ja, jb in LIMBS:
        ours = at[b] - at[a]
        theirs = seen[:, jb] - seen[:, ja]
        delta = np.degrees(np.arctan2(ours[:, 0], ours[:, 1]) - np.arctan2(theirs[:, 0], -theirs[:, 1]))
        delta = (delta + 180) % 360 - 180
        # A limb that points at the camera has no angle in the picture: leave those frames out.
        flat = (np.linalg.norm(ours[:, :2], axis=1) > .5 * np.linalg.norm(ours, axis=1)) & usable
        differences[name] = float(np.abs(delta[flat]).mean()) if flat.sum() > 10 else float('nan')
    torso = at['neck'] - (at['leftupleg'] + at['rightupleg']) / 2
    theirs = seen[:, 12] - (seen[:, 1] + seen[:, 2]) / 2
    lean = np.degrees(np.arctan2(torso[:, 0], torso[:, 1]) - np.arctan2(theirs[:, 0], -theirs[:, 1]))
    lean = (lean + 180) % 360 - 180
    print(f"  torso line in the picture: {np.abs(lean[usable]).mean():.1f} deg from the clip (largest {np.abs(lean[usable]).max():.1f})")
    print('  limb angles in the picture, mean difference from the clip (deg): ' + ', '.join(f'{name} {value:.1f}' for name, value in differences.items()))
    print(f"  all limbs: {np.nanmean(list(differences.values())):.1f} deg")
