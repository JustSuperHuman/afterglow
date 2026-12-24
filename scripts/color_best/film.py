"""Workout reps of one version, numbered frames: blender -b --factory-startup --python scripts/color_best/film.py -- <who> <tag> <px>"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lineup, stage
who, tag, px = sys.argv[sys.argv.index('--') + 1:][:3]
stage.W = lineup.B / 'versions'
s = stage.Stage(who, tag, 'none', int(px), 32, 1., True, join_seams=True); s.folder = lineup.B / 'perform' / tag / who
# clip: centre, yaw, elevation, span
VIEWS = {'curl': ((0, -.05, 1.15), 25, 3, 1.35), 'squat': ((0, -.08, .85), 42, 5, 2.0), 'press': ((0, -.05, 1.35), -15, 3, 1.7),
         'row': ((0, -.1, .88), 60, 6, 1.7), 'lunge': ((0, -.05, .9), 58, 4, 2.0), 'deadlift': ((0, -.1, .85), 50, 5, 2.0)}
for clip, view in VIEWS.items():
    for k, i in enumerate(range(0, 120, 2)):
        out = lineup.B / 'film' / who / tag / clip / f'{k:03d}.png'
        if out.exists(): continue
        out.parent.mkdir(parents=True, exist_ok=True); s.pose(clip, i); s.expression(); s.take(out, view)
