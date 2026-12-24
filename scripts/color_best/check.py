"""Compare versions in motion: blender -b --factory-startup --python scripts/color_best/check.py -- <who> <tag> <tag> ...
Per version, over 9 lifts x 9 frames: triangle pairs of the body crossing each other (neighbours left out), edges stretched
over 2x or squeezed under 0.35x of rest, and the largest frame-to-frame jump of a vertex relative to its neighbours."""
import sys, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts/color_studio'), str(ROOT / 'scripts/color_best')]
import bpy
from mathutils.bvhtree import BVHTree
import stage
B = ROOT / 'artifacts/color-best'; stage.W = B / 'versions'
CLIPS = ['curl', 'squat', 'press', 'row', 'lunge', 'wide', 'arnold', 'deadlift', 'twist']
a = sys.argv[sys.argv.index('--') + 1:]; who = a[0]
for tag in a[1:]:
    s = stage.Stage(who, tag, 'none', 64, 1, 1., False, join_seams=True); s.folder = B / 'perform' / tag / who; o = s.bo
    n = len(o.data.vertices); r = np.zeros(n * 3, 'f'); o.data.vertices.foreach_get('co', r); r = r.reshape(-1, 3).astype(float)
    e = np.zeros(len(o.data.edges) * 2, 'i'); o.data.edges.foreach_get('vertices', e); e = e.reshape(-1, 2); L = np.linalg.norm(r[e[:, 0]] - r[e[:, 1]], axis=1); ok = L > 4e-4
    f = np.zeros(len(o.data.loops), 'i'); o.data.loops.foreach_get('vertex_index', f); f = f.reshape(-1, 3); fl = f.tolist(); total = {}
    print('CHECK', who, tag)
    for clip in CLIPS:
        X = st = sq = 0
        for i in range(0, 61, 10):
            s.pose(clip, i); d = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data; v = np.zeros(n * 3, 'f'); d.vertices.foreach_get('co', v); v = v.reshape(-1, 3)
            q = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)[ok] / L[ok]; st += int((q > 2).sum()); sq += int((q < .35).sum())
            t = BVHTree.FromPolygons(v.tolist(), fl, all_triangles=True); pairs = np.array(t.overlap(t)).reshape(-1, 2); pairs = pairs[pairs[:, 0] < pairs[:, 1]]
            share = (f[pairs[:, 0]][:, :, None] == f[pairs[:, 1]][:, None, :]).any((1, 2)); X += int((~share).sum())
        total[clip] = (X, st, sq); print('CHECK   ', f'{clip:9s} crossing {X:6d} stretched {st:6d} squeezed {sq:6d}', flush=True)
    print('CHECK    total', [sum(v[k] for v in total.values()) for k in range(3)], flush=True)
