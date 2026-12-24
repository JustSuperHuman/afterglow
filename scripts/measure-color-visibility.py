"""How much of the sky each vertex of the arms-down sculpt sees: the fraction of hemisphere rays that escape, and
the nearest hit. Skin pressed against other skin (arm against ribs) scores near 0; the shoulder rebuild replaces it.

    blender -b --factory-startup -P scripts/measure-color-visibility.py -- body.npz out.npy [rays] [range]"""
import sys
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index('--') + 1:]
z = np.load(argv[0], allow_pickle=True); P = z['dense_co'].astype(np.float64)
ls, lt, lv = z['dense_loop_start'], z['dense_loop_total'], z['dense_loop_vert']; tris = []
for n in np.unique(lt):
    base = ls[lt == n]
    for k in range(1, n - 1): tris.append(np.stack([lv[base], lv[base + k], lv[base + k + 1]], 1))
F = np.concatenate(tris)
K = int(argv[2]) if len(argv) > 2 else 48; RANGE = float(argv[3]) if len(argv) > 3 else 0.35
n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); N = np.zeros_like(P)
for k in range(3): np.add.at(N, F[:, k], n)
N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)
tree = BVHTree.FromPolygons([Vector(p) for p in P], [tuple(int(i) for i in f) for f in F], all_triangles=True)
rng = np.random.default_rng(7)
# cosine-weighted hemisphere directions in a local frame
u = rng.random(K); v = rng.random(K); r = np.sqrt(u); th = 2 * np.pi * v
loc = np.stack([r * np.cos(th), r * np.sin(th), np.sqrt(1 - u)], 1)
t1 = np.cross(N, [0, 0, 1.0]); bad = np.linalg.norm(t1, axis=1) < 1e-3; t1[bad] = np.cross(N[bad], [1.0, 0, 0])
t1 /= np.linalg.norm(t1, axis=1, keepdims=True); t2 = np.cross(N, t1)
open_ = np.zeros(len(P), np.float32); near = np.full(len(P), RANGE, np.float32)
for i in range(len(P)):
    o = Vector(P[i] + N[i] * 4e-4); free = 0; dm = RANGE
    for k in range(K):
        d = t1[i] * loc[k, 0] + t2[i] * loc[k, 1] + N[i] * loc[k, 2]
        hit = tree.ray_cast(o, Vector(d), RANGE)
        if hit[0] is None: free += 1
        elif hit[3] < dm: dm = hit[3]
    open_[i] = free / K; near[i] = dm
np.save(argv[1], np.stack([open_, near], 1))
print('AO DONE', len(P), float(open_.mean()))
