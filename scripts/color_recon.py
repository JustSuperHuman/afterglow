"""Shoulder rebuild helpers for the Color dancers (numpy/scipy): T-pose skeleton, exact un-posing through the
runtime skin, mesh Laplacians."""
import copy, sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
sys.path.insert(0, str(Path(__file__).parent))
import color_skin as cskin

ARM_KEYS = ('Upperarm', 'Forearm', 'Elbow', 'Hand', 'Thumb', 'Index', 'Mid', 'Ring', 'Pinky')


def chain(skel, root):
    out = []; stack = [skel.idx[root]]
    while stack:
        i = stack.pop(); out.append(i); stack.extend(skel.kids[i])
    return out


def t_skeleton(skel, elevation=0.0, roll=None):
    """Copy of the skeleton with each arm chain swung rigidly about its shoulder so the upper arm points sideways
    (elevation degrees above horizontal), then turned about its own axis by roll[c] degrees (right-handed about the
    arm, shoulder to elbow). Returns (skeleton, {c: R}) with R the rest->T rotation of that arm."""
    t = copy.deepcopy(skel); turns = {}
    for c, _ in cskin.SIDES:
        sign = 1 if c == 'L' else -1
        e = np.radians(elevation); target = np.array([sign * np.cos(e), 0, np.sin(e)])
        R = cskin.rot_between(skel.arm_dir(c), target); h = skel.h(f'CC_Base_{c}_Upperarm')
        if roll and roll.get(c): R = cskin.rot(target, roll[c]) @ R
        for i in chain(skel, f'CC_Base_{c}_Upperarm'):
            t.head[i] = R @ (skel.head[i] - h) + h; t.tail[i] = R @ (skel.tail[i] - h) + h
            t.rest[i] = skel.rest[i].copy(); t.rest[i][:3, :3] = R @ skel.rest[i][:3, :3]; t.rest[i][:3, 3] = R @ (skel.rest[i][:3, 3] - h) + h
        turns[c] = R
    return t, turns


def swing_pose(tskel, turns, frac=1.0):
    """Runtime pose of the T skeleton that returns each arm toward the sculpt's rest (frac=1) by a pure swing."""
    local = {}
    for c, R in turns.items():
        q = cskin.mat_quat(R.T); q = cskin.slerp(cskin.IDENT, q, frac)
        local[f'CC_Base_{c}_Upperarm'] = cskin.quat_mat(q)
    return tskel.pose(local)


def dq_mask(body, edges=None, smooth=6):
    g = body.bone_weight(lambda n: any(k in n for k in ('Clavicle', 'Upperarm', 'Spine02', 'RibsTwist', 'Breast')))
    away = body.bone_weight(lambda n: any(k in n for k in ('Forearm', 'Hand', 'Head', 'Elbow', 'Thumb', 'Index', 'Mid', 'Ring', 'Pinky', 'Facial', 'Jaw')))
    m = np.clip(1.5 * g, 0, 1) * (1 - np.clip(2 * away, 0, 1))
    if smooth:
        L = Laplacian(len(body.P), body.edges() if edges is None else edges)
        for _ in range(smooth): m = L.smooth(m, .5)
    return np.clip(m, 0, 1)


class Laplacian:
    """Uniform graph Laplacian on vertices."""

    def __init__(self, n, edges):
        self.n = n; self.e = edges
        i = np.concatenate([edges[:, 0], edges[:, 1]]); j = np.concatenate([edges[:, 1], edges[:, 0]])
        A = sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n)); self.A = A
        self.deg = np.asarray(A.sum(1)).ravel(); self.deg[self.deg == 0] = 1
        self.Avg = sp.diags(1 / self.deg) @ A
        self.L = sp.identity(n, format='csr') - self.Avg                    # row-normalised: (L x)_i = x_i - mean(neighbours)

    def smooth(self, x, lam=.5, mask=None):
        d = self.Avg @ x - x
        if mask is not None: d = d * (mask[:, None] if d.ndim == 2 else mask)
        return x + lam * d


def cot_laplacian(P, F):
    """Symmetric cotangent Laplacian (positive semidefinite) and lumped vertex areas."""
    n = len(P); I = []; J = []; V = []
    area = np.zeros(n)
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u = P[F[:, a]] - P[F[:, c]]; v = P[F[:, b]] - P[F[:, c]]
        cr = np.linalg.norm(np.cross(u, v), axis=1); cot = (u * v).sum(1) / np.maximum(cr, 1e-12)
        cot = np.clip(cot, -5, 20) * .5
        I += [F[:, a], F[:, b], F[:, a], F[:, b]]; J += [F[:, b], F[:, a], F[:, a], F[:, b]]; V += [-cot, -cot, cot, cot]
        if a == 0: np.add.at(area, F.ravel(), np.repeat(cr / 6, 3))
    L = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(n, n))
    return L, np.maximum(area, 1e-12)


def unpose(S, idx, w, G, dqs):
    """Exact inverse of the runtime skin: the rest positions that skin to S under G."""
    A, t = cskin.skin_maps(idx, w, G, dqs)
    return np.linalg.solve(A, (S - t)[..., None])[..., 0]
