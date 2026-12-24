"""Shared surface helpers for the Mr. Color v3 rebuild (numpy + scipy, no Blender)."""
import numpy as np
from scipy.spatial import cKDTree


def closest_on_tri(p, a, b, c):
    """Vectorized closest point on triangles (Ericson). Returns barycentrics (n, 3)."""
    ab = b - a; ac = c - a; ap_ = p - a
    d1 = np.einsum('ij,ij->i', ab, ap_); d2 = np.einsum('ij,ij->i', ac, ap_)
    bp = p - b; d3 = np.einsum('ij,ij->i', ab, bp); d4 = np.einsum('ij,ij->i', ac, bp)
    cp = p - c; d5 = np.einsum('ij,ij->i', ab, cp); d6 = np.einsum('ij,ij->i', ac, cp)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    bary = np.zeros((len(p), 3)); done = np.zeros(len(p), bool)

    def put(m, b0, b1, b2):
        m = m & ~done; bary[m, 0] = b0[m]; bary[m, 1] = b1[m]; bary[m, 2] = b2[m]; done[m] = True
    one = np.ones(len(p)); zero = np.zeros(len(p))
    put((d1 <= 0) & (d2 <= 0), one, zero, zero)
    put((d3 >= 0) & (d4 <= d3), zero, one, zero)
    with np.errstate(divide='ignore', invalid='ignore'):
        v = d1 / (d1 - d3); put((vc <= 0) & (d1 >= 0) & (d3 <= 0), 1 - v, v, zero)
        put((d6 >= 0) & (d5 <= d6), zero, zero, one)
        w = d2 / (d2 - d6); put((vb <= 0) & (d2 >= 0) & (d6 <= 0), 1 - w, zero, w)
        w2 = (d4 - d3) / ((d4 - d3) + (d5 - d6)); put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), zero, 1 - w2, w2)
        den = 1 / (va + vb + vc); v3 = vb * den; w3 = vc * den
    put(np.ones(len(p), bool), 1 - v3 - w3, v3, w3)
    return np.nan_to_num(bary)


def tri_normals(P, tv):
    n = np.cross(P[tv[:, 1]] - P[tv[:, 0]], P[tv[:, 2]] - P[tv[:, 0]])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)


def vert_normals(P, tv):
    n = np.cross(P[tv[:, 1]] - P[tv[:, 0]], P[tv[:, 2]] - P[tv[:, 0]])
    N = np.zeros_like(P)
    for k in range(3):
        for a in range(3): N[:, a] += np.bincount(tv[:, k], weights=n[:, a], minlength=len(P))
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-20)


class Surface:
    """Closest-point queries on a triangle mesh, optionally restricted to triangles facing a given direction."""

    def __init__(self, P, tv):
        self.P, self.tv = P, tv
        nv = len(P)
        order = np.argsort(tv.ravel(), kind='stable'); vt = (order // 3).astype(np.int64)
        starts = np.searchsorted(tv.ravel()[order], np.arange(nv + 1)); cnt = np.diff(starts)
        self.inc = np.full((nv, int(cnt.max())), -1, np.int64)
        for k in range(self.inc.shape[1]):
            m = cnt > k; self.inc[m, k] = vt[starts[:-1][m] + k]
        self.kd = cKDTree(P); self.NT = tri_normals(P, tv)

    def locate(self, X, Nq=None, k=4, min_dot=0.35):
        """-> (triangle, barycentric, distance); triangle -1 where nothing facing the same way was found"""
        k = k if Nq is None else max(k, 48)
        _, nn = self.kd.query(X, k=k)
        cand = self.inc[nn].reshape(len(X), -1)
        best_t = np.full(len(X), -1); best_b = np.zeros((len(X), 3)); best_d = np.full(len(X), np.inf)
        P, tv = self.P, self.tv
        for j in range(cand.shape[1]):
            t = cand[:, j]; ok = t >= 0
            if Nq is not None: ok &= np.einsum('ij,ij->i', self.NT[np.where(ok, t, 0)], Nq) > min_dot
            if not ok.any(): continue
            tt = np.where(ok, t, 0)
            a, b, c = P[tv[tt, 0]], P[tv[tt, 1]], P[tv[tt, 2]]
            bc = closest_on_tri(X, a, b, c)
            q = bc[:, :1] * a + bc[:, 1:2] * b + bc[:, 2:] * c
            d = np.linalg.norm(q - X, axis=1); better = ok & (d < best_d)
            best_d[better] = d[better]; best_t[better] = t[better]; best_b[better] = bc[better]
        return best_t, best_b, best_d

    def point(self, t, b):
        return np.einsum('nk,nkj->nj', b, self.P[self.tv[t]])
