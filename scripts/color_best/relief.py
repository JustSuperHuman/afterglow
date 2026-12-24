"""Surface relief shared by the best-of builds: smooth a displacement over the welded skin at a physical scale."""
import sys
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts/color_studio'), str(ROOT / 'scripts/color_best')]
import studio
B = ROOT / 'artifacts/color-best'
studio.W = B / 'versions'


def cotan(p, f):
    """Cotangent stiffness and lumped mass (m^2)."""
    n = len(p); I = []; J = []; V = []; M = np.zeros(n)
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u, v = p[f[:, b]] - p[f[:, a]], p[f[:, c]] - p[f[:, a]]
        area = np.linalg.norm(np.cross(u, v), axis=1); cot = np.clip((u * v).sum(1) / np.maximum(area, 1e-12), -.2, 20) / 2
        I += [f[:, b], f[:, c]]; J += [f[:, c], f[:, b]]; V += [cot, cot]; np.add.at(M, f[:, a], area / 6)
    A = sparse.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(n, n))
    return sparse.diags(np.asarray(A.sum(1)).ravel()) - A, np.maximum(M, 1e-10)


class Smoother:
    def __init__(self, p, f):
        self.L, self.M = cotan(p, f); self.lu = {}
    def __call__(self, x, sigma):
        """Two implicit diffusion steps: close to a gaussian of `sigma` metres along the skin."""
        if sigma not in self.lu: self.lu[sigma] = splu((sparse.diags(self.M) + self.L * (sigma * sigma / 4)).tocsc())
        y = x
        for _ in range(2): y = self.lu[sigma].solve(self.M[:, None] * y if y.ndim == 2 else self.M * y)
        return y


def shape(a, clip=None, frame=0, tag=None, who=None):
    """Neutral-space surface: the rest mesh plus the keys active in a captured pose."""
    p = a.P[a.first].copy()
    if clip:
        c = np.load(B / 'perform' / a.tag / a.who / f'{clip}.npz')
        for n, w in zip(c['shapes'], c['w'][frame]):
            if abs(w) > 1e-4: p += w * a.morph(str(n))[a.first]
    return p


if __name__ == '__main__':
    who, old, new = sys.argv[1:4]
    a, b = studio.Model(who, new), studio.Model(who, old, weld=False)
    b.first = a.first; s = Smoother(a.p, a.f); N = a.N[a.first]
    main = a.W[a.first].argmax(1); joint = a.J[a.first][np.arange(len(a.p)), main]
    for clip in (None, 'curl'):
        d = shape(b, clip) - shape(a, clip); hi = ((d - s(d, .03)) * N).sum(1) * 1000; lo = np.linalg.norm(s(d, .03), axis=1) * 1000
        print('==', who, old, '->', new, clip or 'rest')
        for j in range(len(a.joints)):
            q = joint == j
            if q.sum() > 150 and 'Hand' not in a.joints[j]: print(f'{a.joints[j]:28s} n{q.sum():6d} relief p95 {np.percentile(abs(hi[q]), 95):5.2f} max {abs(hi[q]).max():5.2f}   bulk p50 {np.median(lo[q]):5.2f} max {lo[q].max():5.1f} mm')
