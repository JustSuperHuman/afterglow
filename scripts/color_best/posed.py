"""Posed skin of a Color dancer without a renderer: a cache of the welded body, its shapes and a set of poses, and a clay preview.

    .cache/mocap/venv/Scripts/python.exe scripts/color_best/posed.py <who> <tag>     builds artifacts/color-anatomy/<who>-<tag>.npz
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts/color_best'), str(ROOT / 'scripts/color_studio')]
import numpy as np, numba as nb
OUT = ROOT / 'artifacts/color-anatomy'
B = ROOT / 'artifacts/color-best'


def rot(axis, deg):
    a = np.asarray(axis, float); a /= np.linalg.norm(a); t = np.radians(deg); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def build(who, tag):
    import studio, motion
    from build import compat
    compat(); a = studio.Model(who, tag); prof = {k: v for k, v in a.profile.items() if k != 'Thumb'}
    kids = {i: [] for i in range(len(a.joints))}
    for i, p in enumerate(a.parents):
        if p >= 0: kids[p].append(i)
    def tree(j):
        out = [j]
        for k in kids[j]: out += tree(k)
        return out
    def turn(m, joint, R):                                            # rotate a joint's subtree about the joint, world axes
        m = m.copy(); j = a.idx[joint]; c = m[j, :3, :3] @ a.jp[j] + m[j, :3, 3]
        for k in tree(j): m[k, :3, :3] = R @ m[k, :3, :3]; m[k, :3, 3] = R @ (m[k, :3, 3] - c) + c
        return m
    clip = lambda n, i: np.load(B / 'perform' / tag / who / f'{n}.npz')['mat'][i].astype(float)
    bind = np.tile(np.eye(4), (len(a.joints), 1, 1)); poses = {'bind': bind}
    for n, i in (('press', 60), ('press', 40), ('press', 25), ('arnold', 60), ('arnold', 40), ('curl', 0), ('curl', 60), ('row', 60), ('squat', 60), ('twist', 0)): poses[f'{n}{i}'] = clip(n, i)
    # Straight up from the T pose, arms out in the scapular plane, collars by scapulohumeral rhythm; and an overhead reach.
    for name, el, collar, fwd, roll in (('raise35', 35, 12, 10, 30), ('raise60', 60, 22, 14, 55), ('raise80', 82, 30, 12, 80), ('front80', 80, 28, 60, 70)):
        m = bind
        for side, s in (('Left', 1), ('Right', -1)):
            x = np.array([s, 0, 0.])
            m = turn(m, side + 'Shoulder', rot([0, 0, s], collar))
            m = turn(m, side + 'Arm', rot([0, s * -1, 0], fwd) @ rot([0, 0, s], el) @ rot(x, -s * roll) @ rot([0, 0, s], collar).T)
        poses[name] = m
    names = list(poses); M = np.stack([poses[n] for n in names]); M = motion.helper_rotations(a, M, prof); w = np.stack([a.weights(m) for m in M])
    keep = np.abs(w).max(0) > 1e-4; keep |= np.array([('Shoulder' in n or 'ArmPose' in n) for n in a.names]); ks = np.flatnonzero(keep)
    d = a.morphs()[ks]
    np.savez(OUT / f'{who}-{tag}.npz', p=a.p, f=a.f, J=a.J[a.first], W=a.W[a.first], D=a.D[a.first], jp=a.jp, joints=np.array(a.joints), names=np.array(a.names)[ks], morphs=d.astype('f'), poses=np.array(names), mat=M, w=w[:, ks], prim=np.searchsorted(a.offsets, a.first, 'right') - 1)
    print(who, tag, len(a.p), 'vertices', len(ks), 'shapes', names)


class Posed:
    def __init__(self, who, tag):
        z = np.load(OUT / f'{who}-{tag}.npz'); self.who = who
        for k in z.files: setattr(self, k, z[k])
        self.p = self.p.astype(float); self.joints = self.joints.tolist(); self.names = self.names.tolist(); self.poses = self.poses.tolist(); self.idx = {n: i for i, n in enumerate(self.joints)}; self.maps = {}; self.keyed = {}

    def map(self, pose):
        import color_skin
        if pose not in self.maps: self.maps[pose] = color_skin.skin_maps(self.J, self.W, self.mat[self.poses.index(pose)], self.D)
        return self.maps[pose]

    def rest(self, pose, extra=None):
        i = self.poses.index(pose)
        if pose not in self.keyed: self.keyed[pose] = np.tensordot(self.w[i], self.morphs, 1).astype(float)
        v = self.p + self.keyed[pose]
        for k, e in (extra or {}).items(): v = v + self.w[i, self.names.index(k)] * e
        return v

    def skin(self, pose, extra=None):
        A, t = self.map(pose); return np.einsum('nij,nj->ni', A, self.rest(pose, extra)) + t

    def joint(self, pose, name):
        m = self.mat[self.poses.index(pose), self.idx[name]]; return m[:3, :3] @ self.jp[self.idx[name]] + m[:3, 3]


# James works on this PC: a few threads, below normal priority.
nb.set_num_threads(min(8, nb.config.NUMBA_NUM_THREADS))
try:
    import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
except Exception: pass


@nb.njit(cache=True, fastmath=True, nogil=True)
def gather(c, f, n):
    out = np.zeros((n, 3))
    for t in range(len(f)):
        for k in range(3):
            for a in range(3): out[f[t, k], a] += c[t, a]
    return out


def normals(p, f):
    c = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]); n = gather(c, f, len(p))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


@nb.njit(cache=True, fastmath=True, nogil=True)
def raster(x, y, z, c, f, h, w):
    im = np.zeros((h, w, 3), np.float32); zb = np.full((h, w), -1e9, np.float32)
    im[:] = np.array([.13, .17, .25], np.float32)
    for t in range(len(f)):
        i, j, k = f[t]; ax, ay, bx, by, cx, cy = x[i], y[i], x[j], y[j], x[k], y[k]; d = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(d) < 1e-9: continue
        inside = d > 0                                                 # facing away: the inside of the skin, in red
        x0, x1 = max(0, int(min(ax, bx, cx))), min(w - 1, int(max(ax, bx, cx)) + 1); y0, y1 = max(0, int(min(ay, by, cy))), min(h - 1, int(max(ay, by, cy)) + 1)
        for v in range(y0, y1 + 1):
            for u in range(x0, x1 + 1):
                l1 = ((u - ax) * (cy - ay) - (cx - ax) * (v - ay)) / d; l2 = ((bx - ax) * (v - ay) - (u - ax) * (by - ay)) / d; l0 = 1 - l1 - l2
                if l0 < -1e-4 or l1 < -1e-4 or l2 < -1e-4: continue
                q = l0 * z[i] + l1 * z[j] + l2 * z[k]
                if q > zb[v, u]:
                    zb[v, u] = q
                    for a in range(3): im[v, u, a] = l0 * c[i, a] + l1 * c[j, a] + l2 * c[k, a]
                    if inside: im[v, u, 0] = .8; im[v, u, 1] = .1; im[v, u, 2] = .1
    return im


def view(p, f, center, span, yaw, el=0, px=560, color=None, light=(-.55, .75, .5)):
    """Orthographic clay view. yaw 0 looks at the front (+z), 90 at the left side (+x)."""
    Y, E = np.radians(yaw), np.radians(el); fwd = np.array([np.sin(Y) * np.cos(E), np.sin(E), np.cos(Y) * np.cos(E)]); right = np.array([np.cos(Y), 0, -np.sin(Y)]); up = np.cross(fwd, right)
    s = px * 2 / span; q = p - center; n = normals(p, f); N = np.stack([n @ right, n @ up, n @ fwd], 1)
    key = np.array(light, float); key /= np.linalg.norm(key); fill = np.array([.8, .1, .45]); fill /= np.linalg.norm(fill)
    sh = .16 + .78 * np.clip(N @ key, 0, 1) + .22 * np.clip(N @ fill, 0, 1) + .10 * N[:, 1].clip(0)
    base = np.array([.86, .84, .82]) if color is None else color
    im = raster(px + (q @ right) * s, px - (q @ up) * s, q @ fwd, (sh[:, None] * base).astype(np.float32), f, 2 * px, 2 * px)
    im = np.clip(im, 0, 1.2) ** (1 / 1.35); return (np.clip(im.reshape(px, 2, px, 2, 3).mean((1, 3)), 0, 1) * 255).astype('u1')[..., ::-1]


if __name__ == '__main__': build(*sys.argv[1:3])
