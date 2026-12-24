"""Lay the skin on the muscles (anatomy.py) at the poses where the arm shapes are keyed, and express the result in those shapes.

    .cache/mocap/venv/Scripts/python.exe scripts/color_best/sculpt.py <who> <tag>      -> artifacts/color-anatomy/<who>-<tag>-sculpt.npz

`base` changes the rest shape (the arm itself: its taper and its muscles, in every pose); each arm key then takes what its own pose
still needs, so a hanging arm keeps the sculpt it has.
"""
import sys
from pathlib import Path
from posed import *
from anatomy import Side, tubes
from relief import Smoother
from scipy.spatial import cKDTree

SIDES = (('Left', 1), ('Right', -1))
# key -> the pose it is solved at. Order matters: every later one is solved on top of the earlier ones.
KEYS = [('Up35', 'raise35'), ('Up60', 'press60'), ('Up80', 'raise80')]
FAT = {'mr-color': 4.5, 'ms-color': 8.}


def ramp(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


class Sculpt:
    def __init__(self, who, tag):
        self.a = a = Posed(who, tag); q = a.p * 1000; ax = np.abs(q[:, 0]); y, z = q[:, 1], q[:, 2]; self.fat = FAT[who]
        arm = np.zeros(len(q)); 
        for j, n in enumerate(a.joints):
            if any(k in n for k in ('Arm', 'Upperarm', 'Forearm', 'Elbow', 'Hand')): arm += (a.W * (a.J == j)).sum(1)
        self.use = (ax < 660) & (y > 1040) & (y < 1575) & (a.prim <= 3) & ~((ax < 95) & (y > 1500)); self.ids = np.flatnonzero(self.use)
        # One vertex per place: the file splits them along texture seams, and a seam must not open.
        _, first, self.g = np.unique(a.p[self.ids].round(6), axis=0, return_index=True, return_inverse=True); self.g = self.g.ravel(); self.rep = self.ids[first]; self.count = np.bincount(self.g)
        lut = np.full(len(q), -1); lut[self.ids] = self.g; f = lut[a.f]; f = f[(f >= 0).all(1)]; self.f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        x, y, z = ax[self.rep], y[self.rep], z[self.rep]; back = ramp(-z, 10, 60)
        # How far the muscle model is trusted: all along the upper arm, over the shoulder and round the armpit, partly on the back, little on the chest.
        side = ramp(x, 95, 150) * ramp(y, 1200, 1300)
        self.full = ramp(x, 120, 185) * (1 - ramp(x, 500, 610)) * ramp(y, 1200, 1290)
        self.fine = np.maximum(self.full, np.maximum(.6 * back * ramp(x, 14, 40) * ramp(y, 1120, 1300), .7 * side * (1 - back))) * (1 - ramp(y, 1505, 1560) * (x < 150)) * (1 - ramp(x, 500, 610))
        collar = ramp(y, 1470, 1545) * (1 - ramp(x, 110, 185)); self.full *= 1 - collar; self.fine *= 1 - collar
        crease = np.exp(-((x - 492) / 30) ** 2) * ramp(z, -40, 0); self.full *= 1 - .6 * crease; self.fine *= 1 - .9 * crease
        q3 = np.stack([x, y, z], 1); pit = np.stack([(x - 205) / 78, (y - 1375) / 85, (z + 5) / 75], 1); self.pit = np.clip(1.6 * np.exp(-(pit ** 2).sum(1)) - .1, 0, 1)
        self.sm = Smoother(a.p[self.rep], self.f)
        self.sg = np.sign(q[self.rep, 0]); self.refs = {}; self.across = {}; self.was = {}; self.wide = back * (1 - ramp(x, 200, 260)); a.p0 = a.p.copy()

    def reference(self, pose):
        """The skin as it was in this pose, and how far (m) each point may move in and out before it would meet the skin across from it."""
        if pose not in self.refs:
            a = self.a; keep = a.p; a.p = a.p0; v = self.mean(a.skin(pose)[self.ids]); a.p = keep; n = normals(self.sm(v, .006), self.f); tree = cKDTree(v); room = []; self.across[pose] = []
            for s in (-1, 1):
                r = np.full(len(v), .045); live = np.ones(len(v), bool); wall = np.full(len(v), -1)
                for _ in range(10):                                    # shrink a ball that touches the skin here until nothing is inside it
                    i = np.flatnonzero(live); c = v[i] + s * n[i] * r[i, None]; d, k = tree.query(c, workers=8); q = v[k] - v[i]; h = 2 * s * (q * n[i]).sum(1); new = (q * q).sum(1) / np.maximum(h, 1e-9)
                    turn = ((v[i] - c) * (v[k] - c)).sum(1) / np.maximum(r[i] * np.linalg.norm(v[k] - c, axis=1), 1e-12)
                    go = (d < r[i] * .995) & (turn < .5) & (h > 0); r[i[go]] = new[go]; wall[i[go]] = k[go]; live[i[~go]] = False
                i = np.flatnonzero(wall >= 0); i = i[(n[i] * n[wall[i]]).sum(1) < -.2]; self.across[pose].append((s, i, wall[i]))
                room.append(np.clip(self.sm(np.minimum(r, .022) * .8, .010), 0, .016))
            self.refs[pose] = v, n, *room
        return self.refs[pose]

    def target(self, pose, extra, broad, fine, sides=SIDES, reach=(-15., 16.)):
        """Displacement (metres, posed space) that lays the skin of `pose` on the muscles."""
        a = self.a; ref, rn, inward, outward = self.reference(pose); v0 = self.mean(a.skin(pose, extra)[self.ids]); an = [(Side(a, pose, s), g) for s, g in sides]; raised = np.zeros(len(v0))
        for q, g in an: raised[self.sg == g] = ramp(q.elevation, -20, 25)
        pit = (self.pit * raised)[:, None]; v = v0 + pit * (self.sm(v0, .016) - v0)        # the pinched skin of the armpit is let go first

        def hold(v):                                                   # everything counts from the skin as it was, however many passes there are
            d = v - ref; h = (d * rn).sum(1); side = d - rn * h[:, None]; m = np.linalg.norm(side, axis=1); most = np.minimum(np.minimum(inward, outward), .008) + 1e-6
            h = np.where(h < 0, -inward * np.tanh(-h / np.maximum(inward, 1e-6)), outward * np.tanh(h / np.maximum(outward, 1e-6)))
            return ref + rn * h[:, None] + side * (most * np.tanh(m / most) / np.maximum(m, 1e-9))[:, None]
        for it in range(3):
            n = normals(self.sm(v, .007), self.f); d = np.zeros(len(v))
            for q, g in an:
                m = self.sg == g; d[m] = q.distance(v[m] * 1000, self.pit[m] * raised[m] * 55)[0]
            know = 1 - ramp(d, 18, 36); step = np.clip(d - self.fat, *reach) / 1000 * know      # far from any muscle the model has nothing to say
            low = self.sm(step, .030); high = step - low
            s = self.sm(self.full * broad * low + self.fine * fine * np.clip(high, -.007, .007) * (1 - .6 * pit[:, 0]), .0055)
            s = s + self.wide * (self.sm(s, .010) - s)                     # broad flat muscles: no strings
            v = v - n * s[:, None] * (.7, .4, .3)[it]; v = v + pit * .5 * (self.sm(v, .008) - v)
        return ref + self.settle(pose, self.sm(hold(v) - ref, .0035)) - v0

    def crossed(self, pose, v):
        """Points whose skin turned over, or met the skin across from it, in shape v of this pose."""
        ref, rn, *_ = self.reference(pose); bad = np.zeros(len(v), bool); f = self.f
        def turned(x): c = np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]); m = np.linalg.norm(c, axis=1); return ((c * normals(self.sm(x, .006), f)[f].mean(1)).sum(1) < .08 * m)
        if pose not in self.was: self.was[pose] = turned(ref)
        bad[f[turned(v) & ~self.was[pose]].ravel()] = True
        for s, i, k in self.across[pose]: was = ((ref[k] - ref[i]) * rn[i]).sum(1) * s; now = ((v[k] - v[i]) * rn[i]).sum(1) * s; bad[i[(was > 2e-4) & (now < .12 * was)]] = True
        return bad

    def settle(self, pose, d):
        """Give the change back, softly, wherever it would make the skin cross itself."""
        ref = self.reference(pose)[0]
        for turn in range(12):
            bad = self.crossed(pose, ref + d)
            if not bad.any(): break
            m = np.clip(self.sm(bad.astype(float), .009 + .001 * turn) * 4, 0, 1)[:, None]
            d = d + m * (self.sm(d, .016) * (1 if turn < 5 else .8) - d)                  # first evened out with what is round it, then less of it
        return self.sm(d, .0025)

    def mean(self, x): return np.stack([np.bincount(self.g, x[:, k], len(self.count)) for k in range(3)], 1) / self.count[:, None]

    def back(self, pose, d):
        A, _ = self.a.map(pose); return np.linalg.solve(A[self.ids], d[self.g][..., None])[..., 0]

    def solve(self, base=(.7, .7), up=(.85, .8), down=(.25, .4)):
        a = self.a; n = len(a.p); E = {}; full = lambda e: self.spread(e)
        e0 = self.back('bind', self.target('bind', {}, *base)); shape = {'base': full(e0)}
        a.p = a.p + shape['base']
        for turn in range(2):
            for key, pose in [('Down', 'curl0')] + KEYS:
                g = down if key == 'Down' else up; d = self.target(pose, E, *g)
                if key == 'Down':
                    if turn: continue
                    # A hanging arm keeps the look it had, with a little of the muscles: the rest shape's change is taken back, but for the elbow's.
                    d = d - self.mean(np.einsum('nij,nj->ni', a.map(pose)[0][self.ids], e0)) * (1 - ramp(np.abs(a.p0[self.rep, 0] * 1000), 330, 420))[:, None] * .8
                e = self.back(pose, d)
                for side, s in SIDES:
                    name = f'ArmPose{side}{key}'; w = a.w[a.poses.index(pose), a.names.index(name)]; half = ramp(s * a.p0[self.ids, 0] * 1000, -6, 6)[:, None]
                    E[name] = E.get(name, 0) + full(e * half / max(w, .5))
                print(key, 'weight', round(float(w), 2), 'moved mm p95', (np.percentile(np.linalg.norm(d, axis=1), 95) * 1000).round(1), 'max', (np.linalg.norm(d, axis=1).max() * 1000).round(1))
        # Poses between and beside the solved ones: whatever would still cross there is evened out through the shapes that are on in it.
        for pose in ('arnold60', 'front80', 'press40', 'arnold40', 'raise60', 'press25', 'press60', 'raise80', 'raise35'):
            ref = self.reference(pose)[0]; d = self.mean(a.skin(pose, E)[self.ids]) - ref; fix = self.settle(pose, d) - d
            if not self.crossed(pose, ref + d).any(): continue
            e = self.back(pose, fix)
            for side, s in SIDES:
                on = {k: a.w[a.poses.index(pose), a.names.index(k)] for k in E if side in k}; total = sum(w * w for w in on.values()); half = ramp(s * a.p0[self.ids, 0] * 1000, -6, 6)[:, None]
                for k, w in on.items():
                    if w > .02: E[k] = E[k] + full(e * half * w / max(total, .3))
        a.p = a.p0; shape.update(E); self.E = E; self.base = shape['base']; return shape

    def spread(self, e): out = np.zeros((len(self.a.p), 3)); out[self.ids] = e; return out

    def posed(self, pose, on=True):
        a = self.a
        if not on: return a.skin(pose)
        a.p = a.p0 + self.base; v = a.skin(pose, self.E); a.p = a.p0; return v


def flipped(sc, pose):
    """Faces turned over against their neighbours before and after, and the furthest (mm) the skin moved."""
    out = []; at = []
    for on in (False, True):
        v = sc.mean(sc.posed(pose, on)[sc.ids]); at.append(v); c = np.cross(v[sc.f[:, 1]] - v[sc.f[:, 0]], v[sc.f[:, 2]] - v[sc.f[:, 0]]); n = normals(sc.sm(v, .006), sc.f)[sc.f].mean(1); out.append(int(((c * n).sum(1) < 0).sum()))
    return *out, round(float(np.linalg.norm(at[1] - at[0], axis=1).max() * 1000), 1)


def sheet(sc, out, poses, yaws=(0, 180, 90, 45, 135), px=380, span=.86, joint=None):
    import cv2; from concurrent.futures import ThreadPoolExecutor; a = sc.a; r = []; red = []; pool = ThreadPoolExecutor(4)
    for s in poses:
        row = [[], []]
        for k, on in enumerate((False, True)):
            v = sc.posed(s, on); c = a.joint(s, 'LeftArm') * [.5, 1, 1] + [0, .02, 0] if joint is None else a.joint(s, joint)
            row[k] = list(pool.map(lambda y: view(v, a.f, c, span, y, px=px), yaws)); red.append(sum(int(((x[..., 2] > 180) & (x[..., 1] < 90)).sum()) for x in row[k]))
        r.append(np.hstack([x for p in zip(*row) for x in p]))
    cv2.imwrite(str(out), np.vstack(r)); print(Path(out).name, 'inside of the skin showing, pixels (before, after)', dict(zip(poses, zip(red[::2], red[1::2]))))


if __name__ == '__main__':
    import time; t = time.time(); who, tag = sys.argv[1:3]; sc = Sculpt(who, tag); print('setup', round(time.time() - t, 1)); sh = sc.solve(); print('solve', round(time.time() - t, 1))
    np.savez(OUT / f'{who}-{tag}-sculpt.npz', **{k: v.astype('f') for k, v in sh.items()})
    
    print('faces turned over (before, after), furthest move mm', {p: flipped(sc, p) for p in ('bind', 'raise35', 'press40', 'press60', 'raise80', 'arnold60', 'front80', 'curl0')})
    shots = [('s1.jpg', ('press60', 'raise80'), (0, 180, 90)), ('s2.jpg', ('raise35', 'curl0'), (0, 180, 90)), ('s3.jpg', ('press60', 'raise80'), (30, 60, 120))]
    sheet(sc, OUT / 's4.jpg', ('press60', 'raise80'), (-60, 0, 60, 180), 420, .30, 'RightForeArm'); sheet(sc, OUT / 's5.jpg', ('press60', 'raise80'), (0, 60, 110, 180), 420, .40, 'LeftArm')
    for n, p, y in shots: sheet(sc, OUT / n, p, y, px=420)
    print('sheets', round(time.time() - t, 1))
