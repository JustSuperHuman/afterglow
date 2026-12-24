"""Bones, tendons and muscles of the shoulder, arm and upper trunk, fitted to a Color dancer and posed with the rig.

Attachments are given in the bind pose (T pose, millimetres, left side) on the bone that carries them. A muscle is a set of
fibres: each a rope from origin to insertion, pulled straight, kept outside the bones it wraps, thinning into tendon at its ends
and thickening as it shortens (its volume stays). The surface the skin should lie on is the smooth union of all of them.
"""
import numpy as np, numba as nb
from posed import Posed, rot

N = 22                                                               # points on a fibre
# bone, x, y, z
S, E = np.array([189, 1471, -32.]), np.array([490, 1471, -32.])       # head of the humerus, elbow


def hum(along, lateral, front): return ('hum', S[0] + along, S[1] + lateral, S[2] + front)


# name: radius at the belly, (tendon share at origin, at insertion), belly position 0..1, groove (blend with neighbours, mm), fibres
#   a fibre: origin, insertion, via points (soft, 'which side of the bone it passes'), radius scale
MUSCLES = {
    'deltoid front': (17, (.05, .22), .45, 3, [
        (('clav', 118, 1489, 22), hum(128, 20, 6), [hum(6, 22, 42), hum(60, 26, 38)], .9), (('clav', 145, 1496, 14), hum(130, 23, 4), [hum(8, 34, 34), hum(65, 34, 28)], 1.)]),
    'deltoid middle': (18, (.04, .24), .46, 3, [
        (('scap', 176, 1503, -6), hum(134, 25, 2), [hum(10, 44, 18), hum(68, 42, 14)], 1.), (('scap', 190, 1505, -32), hum(136, 26, 0), [hum(12, 48, -2), hum(70, 45, -2)], 1.05)]),
    'deltoid rear': (17, (.06, .24), .45, 3, [
        (('scap', 172, 1500, -58), hum(134, 24, -4), [hum(10, 38, -30), hum(66, 38, -20)], 1.), (('scap', 140, 1487, -80), hum(130, 20, -8), [hum(4, 20, -46), hum(60, 26, -34)], .9)]),
    'biceps': (26, (.30, .20), .58, 3, [
        (('scap', 172, 1484, 4), hum(306, -8, 34), [hum(40, 4, 34), hum(140, -2, 54), hum(215, -4, 53)], 1.), (('scap', 158, 1470, 8), hum(306, -12, 34), [hum(40, -20, 30), hum(140, -32, 48), hum(215, -26, 48)], 1.)]),
    'brachialis': (21, (.04, .22), .5, 4, [(hum(130, 16, 12), hum(312, 2, 24), [hum(215, 26, 26)], 1.), (hum(150, -8, 12), hum(312, -4, 22), [hum(215, -18, 22)], .8)]),
    'coracobrachialis': (13, (.15, .10), .5, 3, [(('scap', 158, 1468, 10), hum(140, -16, 6), [hum(60, -34, 16)], 1.)]),
    'triceps long': (28, (.10, .32), .48, 3.5, [(('scap', 170, 1448, -40), hum(300, -4, -42), [hum(70, -46, -30), hum(150, -50, -36), hum(220, -34, -40)], 1.)]),
    'triceps lateral': (25, (.06, .34), .46, 3.5, [(hum(38, 14, -14), hum(300, 2, -42), [hum(95, 24, -40), hum(165, 20, -48), hum(230, 6, -46)], 1.)]),
    'triceps medial': (20, (.05, .16), .6, 4, [(hum(120, -10, -14), hum(296, -14, -34), [hum(230, -42, -18)], 1.), (hum(130, 4, -14), hum(296, 12, -34), [hum(235, 26, -22)], .8)]),
    'pectoral clavicle': (14, (.05, .20), .42, 3, [
        (('clav', 52, 1474, 62), hum(92, 8, 26), [('thorax', 110, 1445, 98)], 1.), (('clav', 88, 1482, 44), hum(96, 10, 26), [('thorax', 138, 1456, 78)], 1.)]),
    'pectoral sternum': (15, (.06, .20), .40, 5, [
        (('thorax', 12, 1440, 112), hum(84, 6, 26), [('thorax', 92, 1412, 134)], 1.), (('thorax', 11, 1395, 128), hum(76, 4, 26), [('thorax', 92, 1376, 144)], 1.05),
        (('thorax', 12, 1350, 136), hum(66, 2, 26), [('thorax', 92, 1344, 146)], 1.05), (('thorax', 24, 1310, 136), hum(58, 0, 26), [('thorax', 100, 1320, 138)], 1.),
        (('thorax', 62, 1288, 130), hum(52, -2, 26), [('thorax', 122, 1318, 120)], .9)]),
    'latissimus': (12, (.10, .16), .62, 5, [
        (('thorax', 14, 1322, -100), hum(74, -16, 12), [('scap', 105, 1330, -122), ('scap', 165, 1370, -90)], .8), (('thorax', 14, 1262, -96), hum(68, -18, 12), [('scap', 118, 1312, -112), ('scap', 172, 1366, -76)], 1.),
        (('lumbar', 16, 1190, -84), hum(62, -20, 12), [('thorax', 120, 1262, -92), ('scap', 178, 1360, -62)], 1.1), (('lumbar', 40, 1120, -76), hum(56, -20, 12), [('thorax', 138, 1230, -66), ('scap', 182, 1352, -48)], 1.15),
        (('lumbar', 104, 1070, -44), hum(50, -20, 12), [('thorax', 148, 1210, -38), ('scap', 184, 1342, -36)], 1.1), (('thorax', 136, 1160, -8), hum(46, -20, 12), [('thorax', 152, 1230, -14), ('scap', 184, 1335, -24)], .8)]),
    'teres major': (18, (.06, .14), .45, 3, [(('scap', 104, 1335, -112), hum(62, -16, 6), [('scap', 158, 1392, -84)], 1.)]),
    'teres minor': (11, (.08, .16), .45, 3, [(('scap', 128, 1385, -98), hum(16, 12, -30), [('scap', 166, 1432, -84)], 1.)]),
    'infraspinatus': (14, (.08, .20), .42, 4, [
        (('scap', 84, 1430, -108), hum(8, 20, -26), [('scap', 135, 1454, -100)], 1.), (('scap', 88, 1390, -112), hum(10, 17, -28), [('scap', 138, 1430, -100)], 1.), (('scap', 98, 1352, -114), hum(12, 14, -30), [('scap', 142, 1408, -98)], .9)]),
    'trapezius upper': (13, (.05, .12), .5, 5, [
        (('neck', 22, 1585, -48), ('scap', 176, 1503, -30), [('clav', 84, 1512, -46)], 1.), (('neck', 14, 1545, -72), ('scap', 160, 1500, -62), [('clav', 80, 1500, -72)], 1.)]),
    'trapezius middle': (9, (.10, .10), .5, 5, [(('thorax', 8, 1500, -88), ('scap', 142, 1490, -82), [('scap', 80, 1482, -104)], 1.), (('thorax', 7, 1455, -100), ('scap', 110, 1476, -96), [('scap', 62, 1458, -112)], 1.)]),
    'trapezius lower': (8, (.12, .14), .45, 5, [(('thorax', 7, 1400, -106), ('scap', 90, 1464, -100), [('thorax', 48, 1430, -118)], 1.), (('thorax', 7, 1330, -104), ('scap', 84, 1460, -102), [('thorax', 40, 1390, -118)], 1.), (('thorax', 7, 1265, -98), ('scap', 80, 1456, -103), [('thorax', 34, 1350, -116)], .8)]),
    'flexors': (25, (.12, .5), .26, 4, [(hum(288, -34, -2), ('fore', 720, 1440, -36), [('fore', 548, 1430, -20)], 1.), (hum(290, -24, 6), ('fore', 720, 1452, -22), [('fore', 552, 1442, 2)], .8)]),
    'extensors': (21, (.10, .5), .28, 4, [(hum(284, 28, -6), ('fore', 720, 1474, -46), [('fore', 556, 1482, -44)], 1.), (hum(300, 8, -30), ('fore', 640, 1452, -56), [('fore', 548, 1456, -58)], .7)]),
    'brachioradialis': (17, (.10, .45), .40, 4, [(hum(222, 26, 10), ('fore', 710, 1474, -8), [hum(286, 34, 24), ('fore', 552, 1484, 0)], 1.)]),
    'elbow': (15, (.0, .0), .5, 9, [(hum(292, -34, -4), hum(292, 28, -4), [hum(292, 0, -4)], 1.), (hum(270, -2, -22), ('fore', 560, 1462, -58), [hum(300, -2, -36)], .9)]),
    'serratus': (9, (.10, .30), .30, 2, [
        (('thorax', 116, 1318, 84), ('scap', 100, 1400, -92), [('thorax', 146, 1330, 34)], 1.), (('thorax', 124, 1284, 76), ('scap', 102, 1372, -96), [('thorax', 150, 1300, 26)], 1.),
        (('thorax', 130, 1250, 66), ('scap', 104, 1350, -100), [('thorax', 151, 1270, 18)], 1.), (('thorax', 134, 1217, 54), ('scap', 105, 1338, -104), [('thorax', 150, 1242, 10)], .95), (('thorax', 135, 1186, 42), ('scap', 105, 1334, -106), [('thorax', 147, 1214, 4)], .85)]),
}
# Bones the ropes slide over: (bone, a, b, radius) capsules; the rib cage is an ellipsoid in the thorax frame.
CAPSULES = [('hum', S + [0, 0, 0], S + [6, 0, 0], 25), ('hum', S, E, 11)]
SHEETS = {'latissimus', 'pectoral sternum', 'pectoral clavicle', 'infraspinatus', 'trapezius upper', 'trapezius middle', 'trapezius lower', 'deltoid front', 'deltoid middle', 'deltoid rear'}   # one sheet, not separate strings
RIBS = (np.array([0, 1265., 12]), np.array([131., 235, 103]))


@nb.njit(cache=True, fastmath=True)
def relax(P, R, fixed, ca, cb, cr, Rt, Tt, rc, ra, ribs, its):
    n = len(P)
    for it in range(its):
        Q = P.copy()
        for i in range(1, n - 1):
            if fixed[i] < 1: P[i] = Q[i] + (1 - fixed[i]) * .5 * ((Q[i - 1] + Q[i + 1]) * .5 - Q[i])
        for i in range(1, n - 1):
            for k in range(len(cr)):
                d = cb[k] - ca[k]; t = ((P[i] - ca[k]) * d).sum() / (d * d).sum(); t = min(1., max(0., t)); v = P[i] - ca[k] - t * d; L = np.sqrt((v * v).sum()); want = cr[k] + .8 * R[i]
                if L < want and L > 1e-6: P[i] += v / L * (want - L)
            if ribs:
                q = np.ascontiguousarray(Rt.T) @ (P[i] - Tt) - rc; s = np.sqrt(((q / (ra + .75 * R[i])) ** 2).sum())
                if s < 1 and s > 1e-6: P[i] = Rt @ (q / s + rc) + Tt
    return P


@nb.njit(cache=True, fastmath=True, parallel=True)
def field(X, P, R, fibre_of, blend, count, span, C, B):
    """Signed distance (mm) of X to the union: round cones along fibres, smooth within a muscle, a groove between muscles."""
    out = np.empty(len(X)); who = np.empty(len(X), np.int64)
    for v in nb.prange(len(X)):
        best = np.full(count, 1e9); least = 1e9; far = 12. + blend.max() + span[v]
        for f in range(len(P)):
            m = fibre_of[f]; dmin = 1e9
            low = np.sqrt((X[v, 0] - C[f, 0]) ** 2 + (X[v, 1] - C[f, 1]) ** 2 + (X[v, 2] - C[f, 2]) ** 2) - B[f]      # cannot be nearer than this
            if low > least + far or low > best[m] + 11.: continue
            for i in range(P.shape[1] - 1):
                ax, ay, az = P[f, i]; bx, by, bz = P[f, i + 1]; dx, dy, dz = bx - ax, by - ay, bz - az; px, py, pz = X[v, 0] - ax, X[v, 1] - ay, X[v, 2] - az
                t = (px * dx + py * dy + pz * dz) / (dx * dx + dy * dy + dz * dz + 1e-9); t = min(1., max(0., t))
                d = np.sqrt((px - t * dx) ** 2 + (py - t * dy) ** 2 + (pz - t * dz) ** 2) - (R[f, i] * (1 - t) + R[f, i + 1] * t)
                if d < dmin: dmin = d
            k = 11.; h = max(k - abs(best[m] - dmin), 0.) / k; best[m] = min(best[m], dmin) - h * h * k * .25 if best[m] < 1e8 else dmin; least = min(least, best[m])
        o = np.argsort(best); d = best[o[0]]; who[v] = o[0]
        for j in range(1, 4):
            k = blend[o[0]] + span[v]; h = max(k - abs(best[o[j]] - d), 0.) / k; d = min(best[o[j]], d) - h * h * k * .25
        out[v] = d
    return out, who


class Side:
    """The anatomy of one side in one pose of the rig."""
    def __init__(self, a, pose, side, flex=None):
        self.a, self.side = a, side; s = 1 if side == 'Left' else -1; self.mirror = np.array([s, 1, 1.]); i = a.poses.index(pose); m = a.mat[i]; J = lambda n: (m[a.idx[n], :3, :3], m[a.idx[n], :3, 3] * 1000)
        self.bones = {'thorax': J('Spine2'), 'lumbar': J('Spine'), 'neck': J('Neck'), 'clav': J(side + 'Shoulder'), 'hum': J(side + 'Arm'), 'fore': J(side + 'ForeArm')}
        up = lambda R: R  # noqa
        # How far the arm is above the bind pose's level, in the chest's frame; a third of it is the shoulder blade's.
        Rt, _ = self.bones['thorax']; d = Rt.T @ self.bones['hum'][0] @ np.array([s, 0, 0.]); self.elevation = np.degrees(np.arcsin(np.clip(d[1], -1, 1))); self.azimuth = np.degrees(np.arctan2(d[2], s * d[0]))
        turnup = np.clip(self.elevation / 3 + 3, -32, 32); protract = np.clip(self.azimuth * .22, -8, 22) * np.cos(np.radians(self.elevation))
        pivot = S * self.mirror; Rc, Tc = self.bones['clav']; Rs = Rt @ rot([0, 1, 0], -s * protract) @ rot([s * .45, 0, .9 * s], turnup if True else 0)
        centre = Rc @ pivot + Tc; self.bones['scap'] = (Rs, centre - Rs @ pivot); self.turnup = turnup
        self.build()

    def at(self, spec):
        R, T = self.bones[spec[0]]; return R @ (np.array(spec[1:], float) * self.mirror) + T

    def build(self):
        ca, cb, cr = [], [], []
        for bone, p, q, r in CAPSULES: ca.append(self.at((bone, *p))); cb.append(self.at((bone, *q))); cr.append(r)
        ca, cb, cr = np.array(ca), np.array(cb), np.array(cr, float); Rt, Tt = self.bones['thorax']; ident = {k: (np.eye(3), np.zeros(3)) for k in self.bones}
        P, R, of, blend, names, stretch = [], [], [], [], [], {}
        for m, (name, (radius, ends, belly, groove, fibres)) in enumerate(MUSCLES.items()):
            names.append(name); blend.append(groove); fan = []
            for o, ins, vias, scale in fibres:
                rest = self.length([o, *vias, ins], ident); knots = np.array([self.at(q) for q in (o, *vias, ins)]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(knots, axis=0), axis=1))]; t = np.linspace(0, 1, N)
                X = np.stack([np.interp(t * L[-1], L, knots[:, k]) for k in range(3)], 1); fixed = np.zeros(N); fixed[[0, -1]] = 1
                prof = self.profile(t, ends, belly) * radius * scale; hold = np.zeros(N)
                for q in L[1:-1] / L[-1]: hold = np.maximum(hold, .55 * np.exp(-((t - q) / .06) ** 2))
                fixed = np.maximum(fixed, hold); wraps = name not in ('biceps', 'coracobrachialis') ; caps = slice(0, 0) if name in ('elbow', 'flexors', 'extensors', 'brachioradialis') else slice(None) if name.startswith('deltoid') or name in ('pectoral clavicle', 'pectoral sternum', 'infraspinatus', 'teres minor') else slice(1, None)
                X = relax(X, prof, fixed, ca[caps], cb[caps], cr[caps], Rt, Tt, RIBS[0] * 1., RIBS[1] * 1., wraps and name not in ('brachialis', 'triceps long', 'triceps lateral', 'triceps medial', 'flexors', 'extensors', 'brachioradialis', 'elbow'), 40)
                now = np.linalg.norm(np.diff(X, axis=0), axis=1).sum(); k = np.clip((rest / now) ** .5, .84, 1.24); stretch.setdefault(name, []).append(now / rest)
                fan.append((X, prof * k))
            if name in SHEETS:                                       # fill between neighbouring fibres
                full = [fan[0]]
                for (x0, r0), (x1, r1) in zip(fan[:-1], fan[1:]): full += [(x0 * (1 - u) + x1 * u, r0 * (1 - u) + r1 * u) for u in (.25, .5, .75)] + [(x1, r1)]
                fan = full
            for X, q in fan: P.append(X); R.append(q); of.append(m)
        self.P, self.R, self.of, self.blend, self.names, self.stretch = np.array(P), np.array(R), np.array(of), np.array(blend, float), names, {k: round(float(np.mean(v)), 2) for k, v in stretch.items()}

    def length(self, specs, bones):
        q = np.array([np.array(x[1:], float) for x in specs]); return np.linalg.norm(np.diff(q, axis=0), axis=1).sum()

    @staticmethod
    def profile(t, ends, belly):
        """1 at the belly, 0.3 on the tendons."""
        a, b = ends; u = np.clip((t - a * .3) / max(belly - a * .3, .05), 0, 1); v = np.clip((1 - b * .35 - t) / max(1 - b * .35 - belly, .05), 0, 1); ease = lambda x: np.sin(np.pi / 2 * x) ** .9
        return .3 + .7 * ease(u) * ease(v)

    def distance(self, X, span=None):
        """span (mm, per point): how widely the skin bridges from muscle to muscle there, as the fascia of the armpit does."""
        C = self.P.mean(1); B = (np.linalg.norm(self.P - C[:, None], axis=2) + self.R).max(1)
        return field(X, self.P, self.R, self.of, self.blend, len(self.names), np.zeros(len(X)) if span is None else span, C, B)


def tubes(P, R, sides=14):
    """A mesh of the fibres, for looking at them."""
    V, F, M = [], [], []; base = 0
    for i, (p, r) in enumerate(zip(P, R)):
        t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); u = np.cross(t, [.3, .5, .81]); u /= np.linalg.norm(u, axis=1, keepdims=True); w = np.cross(t, u); a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        ring = p[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * w[:, None]); n = len(p); V.append(ring.reshape(-1, 3)); M += [i] * (n * sides)
        g = np.arange(n * sides).reshape(n, sides); q = np.roll(g, -1, 1); F.append(np.concatenate([np.stack([g[:-1], q[:-1], g[1:]], -1).reshape(-1, 3), np.stack([q[:-1], q[1:], g[1:]], -1).reshape(-1, 3)]) + base); base += n * sides
    return np.concatenate(V), np.concatenate(F), np.array(M)
