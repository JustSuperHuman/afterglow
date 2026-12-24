"""Numpy model of the dance runtime's skinning for the Color dancers' CC4 bodies: linear blend skinning, the
per-vertex dual-quaternion share (`_DQS`) and the CC4 helper joints, as src/cc4-deformation.ts and native
Cc4Deformation.cs solve them. Used to rebuild and review their shoulders offline (no Blender)."""
import numpy as np


def rot(axis, deg):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a); t = np.radians(deg); c, s = np.cos(t), np.sin(t)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def rot_between(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); s = np.linalg.norm(v); c = a @ b
    if s < 1e-9:
        if c > 0: return np.eye(3)
        p = np.cross(a, [1, 0, 0]); p = p if np.linalg.norm(p) > 1e-3 else np.cross(a, [0, 1, 0])
        return rot(p, 180)
    return rot(v / s, np.degrees(np.arctan2(s, c)))


def mat_quat(R):
    """rotation matrices (...,3,3) -> quaternions (...,4) wxyz, w>=0"""
    R = np.asarray(R); m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    q = np.empty(R.shape[:-2] + (4,))
    q[..., 0] = np.sqrt(np.maximum(0, 1 + m00 + m11 + m22)) / 2
    q[..., 1] = np.copysign(np.sqrt(np.maximum(0, 1 + m00 - m11 - m22)) / 2, R[..., 2, 1] - R[..., 1, 2])
    q[..., 2] = np.copysign(np.sqrt(np.maximum(0, 1 - m00 + m11 - m22)) / 2, R[..., 0, 2] - R[..., 2, 0])
    q[..., 3] = np.copysign(np.sqrt(np.maximum(0, 1 - m00 - m11 + m22)) / 2, R[..., 1, 0] - R[..., 0, 1])
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(q[..., :1] < 0, -q, q)


def quat_mat(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def qmul(a, b):
    w = a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)
    v = a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] + np.cross(a[..., 1:], b[..., 1:])
    return np.concatenate([w[..., None], v], -1)


def slerp(q0, q1, t):
    d = float(q0 @ q1)
    if d < 0: q1 = -q1; d = -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0); return q / np.linalg.norm(q)
    th = np.arccos(d); return (np.sin((1 - t) * th) * q0 + np.sin(t * th) * q1) / np.sin(th)


def twist_about(R, axis):
    """twist component of rotation R about unit axis, as a rotation matrix"""
    q = mat_quat(R); d = q[1:] @ axis; t = np.array([q[0], *(axis * d)]); n = np.linalg.norm(t)
    return np.eye(3) if n < 1e-8 else quat_mat(t / n)


SIDES = (('L', 'Left'), ('R', 'Right'))
IDENT = np.array([1., 0, 0, 0])


class Skeleton:
    def __init__(self, z):
        self.names = [str(n) for n in z['bone_names']]; self.idx = {n: i for i, n in enumerate(self.names)}
        self.parent = z['bone_parent']; self.head = z['bone_head'].astype(float); self.tail = z['bone_tail'].astype(float)
        self.rest = z['bone_rest'].astype(float)
        order = []; kids = {i: [] for i in range(len(self.names))}
        for i, p in enumerate(self.parent):
            if p >= 0: kids[p].append(i)
        stack = [i for i, p in enumerate(self.parent) if p < 0]
        while stack:
            i = stack.pop(); order.append(i); stack.extend(kids[i])
        self.order = order; self.kids = kids
        # share of the arm's roll taken by UpperarmTwist01 (shoulder end) and UpperarmTwist02; the runtimes read the
        # same pair from the rig's `afterglow_upperarm_twist` and default to (0, .5)
        self.upperarm_twist = tuple(float(v) for v in z['upperarm_twist']) if 'upperarm_twist' in getattr(z, 'files', z) else (0.0, 0.5)

    def h(self, n): return self.head[self.idx[n]]

    def arm_dir(self, c):
        d = self.h(f'CC_Base_{c}_Forearm') - self.h(f'CC_Base_{c}_Upperarm'); return d / np.linalg.norm(d)

    def fore_dir(self, c):
        d = self.h(f'CC_Base_{c}_Hand') - self.h(f'CC_Base_{c}_Forearm'); return d / np.linalg.norm(d)

    def pose(self, local, helpers=True):
        """local: {bone: 3x3 world-axis rotation applied about the bone head, after its parent}.
        Returns (nb,4,4) rest->posed transforms with the CC4 helper joints solved as the dance runtime does."""
        nb = len(self.names); G = np.zeros((nb, 4, 4))
        for i in self.order:
            p = self.parent[i]; Gp = G[p] if p >= 0 else np.eye(4)
            L = np.eye(4); R = local.get(self.names[i])
            if R is not None:
                L[:3, :3] = R; L[:3, 3] = self.head[i] - R @ self.head[i]
            G[i] = Gp @ L
        if not helpers: return G
        for c, _ in SIDES:
            n = lambda s: self.idx.get(f'CC_Base_{c}_{s}')
            pos = lambda i: G[i][:3, :3] @ self.head[i] + G[i][:3, 3]
            d = lambda i: G[i][:3, :3].copy()

            def setrot(i, Rnew):      # keep the helper's posed head, replace its rotation
                hp = pos(i); G[i] = np.eye(4); G[i][:3, :3] = Rnew; G[i][:3, 3] = hp - Rnew @ self.head[i]
            for helper, a, b in (('ElbowShareBone', 'Upperarm', 'Forearm'), ('KneeShareBone', 'Thigh', 'Calf'), ('ToeBaseShareBone', 'Foot', 'ToeBase')):
                if n(helper) is None: continue
                setrot(n(helper), quat_mat(slerp(mat_quat(d(n(a))), mat_quat(d(n(b))), .5)))
            fa, ha, ua, cl = n('Forearm'), n('Hand'), n('Upperarm'), n('Clavicle')
            rel = d(ha) @ d(fa).T; axis = pos(ha) - pos(fa); axis /= np.linalg.norm(axis); tw = mat_quat(twist_about(rel, axis))
            Rfa = d(fa)
            for k in (1, 2):
                i = n(f'ForearmTwist0{k}')
                if i is not None: setrot(i, quat_mat(slerp(IDENT, tw, k / 3)) @ Rfa)
            rel = d(ua) @ d(cl).T; axis = pos(fa) - pos(ua); axis /= np.linalg.norm(axis); T = twist_about(rel, axis); S = T.T @ rel
            Rcl = d(cl)
            for k in (1, 2):
                i = n(f'UpperarmTwist0{k}')
                if i is not None: setrot(i, quat_mat(slerp(IDENT, mat_quat(T), self.upperarm_twist[k - 1])) @ S @ Rcl)
        return G

    def arm_local(self, spec):
        """spec: {'L': {...}, 'R': {...}} or {'both': {...}} with
             dir   world direction of the upper arm for the LEFT side (x is mirrored for the right)
             roll  degrees about the arm axis (positive = internal rotation)
             elbow degrees of flexion (forearm folds toward `elbow_to`, default forward)
             clav  (elevate_deg, protract_deg)
        Returns the local dict for pose()."""
        local = {}
        for c, _ in SIDES:
            s = spec.get(c) or spec.get('both')
            if not s: continue
            sign = 1 if c == 'L' else -1
            mir = np.array([sign, 1, 1.])
            d0 = self.arm_dir(c); Rc = np.eye(3)
            ce, cp = s.get('clav', (0, 0))
            if ce or cp:
                Rc = rot([0, 0, 1], sign * cp) @ rot([0, 1, 0], -sign * ce)      # +ce lifts the shoulder tip, +cp brings it forward
                local[f'CC_Base_{c}_Clavicle'] = Rc
            dt = np.array(s['dir'], float) * mir; dt /= np.linalg.norm(dt)
            Rw = rot_between(d0, dt)
            if s.get('roll'): Rw = rot(dt, -sign * s['roll']) @ Rw
            local[f'CC_Base_{c}_Upperarm'] = Rc.T @ Rw
            if s.get('elbow'):
                to = np.array(s.get('elbow_to', (0, -1, 0)), float) * mir       # world direction the forearm folds toward (posed space)
                f0 = Rw @ self.fore_dir(c); axis = np.cross(f0, to)
                if np.linalg.norm(axis) < 1e-6: axis = np.cross(f0, [0, 0, 1])
                Rf_world = rot(axis, s['elbow'])                                # world rotation of the forearm after the arm's
                local[f'CC_Base_{c}_Forearm'] = Rw.T @ Rf_world @ Rw
        return local


def key_weights(elevations, elevation):
    """Weights of keyed arm correctives at an arm elevation (both relative to the bind pose, any unit), as the
    runtimes blend them (src/arm-pose-correctives.ts `keyWeights`): the bind pose is a key of its own at zero with no
    shape, neighbouring keys blend linearly, the outermost keys hold beyond their elevations."""
    out = np.zeros(len(elevations)); stops = sorted([(float(e), i) for i, e in enumerate(elevations)] + [(0.0, -1)])
    if elevation <= stops[0][0]: lo = hi = stops[0]
    elif elevation >= stops[-1][0]: lo = hi = stops[-1]
    else:
        k = next(j for j in range(1, len(stops)) if elevation <= stops[j][0]); lo, hi = stops[k - 1], stops[k]
    t = 0.0 if hi[0] == lo[0] else (elevation - lo[0]) / (hi[0] - lo[0])
    if lo[1] >= 0: out[lo[1]] += 1 - t
    if hi[1] >= 0: out[hi[1]] += t
    return out


def reach_weights(keys, direction, up, out, forward):
    """Weights of forward-reach correctives for an upper arm pointing along `direction`, as the runtimes blend them
    (src/arm-pose-correctives.ts `reachWeights`). `up`, `out` (sideways, away from the body on this arm's side) and
    `forward` are the chest's axes. `keys` are (azimuth, elevation) pairs in degrees on a grid: azimuth round from
    sideways to the front, elevation above the chest's level. Along the azimuth the keys blend linearly from none at
    sideways and hold past the last (an arm behind the chest's plane gets none); along the elevation they blend
    linearly between rows, and beyond the lowest and the highest row fade with the square of how level the arm is
    against that row, because an arm that hangs or points overhead has no azimuth to speak of."""
    d = np.asarray(direction, float); d = d / np.linalg.norm(d)
    azimuth = float(np.degrees(np.arctan2(d @ forward, d @ out))); elevation = float(np.degrees(np.arcsin(np.clip(d @ up, -1, 1))))
    A = sorted({float(k[0]) for k in keys}); E = sorted({float(k[1]) for k in keys}); wa = key_weights(A, azimuth); we = np.zeros(len(E))
    level = lambda e: np.cos(np.radians(e)) ** 2
    if elevation <= E[0]: we[0] = min(1.0, level(elevation) / max(level(E[0]), 1e-6))
    elif elevation >= E[-1]: we[-1] = min(1.0, level(elevation) / max(level(E[-1]), 1e-6))
    else:
        k = next(j for j in range(1, len(E)) if elevation <= E[j]); t = (elevation - E[k - 1]) / (E[k] - E[k - 1]); we[k - 1] = 1 - t; we[k] = t
    return np.array([wa[A.index(float(a))] * we[E.index(float(e))] for a, e in keys])


def top4(W, k=4):
    idx = np.argsort(-W, axis=1)[:, :k]; w = np.take_along_axis(W, idx, 1); w = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
    return idx, w


def skin(P, idx, w, G, dqs=None):
    """P (n,3); idx,w (n,k) bone indices and weights; G (nb,4,4). dqs: per-vertex blend to dual-quaternion skinning."""
    M = (w[:, :, None, None] * G[idx]).sum(1)
    lbs = np.einsum('nij,nj->ni', M[:, :3, :3], P) + M[:, :3, 3]
    if dqs is None or not np.any(dqs > 0): return lbs
    q = mat_quat(G[:, :3, :3]); t = G[:, :3, 3]
    qd = 0.5 * qmul(np.concatenate([np.zeros((len(t), 1)), t], 1), q)
    qr = q[idx]; qdd = qd[idx]
    sgn = np.where((qr * qr[:, :1]).sum(-1) < 0, -1.0, 1.0) * w
    br = (sgn[..., None] * qr).sum(1); bd = (sgn[..., None] * qdd).sum(1)
    n = np.linalg.norm(br, axis=1, keepdims=True); br /= n; bd /= n
    Rq = quat_mat(br); conj = br * np.array([1, -1, -1, -1.]); tq = 2 * qmul(bd, conj)[:, 1:]
    dq = np.einsum('nij,nj->ni', Rq, P) + tq
    return lbs + np.asarray(dqs)[:, None] * (dq - lbs)


def skin_maps(idx, w, G, dqs=None):
    """Per-vertex affine map (A, t) of the skin: posed = A @ rest + t. For dual quaternions the map is rigid."""
    M = (w[:, :, None, None] * G[idx]).sum(1); A = M[:, :3, :3].copy(); t = M[:, :3, 3].copy()
    if dqs is None or not np.any(dqs > 0): return A, t
    q = mat_quat(G[:, :3, :3]); tt = G[:, :3, 3]
    qd = 0.5 * qmul(np.concatenate([np.zeros((len(tt), 1)), tt], 1), q)
    qr = q[idx]; qdd = qd[idx]
    sgn = np.where((qr * qr[:, :1]).sum(-1) < 0, -1.0, 1.0) * w
    br = (sgn[..., None] * qr).sum(1); bd = (sgn[..., None] * qdd).sum(1)
    n = np.linalg.norm(br, axis=1, keepdims=True); br /= n; bd /= n
    Rq = quat_mat(br); tq = 2 * qmul(bd, br * np.array([1, -1, -1, -1.]))[:, 1:]
    k = np.asarray(dqs)
    return A + k[:, None, None] * (Rq - A), t + k[:, None] * (tq - t)


def tri_loops(loop_start, loop_total):
    """Loop indices (m,3) of the fan triangulation Body.F uses, and each triangle's polygon."""
    tris = []; polys = []
    for n in np.unique(loop_total):
        sel = np.where(loop_total == n)[0]; base = loop_start[sel]
        for k in range(1, n - 1):
            tris.append(np.stack([base, base + k, base + k + 1], 1)); polys.append(sel)
    return np.concatenate(tris), np.concatenate(polys)


class Body:
    def __init__(self, path, which='dense'):
        z = np.load(path, allow_pickle=True); self.z = z; self.which = which
        self.skel = Skeleton(z)
        self.P = z[which + '_co'].astype(float)
        ls, lt, lv = z[which + '_loop_start'], z[which + '_loop_total'], z[which + '_loop_vert']
        tris = []; pot = []
        for n in np.unique(lt):
            sel = np.where(lt == n)[0]; base = ls[sel]
            for k in range(1, n - 1):
                tris.append(np.stack([lv[base], lv[base + k], lv[base + k + 1]], 1)); pot.append(sel)
        self.F = np.concatenate(tris); self.poly_of_tri = np.concatenate(pot)
        self.poly_mat = z[which + '_poly_mat']; self.loop_start, self.loop_total, self.loop_vert = ls, lt, lv
        self.loop_uv = z[which + '_loop_uv']
        groups = [str(g) for g in z[which + '_groups']]; Wg = z[which + '_W'].astype(float)
        cols = [i for i, g in enumerate(groups) if g in self.skel.idx]
        self.Wb = np.zeros((len(self.P), len(self.skel.names)))
        self.Wb[:, [self.skel.idx[groups[i]] for i in cols]] = Wg[:, cols]
        self.Wb /= np.maximum(self.Wb.sum(1, keepdims=True), 1e-12)
        self.idx, self.w = top4(self.Wb)
        self.groups = groups; self.Wg = Wg

    def edges(self):
        e = np.concatenate([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]]); e.sort(1); return np.unique(e, axis=0)

    def bone_weight(self, pred):
        cols = [i for i, n in enumerate(self.skel.names) if pred(n)]; return self.Wb[:, cols].sum(1)

    def arm_weight(self, c):
        """Weight carried by the whole arm chain below the shoulder joint."""
        keys = ('Upperarm', 'Forearm', 'Elbow', 'Hand', 'Thumb', 'Index', 'Mid', 'Ring', 'Pinky')
        return self.bone_weight(lambda n: n.startswith(f'CC_Base_{c}_') and any(k in n for k in keys))


def vertex_normals(P, F):
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); N = np.zeros_like(P)
    for k in range(3): np.add.at(N, F[:, k], n)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)


def normal_offset(X, Y, A, F):
    """How a corrective changes each vertex normal, as an offset to the bind-pose normal.

    X is the plain skin at the pose the corrective was shaped for, Y the corrected skin there, A each vertex's skin map
    at that pose (skin_maps). The runtimes turn a vertex normal with the same map as its position, so the offset is the
    change of the true surface normal, carried back through that map. A shape key's own normals cannot say this: the
    offsets are solved through skin maps that differ from vertex to vertex in an armpit or a fold, and the bind pose
    plus those offsets is not a surface whose normals mean anything."""
    def back(V):
        n = np.linalg.solve(A, vertex_normals(V, F)[..., None])[..., 0]; return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    out = back(Y) - back(X); out[np.linalg.norm(out, axis=1) < 1e-4] = 0
    return out


# The review pose matrix. Directions are for the left arm in Blender world axes (x left, -y forward, z up).
def _e(deg, fwd=0.0):
    t = np.radians(deg); return (np.cos(t), -fwd, np.sin(t))


POSES = {
    'down':     {'both': dict(dir=_e(-78))},
    'apose':    {'both': dict(dir=_e(-29))},
    'tpose':    {'both': dict(dir=_e(0))},
    'up45':     {'both': dict(dir=_e(45), clav=(12, 0))},
    'overhead': {'both': dict(dir=_e(78), clav=(24, 0))},
    'forward':  {'both': dict(dir=(.2, -1, .05), clav=(0, 14))},
    'cross':    {'both': dict(dir=(-.45, -1, -.15), clav=(0, 22))},
    'back':     {'both': dict(dir=(.35, .8, -.5), clav=(0, -10))},
    'flex':     {'both': dict(dir=_e(8), elbow=115, elbow_to=(0, 0, 1), roll=-60, clav=(6, 0))},
    'hips':     {'both': dict(dir=(.75, .25, -.62), elbow=95, elbow_to=(-1, -.3, 0), roll=35)},
    'roll_in':  {'both': dict(dir=_e(-10), roll=70)},
    'roll_out': {'both': dict(dir=_e(-10), roll=-70)},
}
