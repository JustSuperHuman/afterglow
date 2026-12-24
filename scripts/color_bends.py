"""Deep-bend correctives of the Color dancers: where forearm meets biceps and calf meets hamstring.

Plain skinning lets the two sides of a deeply bent elbow or knee pass through each other. For each joint and a few
bend angles this module finds the shape in which they meet instead, as an offset in the bind pose that the runtimes
blend in by the joint's bend (src/arm-pose-correctives.ts, native ArmPoseCorrectives). Pure numpy: the export
(scripts/prepare-color-dancers.py) and offline review both call it.
"""
import numpy as np
import color_skin as cskin

# label, joint, bone before, bone after, the CC chain, the deepest key angles in degrees.
# The keys of a joint are found per dancer and side (see `keys`): how early the two sides meet depends on how much
# flesh there is. Ms. Color's calf reaches her hamstring by 40 degrees, Mr. Color's only past 85.
BENDS = (('Elbow', 'forearm', 'arm', 'hand', ('Upperarm', 'Forearm', 'Hand'), (80, 110, 130, 150)),
         ('Knee', 'leg', 'upleg', 'foot', ('Thigh', 'Calf', 'Foot'), (85, 115, 135, 155)))

smooth_step = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))


def hinge_of(label, sign):
    """The bind is the capture rig's T pose: an elbow folds forward about the vertical, a knee back about the side axis."""
    return np.array([0, 0, -1.0 * sign]) if label == 'Elbow' else np.array([1.0, 0, 0])


class Joint:
    """One side's elbow or knee: its bind-pose geometry and the pose at any bend."""

    def __init__(self, P, sk, idx, w, dq, faces, label, chain, c, sign):
        self.P, self.sk, self.idx, self.w, self.dq, self.faces, self.label, self.chain, self.c, self.sign = P, sk, idx, w, dq, faces, label, chain, c, sign
        a0, e0, h0 = (sk.h(f'CC_Base_{c}_{part}') for part in chain); self.e0 = e0; self.along = (e0 - a0) / np.linalg.norm(e0 - a0); self.hinge = hinge_of(label, sign)
        # At the deepest bends the two sides lie along each other to their far ends (wrist at the shoulder, heel at the
        # seat), so the fold reaches as far as the limb is long.
        parent, child = np.linalg.norm(e0 - a0), np.linalg.norm(h0 - e0); self.reach = reach = max(parent, child) + .04
        self.s = (P - e0) @ self.along                              # how far past the joint each vertex lies along the limb in the bind (negative: on the parent's side)
        self.near = (P[:, 0] * sign > 0) & (np.linalg.norm(P - e0, axis=1) < reach * 1.3) & (self.s > -parent - .08)
        self.parent_side = np.where(self.s < 0, 1.0, -1.0)
        # a hand or a foot is not flesh that gives: skin from just short of the wrist or ankle on takes no part, and
        # neither does the trunk beyond the parent's own joint
        self.soft = smooth_step((child - .02 - self.s) / .04) * smooth_step((self.s + parent + .06) / .04)
        f = faces[self.near[faces].all(1)]; e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); self.edges = np.unique(e, axis=0)
        self.degree = np.maximum(np.bincount(self.edges.ravel(), minlength=len(P)), 1)

    def even(self, x, rounds=4):
        """A per-vertex amount evened out over the limb's skin: the 5 mm cells the contact is found on would otherwise
        show as ripples along the edge of a deep contact."""
        e, n = self.edges, len(x)
        for _ in range(rounds): x = .5 * x + .5 * np.where(self.near, (np.bincount(e[:, 0], x[e[:, 1]], n) + np.bincount(e[:, 1], x[e[:, 0]], n)) / self.degree, x)
        return x

    def pose(self, angle):
        """Plain skin at a bend of `angle` degrees, and the frame of the fold: the joint, the direction into the fold
        (the bisector of the two bones), the hinge axis, and the normal of the bisecting plane (towards the parent)."""
        sk, c, chain = self.sk, self.c, self.chain
        G = sk.pose({f'CC_Base_{c}_{chain[1]}': cskin.rot(self.hinge, angle)}); X = cskin.skin(self.P, self.idx, self.w, G, self.dq)
        at = lambda nm: G[sk.idx[nm]][:3, :3] @ sk.h(nm) + G[sk.idx[nm]][:3, 3]
        A, E, H = (at(f'CC_Base_{c}_{part}') for part in chain); u = (A - E) / np.linalg.norm(A - E); f = (H - E) / np.linalg.norm(H - E)
        inward = (u + f) / np.linalg.norm(u + f); axis = np.cross(u, f); axis /= np.linalg.norm(axis); plane = np.cross(axis, inward); plane *= np.sign(u @ plane)
        return G, X, dict(E=E, inward=inward, axis=axis, plane=plane, u=u, f=f)

    def press(self, Y, frame, report=None):
        """How far each vertex must move along `plane` for the two sides to meet instead of overlap. Seen along the
        plane's normal each side is a height field over the fold; where the parent side's lies below the child side's
        they overlap, and they meet halfway. Skin that merely crosses the bisecting plane with nothing of the other side
        there is flesh with room to be, and stays. The whole limb gives with its pressed face: flanks beside the contact
        move with it, less the further into the limb they lie, so the pressed skin ends in a rounded edge and not in a
        lip."""
        E, inward, axis, plane = frame['E'], frame['inward'], frame['axis'], frame['plane']; reach, near, parent_side, n = self.reach, self.near, self.parent_side, len(Y)
        crease = smooth_step(np.abs(self.s) / .02)                  # 0 on the strip at the bottom of the fold, 1 on the two sides
        v = Y - E; z = v @ plane; px = v @ inward; py = v @ axis; N = cskin.vertex_normals(Y, self.faces) @ plane; far = np.linalg.norm(v, axis=1)
        region = near & (px > 0) & (far < reach); out = np.zeros(n)
        above = region & (parent_side > 0) & (N < -.4) & (self.soft > .5); below = region & (parent_side < 0) & (N > .4) & (self.soft > .05)   # skin that faces the other side
        if report is not None: report['depth'] = 0.0; report['cells'] = 0
        if not above.any() or not below.any(): return out
        cell = .005; shape = (int(reach / cell) + 2, int(2 * reach / cell) + 2); fx = px / cell; fy = (py + reach) / cell
        ix = np.floor(fx).astype(int); iy = np.floor(fy).astype(int); ok = (ix >= 0) & (ix < shape[0]) & (iy >= 0) & (iy < shape[1])
        top = np.full(shape, np.inf); np.minimum.at(top, (ix[above & ok], iy[above & ok]), z[above & ok])
        bottom = np.full(shape, -np.inf); np.maximum.at(bottom, (ix[below & ok], iy[below & ok]), z[below & ok])

        def around(field, combine, empty):                       # each cell with its eight neighbours
            padded = np.pad(field, 1, constant_values=empty)
            return combine([padded[i:i + field.shape[0], j:j + field.shape[1]] for i in range(3) for j in range(3)])
        top = np.where(np.isfinite(top), top, around(top, np.minimum.reduce, np.inf)); bottom = np.where(np.isfinite(bottom), bottom, around(bottom, np.maximum.reduce, -np.inf))   # a cell the mesh skipped takes its neighbours'
        # They meet halfway where both are flesh. Towards the wrist or ankle the child side gives less and less, and the
        # parent's flesh yields to it instead.
        firm = np.zeros(shape); count = np.zeros(shape); np.add.at(firm, (ix[below & ok], iy[below & ok]), 1 - self.soft[below & ok]); np.add.at(count, (ix[below & ok], iy[below & ok]), 1)
        firm = around(firm, sum, 0.0) / np.maximum(around(count, sum, 0.0), 1)
        with np.errstate(invalid='ignore'): overlap = top < bottom; meet = np.where(overlap, top + (bottom - top) * (.5 + .5 * firm), np.nan)
        if report is not None:
            depth = np.where(overlap, bottom - top, 0.0); k = np.unravel_index(depth.argmax(), shape)
            report.update(depth=float(depth.max()), cells=int(overlap.sum()), at=((k[0] + .5) * cell, (k[1] + .5) * cell - reach), top=float(top[k]), bottom=float(bottom[k]))
        up = np.where(overlap, meet - top, 0.0); down = np.where(overlap, bottom - meet, 0.0)
        for _ in range(8):                                        # carry the meeting height a few cells past the overlap
            known = np.isfinite(meet); total = around(np.where(known, meet, 0.0), sum, 0.0); count = around(known.astype(float), sum, 0.0)
            meet = np.where(known, meet, np.where(count > 0, total / np.maximum(count, 1), np.nan))
        meet = np.nan_to_num(meet)
        # Beside the contact a flank has nothing under it, and left alone it would hang past the pressed face as a
        # cliff: the push is carried sideways out of the contact, fading over a few centimetres, so the limb gives as a
        # whole and its pressed face ends in a round shoulder.
        for _ in range(12):                                        # only outside the contact: inside it the push is what the overlap asks, no more
            up = np.where(overlap, up, np.maximum(up, around(up, np.maximum.reduce, 0.0) * .84)); down = np.where(overlap, down, np.maximum(down, around(down, np.maximum.reduce, 0.0) * .84))
        for _ in range(2): up = around(up, sum, 0.0) / 9; down = around(down, sum, 0.0) / 9

        def sample(field):                                        # bilinear, at every vertex
            gx = np.clip(fx - .5, 0, shape[0] - 1.001); gy = np.clip(fy - .5, 0, shape[1] - 1.001); x0 = gx.astype(int); y0 = gy.astype(int); tx = gx - x0; ty = gy - y0
            return (field[x0, y0] * (1 - tx) + field[x0 + 1, y0] * tx) * (1 - ty) + (field[x0, y0 + 1] * (1 - tx) + field[x0 + 1, y0 + 1] * tx) * ty
        level = sample(meet); fade = np.clip((reach - far) / .03, 0, 1) * np.clip(px / .01 + 1, 0, 1) * near
        # The pressed face moves all the way; flesh behind it moves less the deeper it lies, and the limb's far side
        # (bone under skin, at the shin) hardly at all. The depth it fades over grows with the push, so that skin never
        # overtakes the skin behind it, which would roll the flank over into a lip.
        lift, drop = sample(up), sample(down)
        give = lambda amount, depth: amount * np.clip(1 - np.maximum(0, depth) / np.maximum(.05, 3 * amount), 0, 1) ** 2
        sides = np.where(parent_side > 0, give(lift, z - (level - lift)), -give(drop, (level + drop) - z))
        # The skin at the bottom of the fold is one skin and belongs to neither side. Plain skinning turns that strip
        # over (its calf edge ends up on the thigh's side and the reverse), which stands up as a ridge along the fold
        # once the two sides are pressed apart. Where the sides meet it is laid onto the meeting level instead: the
        # fold's bottom, with the pressed sides leaving it on either hand.
        inside = overlap.astype(float)
        for _ in range(2): inside = around(inside, np.maximum.reduce, 0.0)
        for _ in range(2): inside = around(inside, sum, 0.0) / 9
        return (crease * sides + (1 - crease) * (level - z) * np.clip(sample(inside) * 2, 0, 1)) * fade * self.soft

    def overlap(self, Y, frame):
        """How deep the two sides still pass through each other, in metres, and over how many 5 mm cells."""
        report = {}; self.press(Y, frame, report); return report['depth'], report['cells']

    def meet(self, angle):
        """Plain skin X and the shape Y in which the two sides meet, at a bend of `angle` degrees."""
        G, X, frame = self.pose(angle); push = self.even(self.press(X, frame)); Y = X + push[:, None] * frame['plane']
        Y = Y + self.even(self.press(Y, frame), 2)[:, None] * frame['plane']    # what the evening left of the overlap
        return G, X, Y, frame, push

    def offset(self, angle):
        """The bind-pose offset that skins to the meeting shape at `angle`, the offset to the bind-pose normals that
        goes with it, and how many vertices it presses how far."""
        G, X, Y, frame, push = self.meet(angle)
        A, _ = cskin.skin_maps(self.idx, self.w, G, self.dq); delta = np.linalg.solve(A, (Y - X)[..., None])[..., 0]; delta[np.linalg.norm(Y - X, axis=1) < 1e-5] = 0
        return delta, cskin.normal_offset(X, Y, A, self.faces), int((np.abs(push) > 1e-4).sum()), float(np.abs(push).max())


def joints(P, sk, idx, w, dq, faces):
    for label, joint, before, after, chain, angles in BENDS:
        for side, c, sign in (('Left', 'L', 1), ('Right', 'R', -1)):
            yield label, joint, before, after, angles, side, Joint(P, sk, idx, w, dq, faces, label, chain, c, sign)


def keys(j, nominal):
    """Key angles of one joint. The runtimes ramp the first key in from the straight limb, so it is the last angle at
    which the two sides do not yet touch and its shape is empty: nothing is pressed before there is something to
    press. The deepest keys are the nominal ones, with one more wherever two keys would lie over 30 degrees apart."""
    onset = 25
    for angle in range(nominal[0], 20, -5):
        G, X, frame = j.pose(angle)
        if j.overlap(X, frame)[0] < .003: onset = angle; break
    out = [onset] + [k for k in nominal if k > onset + 12]; k = 0
    while k + 1 < len(out):
        if out[k + 1] - out[k] > 30: out.insert(k + 1, int(round((out[k] + out[k + 1]) / 10) * 5))
        else: k += 1
    return out


def shapes(P, sk, idx, w, dq, faces, log=print):
    """Every deep-bend corrective of a body: {shape name: bind-pose offsets}, {shape name: offsets to the bind-pose
    normals}, and the runtimes' key list."""
    out, normals, entries = {}, {}, []
    for label, joint, before, after, nominal, side, j in joints(P, sk, idx, w, dq, faces):
        listed = []; angles = keys(j, nominal)
        for angle in angles:
            delta, turn, moved, most = j.offset(angle)
            if angle == angles[0]: delta[:] = 0; turn[:] = 0       # the onset: whatever the solve finds here is the crease itself, not contact
            name = f'Bend{side}{label}{angle}'; out[name] = delta; normals[name] = turn; listed.append({'shape': name, 'degrees': angle})
            log('CORRECTIVE %s %d vertices pressed where the two sides meet, most %.1f mm' % (name, moved, 1e3 * most))
        entries.append({'joint': side.lower() + joint, 'from': side.lower() + before, 'to': side.lower() + after, 'keys': listed})
    return out, normals, entries
