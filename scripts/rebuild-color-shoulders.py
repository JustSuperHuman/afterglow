"""Rebuild a Color dancer's shoulders as the dance runtime's T-pose bind.

    python scripts/rebuild-color-shoulders.py --character mr-color|ms-color [--work artifacts/color-shoulders]

Both dancers were sculpted with their arms hanging and pressed to the body, on the CC4 reference body's mesh (Dan).
Binding that sculpt and swinging the arms up dragged chest and lat skin into a web, because the armpit, the inner arm
and the flank under it were never modelled: they were one fused crease. This script builds the missing anatomy once,
in the T pose the runtime binds in:

1. Skin that was visible in the sculpt is un-posed to the T pose with the exact inverse of the runtime skin, so the
   runtime returns it to the sculpt when the arm hangs.
2. Skin that was hidden (ray-cast visibility of the sculpt) takes the reference body's T-pose armpit: fitted as
   rigidly as possible at this body's local size, blended in over a band, weighted by how hidden the skin was.
3. The upper arm's cross-section is completed. The sculpt pressed its inner side flat; the radius about the arm's
   axis is carried over from clean visible skin, tapering off toward the armpit, and the contact's folded rim is
   slid until it lies evenly on the new surface.
4. An arms-down corrective (bind-space offsets) returns every rebuilt vertex to the original sculpt, so the hanging
   arm is the untouched sculpt and the rebuilt skin appears as the arm lifts away from the body.
5. Raised-arm correctives (RAISED): above the T pose, skinning alone carries lat, armpit and deltoid up as one lobe.
   At three measured stages of an overhead lift the shoulder's large forms are evened out and the bind's own relief
   laid back on top; the runtime blends them by the arm's elevation, as it does the arms-down corrective.
6. Forward-reach correctives (REACH): the same for an arm held in front of the chest, level and half lowered,
   blended by its azimuth and elevation; there the arm and the chest are also made to meet where they would cross.
Each set is solved on top of the ones the runtime already blends in at its poses (reach on the arms-down corrective,
raised on reach), so every key pose shows exactly the shape made for it.

Before any of that the sculpt itself may be adjusted (SETTINGS): a serrated back ironed, upper arms slimmed, and for
Mr. Color the trapezius and neck drawn in, the flanks brought in, and his proportions and corded thighs put right
(scripts/color_physique.py), so the hanging pose shows those too.

Reads <work>/dan.npz, <work>/<character>/body.npz and visibility.npy; writes <work>/<character>/rebuild.npz.
"""
import argparse, sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import color_skin as cskin
import color_recon as recon
import color_physique as phys
import color_bends

ROOT = Path(__file__).resolve().parents[1]
# Ms. Color's back needs no ironing, and her top's hems must stay crisp. Her upper arms are slimmed toward a round
# section (slim_arms). `twist` is the share of the arm's roll each of the two upper-arm twist joints takes, shoulder
# end first. The runtime's default (0, 0.5) leaves over half of the roll to the last fifth of the arm, which wrings
# the skin at the elbow into a diagonal crease; with CC4's weights (0.35, 1) turns the skin almost in proportion to
# its distance from the shoulder (a fifth of the roll on the deltoid, half at mid arm, all of it at the elbow).
# Mr. Color's trapezius climbed the neck as a ridged pyramid to the base of the skull and his lats stood three
# centimetres a side wider than the reference body's: no neck to see, and a long way for skin to stretch when an arm
# goes up. `neck_trap`/`neck_column` thin the trapezius slope and the neck (share of the distance from the neck's axis),
# `lat_inset` brings the flank in (metres).
# `reach`: the forward-reach correctives (REACH). Built and checked for Mr. Color; Ms. Color's top passes under her arm
# and her keys have not been looked at, so hers stay off until they have.
SETTINGS = {'mr-color': dict(thr=.5, back_iters=40, twist='0.35,1', slim_major=0, slim_minor=0, round=1.0, neck_trap=.28, neck_column=.08, lat_inset=.018, reach=True),
            'ms-color': dict(thr=.55, back_iters=0, twist='0.35,1', slim_major=.10, slim_minor=.03, round=.6, neck_trap=0, neck_column=0, lat_inset=0, reach=False)}


def reference_map(body, dan):
    """Vertex of the reference body for every vertex of this body. Identical meshes map one to one; a sub-mesh (Ms.
    Color's body ends at the neck) is matched through the UV coordinates both inherit from the reference."""
    if len(body.P) == len(dan.P) and np.array_equal(body.loop_vert, dan.loop_vert): return np.arange(len(body.P))
    loops = lambda b: (b.loop_vert, b.loop_uv.astype(np.float64), np.repeat(b.poly_mat, b.loop_total))
    dlv, duv, dlm = loops(dan); blv, buv, blm = loops(body)
    dist, hit = cKDTree(np.c_[duv, dlm * 10.0]).query(np.c_[buv, blm * 10.0])
    vmap = -np.ones(len(body.P), int); order = np.argsort(dist)[::-1]; vmap[blv[order]] = dlv[hit[order]]
    worst = np.zeros(len(body.P)); worst[blv[order]] = dist[order]
    assert (vmap >= 0).all() and len(np.unique(vmap)) == len(vmap), 'the reference map is not one to one'
    print('  reference map by UV: %d vertices, %d looser than 1e-4 (the open neck edge)' % (len(vmap), int((worst > 1e-4).sum())))
    return vmap


def arm_roll(b, dan, vmap):
    """Degrees each arm must turn about its own axis in the T pose for its elbow to hinge where the reference body's
    does: about the vertical, so the forearm folds straight forward. Captured motion is solved on a rig with exactly
    that hinge, and a clip turns a dancer's bones by the same amounts from the T pose; an arm whose anatomy sits
    turned in the bind is then bent off its hinge in every pose (Ms. Color's upper arms were sculpted turned 55
    degrees outward, Mr. Color's 10 to 15 inward). Measured on the skin itself: the same vertices of the lower
    upper arm on both bodies, each body's arm swung to the T pose, compared by where they lie about the arm."""
    out = {}
    for c, _ in cskin.SIDES:
        where = []
        for body, pick in ((b, slice(None)), (dan, vmap)):
            sk = body.skel; h = sk.h(f'CC_Base_{c}_Upperarm'); L = np.linalg.norm(sk.h(f'CC_Base_{c}_Forearm') - h)
            ax = np.array([1.0 if c == 'L' else -1.0, 0, 0]); R = cskin.rot_between(sk.arm_dir(c), ax)
            v = ((body.P - h) @ R.T)[pick]; t = (v @ ax) / L; rad = v - np.outer(v @ ax, ax)
            ahead = np.array([0, -1.0, 0]); where.append((t, np.arctan2(rad @ np.cross(ax, ahead), rad @ ahead), np.linalg.norm(rad, axis=1)))
        (_, ours, _), (t, theirs, r) = where
        sel = (b.arm_weight(c) > .95) & (dan.arm_weight(c)[vmap] > .95) & (t > .4) & (t < .95) & (r > .015)
        assert sel.sum() > 500, "too little upper-arm skin to measure the roll of the arm"
        out[c] = -float(np.degrees(np.angle(np.exp(1j * (ours[sel] - theirs[sel])).mean())))
    return out


def smoothstep(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def carry_roll(W, b, a):
    """Where the skin of the upper arm takes up the arm's roll. An upper arm that turns about its own length (a hand set
    on the hip turns it 70 degrees, a press 60 the other way) carries everything below the deltoid's insertion round
    with the bone: biceps, triceps and brachialis lie on the humerus. The turn is taken up above that, where muscle
    crosses from the trunk to the arm (deltoid, the chest and lat tendons), in about the upper half of the arm.
    CC4's weights spread it evenly from shoulder to elbow instead: at mid arm the skin had taken 57 percent of the
    roll and at four fifths of the way down 78 percent, so the muscle bellies were wrung into a spiral with a sharp
    twist left for the elbow. The two twist joints differ only in how much of the roll they take (`twist`), so the
    weight they share is simply handed from the shoulder-side joint to the elbow-side one between `roll_from` and
    `roll_to` of the way down the arm; nothing else about the skin changes."""
    if a.roll_to <= a.roll_from: return W
    W = W.copy(); P = b.P; taken = []
    for c in 'LR':
        i1, i2 = b.skel.idx[f'CC_Base_{c}_UpperarmTwist01'], b.skel.idx[f'CC_Base_{c}_UpperarmTwist02']
        h, e = b.skel.h(f'CC_Base_{c}_Upperarm'), b.skel.h(f'CC_Base_{c}_Forearm'); t = ((P - h) @ (e - h)) / ((e - h) @ (e - h))
        both = W[:, i1] + W[:, i2]; lower = smoothstep((t - a.roll_from) / (a.roll_to - a.roll_from)); mid = (both > .9) & (np.abs(t - .5) < .05)
        shares = [float(v) for v in a.twist.split(',')]; before = (W[mid, i1] * shares[0] + W[mid, i2] * shares[1]).mean()
        W[:, i2] = both * lower; W[:, i1] = both * (1 - lower)
        taken.append((before, (W[mid, i1] * shares[0] + W[mid, i2] * shares[1]).mean()))
    print('  roll of the upper arm taken up between %.0f and %.0f percent of the way down: skin at mid arm turns with %.0f percent of it (was %.0f)' % (
        100 * a.roll_from, 100 * a.roll_to, 100 * np.mean([t[1] for t in taken]), 100 * np.mean([t[0] for t in taken])))
    return W


def dq_field(W, skel, lap, gain, elbow=.6, arm=.9):
    """Per-vertex share of dual-quaternion skinning: the shoulder girdle, and a larger share around the elbow, where
    a deep bend otherwise thins the arm by a sixth; none on forearms, hands and head."""
    col = lambda keys: W[:, [i for i, nm in enumerate(skel.names) if any(k in nm for k in keys)]].sum(1)
    m = np.clip(1.5 * col(('Clavicle', 'Upperarm', 'Spine02', 'RibsTwist', 'Breast')), 0, 1)
    m *= 1 - np.clip(2 * col(('Forearm', 'Hand', 'Head', 'Elbow', 'Thumb', 'Index', 'Mid', 'Ring', 'Pinky', 'Facial', 'Jaw')), 0, 1)
    e = np.clip(4 * col(('ElbowShare',)), 0, 1)
    # Skin only the upper arm's own joints carry is blended between its two twist joints: linear skinning shrinks it
    # toward the bone when the arm rolls (a sixth of its section at a strong roll), dual quaternions do not. Skin the
    # torso shares keeps the lower girdle value, where full dual quaternions would balloon a raised shoulder.
    own = smoothstep((col(('UpperarmTwist', 'ElbowShare')) - .9) / .1)
    for _ in range(6): m = lap.smooth(m, .5); e = lap.smooth(e, .5); own = lap.smooth(own, .5)
    return np.maximum.reduce([gain * np.clip(m, 0, 1), elbow * np.clip(e, 0, 1), arm * np.clip(own, 0, 1)])


def clean_back(b, lap, a, donor=None):
    """The sculpt with a sound back. Mr. Color's October 7 sculpt draws the shoulder-blade and lat borders as thin
    saw-toothed fins that stand a centimetre or two off the back; in a dance they catch the light as flaps. His later
    model (October 12-15) corrected the lats and a rear spur on the same vertices, but also changed the arms. With a
    donor, the torso takes the donor's surface and skin the arm owns keeps this sculpt's. What fine saw-tooth relief
    is left on the back of the torso is then ironed: only relief finer than muscle has."""
    P = b.P; col = lambda keys: b.Wb[:, [i for i, nm in enumerate(b.skel.names) if any(k in nm for k in keys)]].sum(1)
    if donor is not None:
        assert donor.shape == P.shape, 'the torso donor is not the same mesh'
        keep = smoothstep((col(('Upperarm', 'Forearm', 'Elbow', 'Hand', 'Thumb', 'Index', 'Mid', 'Ring', 'Pinky')) - .05) / .45)
        moved = np.linalg.norm(donor - P, axis=1); P = P + (1 - keep)[:, None] * (donor - P)
        print('  torso from the donor: %d vertices moved more than 0.5 mm, most %.1f mm; arm skin kept on %d the donor had changed' % (
            int(((1 - keep) * moved > 5e-4).sum()), 1e3 * ((1 - keep) * moved).max(), int((keep * moved > 5e-4).sum())))
    N = cskin.vertex_normals(P, b.F)
    region = smoothstep((col(('Spine0', 'Waist', 'Clavicle', 'UpperarmTwist01', 'RibsTwist', 'NeckTwist01')) - .6) / .3) * smoothstep((N[:, 1] - .1) / .3)
    S = P.copy()
    for _ in range(a.back_iters or 0):
        for lam in (.5, -.53): S = S + lam * (lap.Avg @ S - S)
    w = np.clip((np.linalg.norm(S - P, axis=1) - a.back_lo) / (a.back_hi - a.back_lo), 0, 1) * region
    for _ in range(3): w = np.maximum(w, lap.Avg @ w)
    for _ in range(6): w = .5 * w + .5 * (lap.Avg @ w)
    w = np.clip(w * 1.3, 0, 1) * (region > 0)
    C = P + w[:, None] * (S - P); moved = np.linalg.norm(C - P, axis=1)
    print('  back relief ironed on %d vertices, median %.2f mm, most %.2f mm' % (int((w > .5).sum()), 1e3 * np.median(moved[w > .5]) if (w > .5).any() else 0, 1e3 * moved.max()))
    return C


def slim_arms(P, b, a):
    """The sculpt with slimmer, rounder upper arms. Ms. Color's upper arm is an oval in section (about 10 x 12 cm, deeper
    front to back), which reads bulky whenever the arm turns its broad side to the camera. Skin the arm owns is drawn
    toward the section's centre line, more along the long axis than the short one, fading out at shoulder and elbow."""
    if not (a.slim_major or a.slim_minor): return P
    P = P.copy()
    for c in 'LR':
        own = smoothstep((b.arm_weight(c) - .3) / .6)
        h = b.skel.h(f'CC_Base_{c}_Upperarm'); e = b.skel.h(f'CC_Base_{c}_Forearm'); L = np.linalg.norm(e - h); ax = (e - h) / L
        v = P - h; t = (v @ ax) / L; rad = v - np.outer(v @ ax, ax)
        near = (own > .9) & (np.linalg.norm(rad, axis=1) < .12)
        sel = near & (t > .3) & (t < .8)
        A = np.c_[np.ones(sel.sum()), t[sel]]; coef = np.linalg.lstsq(A, rad[sel], rcond=None)[0]     # centre line c0 + c1 t
        q = rad - (coef[0] + np.outer(t, coef[1]))
        # the section's long axis turns along the arm (near the armpit it is not where it is at mid arm): take it per
        # station and interpolate
        ts = np.arange(.25, .86, .1); axes = []
        for k, tk in enumerate(ts):
            m = near & (np.abs(t - tk) < .07)
            vec = np.linalg.eigh(np.cov(q[m].T))[1][:, 2]; vec -= ax * (vec @ ax); vec /= np.linalg.norm(vec)
            axes.append(vec if not axes or vec @ axes[-1] > 0 else -vec)
        axes = np.array(axes); major = np.stack([np.interp(t, ts, axes[:, k]) for k in range(3)], 1)
        major -= np.outer(major @ ax, ax); major /= np.linalg.norm(major, axis=1, keepdims=True); minor = np.cross(ax, major)
        s = own * smoothstep((t - .04) / .24) * (1 - smoothstep((t - .8) / .2))
        qa = (q * major).sum(1); qb = (q * minor).sum(1)
        move = -s[:, None] * (a.slim_major * qa[:, None] * major + a.slim_minor * qb[:, None] * minor)
        mid = near & (np.abs(t - .55) < .07); before = (283 * qb[mid].std(), 283 * qa[mid].std())
        P += move
        print('  %s upper arm slimmed: mid-arm section %.1f x %.1f cm -> %.1f x %.1f cm, most %.1f mm' % (
            c, before[0], before[1], before[0] * (1 - a.slim_minor), before[1] * (1 - a.slim_major), 1e3 * np.linalg.norm(move, axis=1).max()))
    return P


def slim_neck(P, b, lap, a):
    """The sculpt with a neck. Skin is drawn toward the neck's own axis: most where the trapezius climbs the neck,
    the neck column's share above that, nothing at the collarbones, the shoulders, the head and the jaw. The serrated
    crest the trapezius was sculpted with is then ironed like the back's relief."""
    if not (a.neck_trap or a.neck_column): return P
    col = lambda keys: b.Wb[:, [i for i, nm in enumerate(b.skel.names) if any(k in nm for k in keys)]].sum(1)
    nk = b.skel.h('CC_Base_NeckTwist01')[2]; head = col(('Head', 'Facial', 'Jaw', 'Eye', 'Teeth', 'Tongue')); arm = b.arm_weight('L') + b.arm_weight('R')

    def centre(z):                                                          # middle of the neck's section at a height
        m = (np.abs(P[:, 2] - z) < .006) & (np.abs(P[:, 0]) < .10) & (head < .3); return np.array([0, .5 * (P[m, 1].min() + P[m, 1].max()), z])
    c0 = centre(nk - .035); c1 = centre(nk + .045); ax = (c1 - c0) / np.linalg.norm(c1 - c0)
    v = P - c0; t = v @ ax; rad = v - np.outer(t, ax); rho = np.linalg.norm(rad, axis=1); h = c0[2] + t * ax[2] - nk
    k = np.where(h < .02, a.neck_trap * smoothstep((h + .065) / .085), a.neck_trap + (a.neck_column - a.neck_trap) * smoothstep((h - .02) / .035))
    s = k * (1 - smoothstep((rho - .085) / .09)) * (1 - smoothstep((head - .25) / .5)) * (1 - smoothstep((arm - .05) / .3))
    for _ in range(8): s = lap.smooth(s, .5)
    Q = P - s[:, None] * rad
    region = smoothstep((s - .02) / .06); S = Q.copy()
    for _ in range(30):
        for lam in (.5, -.53): S = S + lam * (lap.Avg @ S - S)
    w = np.clip((np.linalg.norm(S - Q, axis=1) - .0004) / .0011, 0, 1) * region
    for _ in range(3): w = np.maximum(w, lap.Avg @ w)
    for _ in range(6): w = .5 * w + .5 * (lap.Avg @ w)
    w = np.clip(w * 1.3, 0, 1) * (region > 0); out = Q + w[:, None] * (S - Q)
    side = lambda X, z: np.abs(X[(np.abs(X[:, 2] - z) < .004) & (head < .3) & (arm < .05), 0]).max()
    print('  neck: %d vertices drawn in, most %.1f mm; half-width %.1f -> %.1f cm at the neck joint, %.1f -> %.1f cm five centimetres up; crest ironed on %d' % (
        int((np.linalg.norm(Q - P, axis=1) > 1e-3).sum()), 1e3 * np.linalg.norm(Q - P, axis=1).max(), 1e2 * side(P, nk), 1e2 * side(out, nk), 1e2 * side(P, nk + .05), 1e2 * side(out, nk + .05), int((w > .5).sum())))
    return out


def trim_lats(P, b, lap, a):
    """The sculpt with its flanks brought in between waist and armpit: the skin beside and behind the ribs, not the
    chest, the spine or anything an arm owns."""
    if not a.lat_inset: return P
    zs = b.skel.h('CC_Base_L_Upperarm')[2]; arm = b.arm_weight('L') + b.arm_weight('R'); dz = P[:, 2] - zs
    d = a.lat_inset * smoothstep((dz + .36) / .14) * (1 - smoothstep((dz + .12) / .08)) * smoothstep((np.abs(P[:, 0]) - .10) / .08) * (1 - smoothstep((arm - .1) / .5))
    for _ in range(10): d = lap.smooth(d, .5)
    Q = P.copy(); Q[:, 0] -= np.sign(P[:, 0]) * d
    wide = lambda X: max(np.abs(X[(np.abs(dz + k) < .006) & (arm < .15), 0]).max() for k in (.14, .18, .22))
    print('  lats: %d vertices brought in, most %.1f mm; widest half-width under the armpit %.1f -> %.1f cm' % (int((d > 1e-3).sum()), 1e3 * d.max(), 1e2 * wide(P), 1e2 * wide(Q)))
    return Q


def fit_structure(U, DT, F, lap, fill, trust, a, round_arm):
    """The reference structure DT fitted into the un-posed sculpt U over the hidden skin and a band around it.
    Returns (bind positions, mask of vertices that may differ from U, ring distance from the hidden skin)."""
    n = len(U); band = a.band
    depth = np.full(n, 99, int); cur = fill.copy(); depth[fill] = 0
    for k in range(1, band + 3):
        nxt = (lap.A @ cur.astype(float) > 0) & ~cur; depth[nxt] = k; cur = cur | nxt
    domain = depth <= band + 2; free = depth <= band                       # the outer two rings stay fixed
    dom = np.where(domain)[0]; g2l = -np.ones(n, int); g2l[dom] = np.arange(len(dom))
    fi = np.where(free[dom])[0]; bi = np.where(~free[dom])[0]
    Fl = g2l[F[np.all(domain[F], axis=1)]]; Pd = DT[dom]
    I = []; J = []; V = []
    for i0, i1, i2 in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):                    # cotangent weights on the reference
        u = Pd[Fl[:, i0]] - Pd[Fl[:, i2]]; v = Pd[Fl[:, i1]] - Pd[Fl[:, i2]]
        cot = np.clip((u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-12), .05, 10) * .5
        I += [Fl[:, i0], Fl[:, i1]]; J += [Fl[:, i1], Fl[:, i0]]; V += [cot, cot]
    Wm = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(len(dom), len(dom))); Wm.sum_duplicates()
    coo = Wm.tocoo(); ei, ej, ew = coo.row, coo.col, coo.data; wsum = np.asarray(Wm.sum(1)).ravel()
    Lm = (sp.diags(wsum) - Wm).tocsr(); A = sp.diags(1 / np.maximum(wsum, 1e-12)) @ Wm
    dl = depth[dom].astype(float); tr = trust[dom]

    def edge_len(P):
        l = np.linalg.norm(P[dom][ei] - P[dom][ej], axis=1); acc = np.zeros(len(dom)); np.add.at(acc, ei, l)
        return acc / np.maximum(np.bincount(ei, minlength=len(dom)), 1)
    # local size of this body against the reference, measured on visible skin, harmonic across the hidden skin
    s = np.clip(edge_len(U) / np.maximum(edge_len(DT), 1e-9), .6, 2.2)
    ki = np.where(dl > 0)[0]; ui = np.where(dl <= 0)[0]
    s[ui] = spla.factorized(Lm[ui][:, ui].tocsc())(-(Lm[ui][:, ki] @ s[ki]))
    for _ in range(30): s = .5 * s + .5 * (A @ s)
    # attraction to the un-posed sculpt: none on hidden skin, growing outward, and only as far as the skin was visible
    c = np.where(dl > 0, a.data * (dl / band) ** 2, 0.0) * wsum * tr ** 2
    solve = spla.factorized((Lm + sp.diags(c))[fi][:, fi].tocsc())
    d0 = U[dom] - Pd
    d0[ui] = np.stack([spla.factorized(Lm[ui][:, ui].tocsc())(-(Lm[ui][:, ki] @ d0[ki, k])) for k in range(3)], 1)
    X = Pd + d0; dij = Pd[ei] - Pd[ej]
    for it in range(a.iters):                                               # as rigid as possible, at the local size
        xij = X[ei] - X[ej]
        C = np.zeros((len(dom), 3, 3)); np.add.at(C, ei, ew[:, None, None] * dij[:, :, None] * xij[:, None, :])
        Uu, _, Vt = np.linalg.svd(C); R = np.einsum('nij,njk->nik', Uu, Vt).transpose(0, 2, 1)
        flip = np.linalg.det(R) < 0
        if flip.any():
            Uu[flip, :, 2] *= -1; R[flip] = np.einsum('nij,njk->nik', Uu[flip], Vt[flip]).transpose(0, 2, 1)
        sR = s[:, None, None] * R
        rhs = np.zeros((len(dom), 3)); np.add.at(rhs, ei, .5 * ew[:, None] * np.einsum('nij,nj->ni', sR[ei] + sR[ej], dij))
        rhs += c[:, None] * U[dom]
        Xn = X.copy(); Xn[fi] = np.stack([solve(rhs[fi, k] - (Lm[fi][:, bi] @ X[bi, k])) for k in range(3)], 1)
        step = np.abs(Xn - X).max(); X = Xn
        if step < 2e-5: break
    print('  structure fit: %d free of %d vertices, local size %.2f (%.2f..%.2f), %d iterations, last step %.3f mm' % (
        len(fi), len(dom), np.median(s[ui]), s[ui].min(), s[ui].max(), it + 1, 1e3 * step))
    # blend: fitted structure on hidden skin, sculpt outside, smooth across the band; half-hidden skin leans on the fit
    beta = np.maximum(smoothstep(1 - dl / band), (1 - tr) * np.clip((band + 1 - dl) / 2, 0, 1))
    for _ in range(4): beta = .5 * beta + .5 * np.maximum(beta, A @ beta)
    beta = np.clip(beta, 0, 1); beta[dl > band] = 0
    Xr = round_arm(X, dom, dl, Lm, tr)
    out = U.copy(); out[dom] = U[dom] + beta[:, None] * (X - U[dom]) + (Xr - X)
    # Taubin fairing of everything rebuilt: no creases, no shrinkage
    w = np.zeros(n); w[dom] = np.sqrt(np.maximum(beta, np.clip(np.linalg.norm(Xr - X, axis=1) / .003, 0, 1)))
    for _ in range(a.fair):
        for lam in (.5, -.53): out = out + lam * w[:, None] * (lap.Avg @ out - out)
    # what un-posing leaves of the contact line: skin folded back on itself is relaxed until it lies open
    for rnd in range(3):
        fn = np.cross(out[F[:, 1]] - out[F[:, 0]], out[F[:, 2]] - out[F[:, 0]]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
        vn = cskin.vertex_normals(out, F); dev = np.ones(n)
        for k in range(3): np.minimum.at(dev, F[:, k], (fn * vn[F[:, k]]).sum(1))
        bad = (dev < .35) & domain
        if not bad.any(): break
        w = bad.astype(float)
        for _ in range(3): w = np.maximum(w, lap.Avg @ w)
        for _ in range(4): w = .5 * w + .5 * (lap.Avg @ w)
        w = np.clip(w * 1.5, 0, 1) * domain
        for _ in range(40): out = out + .5 * w[:, None] * (lap.Avg @ out - out)
        print('  relaxed %d folded vertices (round %d)' % (int(bad.sum()), rnd + 1))
    return out, domain, depth


# Raised arms. Skinning alone carries the lat, the back of the armpit and the deltoid up with the arm as one lobe that
# stands out beside the chest, with the rebuilt fold drawn across it as a hard crease (the reference body does the same,
# only smaller). Each key below is an arm pose above the T pose with the collar lift that goes with it; its corrective
# is the bind-space offset that makes the runtime show the skinned shape with the shoulder's large forms evened out and
# the bind's own relief laid back on top (delta mush). The runtime blends keys by the arm's elevation.
# The key poses follow how a shoulder is seen to move in captured lifts (the overhead press on these rigs): the collar
# is already 21 degrees up when the arm passes 35, 26 at 60, and the arm travels a little forward of sideways, more so
# near the top. A pose is (name, direction of the left upper arm (x out, y back, z up), collar lift, collar forward).
RAISED = (('Up35', (.78, -.20, .59), 21, 5), ('Up60', (.30, -.30, .90), 26, 12), ('Up80', (.12, -.15, .98), 28, 12))
# Arms reaching forward. A hip hinge, a row, a front squat and a goblet hold all put the upper arm in front of the chest
# (55 to 95 degrees round from sideways in the captured exercises), level or lowered by up to 60 degrees, the collar 8
# to 22 degrees forward with it. Skinning alone leaves the back of the shoulder standing where it was as a square wing,
# folds the chest sharply under the arm, and passes the inner arm through the chest muscle. Same treatment as the
# raised keys, plus the contact (chest_contact). The keys form a grid over the arm's direction in the chest's frame:
# (name, azimuth round from sideways to the front, elevation above the level, collar lift, collar forward), the collar
# as measured in the deadlift, the front squat and the twist squat at those directions.
REACH = (('Fwd45', 45, 0, 5, 10), ('Fwd90', 90, 0, 6, 21), ('FwdLow45', 45, -45, -8, 9), ('FwdLow90', 90, -45, -7, 18))


def chest_axes(tsk):
    """The chest's up, out (sideways, the left arm's side) and forward axes, as the runtimes take them from the rig."""
    up = tsk.h('CC_Base_NeckTwist01') - tsk.h('CC_Base_Spine01'); up /= np.linalg.norm(up)
    out = np.array([1.0, 0, 0]); out -= up * (out @ up); out /= np.linalg.norm(out)
    return up, out, np.cross(out, up)


def reach_poses(tsk):
    """REACH as poses for raised_correctives: (name, direction of the left upper arm, collar lift, collar forward)."""
    up, out, fwd = chest_axes(tsk); rad = np.radians
    return [(name, tuple(np.cos(rad(el)) * (np.cos(rad(az)) * out + np.sin(rad(az)) * fwd) + np.sin(rad(el)) * up), lift, forward) for name, az, el, lift, forward in REACH]


def chest_contact(Y, bind, tsk, G, F, c, sign, gate, give, firm):
    """A reaching arm against the chest. Swung round to the front, the inner side of the upper arm passes through the
    outer part of the chest muscle, and the line where the two skins cross shows as a seam from the collarbone to the
    armpit. The two are made to meet instead, exactly as a forearm meets a biceps (color_bends.Joint.press): the fold
    here lies between the collarbone and the upper arm, about the shoulder joint. But a chest is ribs under muscle and
    gives only so much: it yields by at most `give` metres, and the arm, which must keep its girth, by `firm`. Captured on a slighter figure, an arm held forward
    and down can lie eight centimetres inside this chest; pushing the flesh that far carved a ledge under the pectoral
    and tore the skin below it. Past what flesh gives, the arm simply lies in front of the chest. `gate` (0..1 per
    vertex) falls to nothing before the edge of the skin a corrective may move, so the push never ends in a step.
    Returns the shape and how deep the two passed through each other before and after, in metres."""
    j = object.__new__(color_bends.Joint); e0 = tsk.h(f'CC_Base_{c}_Upperarm'); along = tsk.arm_dir(c)
    parent = abs(e0[0]); child = np.linalg.norm(tsk.h(f'CC_Base_{c}_Forearm') - e0)                 # the chest to the midline, the arm to the elbow
    j.P, j.faces, j.sign, j.reach = bind, F, sign, max(parent, child) + .04; j.s = (bind - e0) @ along
    j.near = (bind[:, 0] * sign > 0) & (np.linalg.norm(bind - e0, axis=1) < j.reach * 1.3) & (j.s > -parent - .08)
    j.parent_side = np.where(j.s < 0, 1.0, -1.0); j.soft = smoothstep((child - .02 - j.s) / .04) * smoothstep((j.s + parent + .06) / .04)
    f = F[j.near[F].all(1)]; e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); j.edges = np.unique(e, axis=0)
    j.degree = np.maximum(np.bincount(j.edges.ravel(), minlength=len(bind)), 1)
    at = lambda nm: G[tsk.idx[nm]][:3, :3] @ tsk.h(nm) + G[tsk.idx[nm]][:3, 3]
    E = at(f'CC_Base_{c}_Upperarm'); u = at(f'CC_Base_{c}_Clavicle') - E; u /= np.linalg.norm(u); v = at(f'CC_Base_{c}_Forearm') - E; v /= np.linalg.norm(v)
    inward = (u + v) / np.linalg.norm(u + v); axis = np.cross(u, v); axis /= np.linalg.norm(axis); plane = np.cross(axis, inward); plane *= np.sign(u @ plane)
    frame = dict(E=E, inward=inward, axis=axis, plane=plane, u=u, f=v); before = {}; after = {}
    push = np.zeros(len(Y))
    for rnd in range(6):                                                    # what the evening and the limits left of the overlap, round by round
        more = j.even(j.press(Y + push[:, None] * plane, frame, after if rnd else before), 2 if rnd else 4)
        push = np.clip(push + gate * more, -firm, give)                        # (the chest's side is pushed along the plane's normal, the arm's against it)
        if np.abs(more).max() < 5e-4: break
    push = j.even(push, 2); out = Y + push[:, None] * plane; j.press(out, frame, after)
    return out, before['depth'], after['depth']


def raised_pose(direction, lift, forward):
    return {'both': dict(dir=tuple(direction), clav=(lift, forward))}


def raised_correctives(bind, W, idx, w, dq, tsk, F, lap, a, domain, poses=RAISED, reach=False, active=None):
    """[(name, key in degrees, bind-space offsets)] for the given poses: the key is the arm's elevation above the bind,
    or with `reach` its (azimuth, elevation) in the chest's frame. `active(direction)` gives the bind-space offsets
    of the correctives the runtime already blends in when the left arm points along `direction`: the offsets found
    here go on top of those."""
    n = len(bind); col = lambda keys: W[:, [i for i, nm in enumerate(tsk.names) if any(k in nm for k in keys)]].sum(1)
    girdle = col(('Clavicle', 'Upperarm', 'RibsTwist', 'Breast'))
    away = col(('Forearm', 'Hand', 'Elbow', 'Thumb', 'Index', 'Mid', 'Ring', 'Pinky', 'Head', 'Facial', 'Jaw', 'Neck'))
    mu = np.clip(1.6 * girdle, 0, 1) * (1 - np.clip(2.5 * away, 0, 1))
    for _ in range(12): mu = lap.smooth(mu, .5)
    mu = smoothstep(mu) * smoothstep((np.abs(bind[:, 0]) - .01) / .03); live = mu > 1e-3   # each shoulder on its own: nothing at the midline
    e = lap.e; near = np.full(n, -1); near[e[:, 1]] = e[:, 0]; near[e[:, 0]] = e[:, 1]      # one fixed neighbour gives each vertex its tangent

    def even(P):
        Q = P.copy()
        for _ in range(a.mush): Q = Q + .5 * mu[:, None] * (lap.Avg @ Q - Q)
        return Q

    def frames(Q):
        N = cskin.vertex_normals(Q, F); t = Q[near] - Q; t -= N * (t * N).sum(1, keepdims=True); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        return t, np.cross(N, t), N

    def fine(P):                                                           # the shape without relief finer than muscle
        S = P.copy()
        for _ in range(20):
            for lam in (.5, -.53): S = S + lam * (lap.Avg @ S - S)
        return S
    S0 = even(bind); t0, b0, n0 = frames(S0); d = bind - S0; local = np.stack([(d * t0).sum(1), (d * b0).sum(1), (d * n0).sum(1)], 1)
    own = np.linalg.norm(bind - fine(bind), axis=1)
    up = tsk.h('CC_Base_NeckTwist01') - tsk.h('CC_Base_Spine01'); up /= np.linalg.norm(up)
    # Where creases form: the armpit (the skin the sculpt hid) and the skin arm and torso share.
    armw = col(('Upperarm', 'Forearm', 'Elbow', 'Hand')); junction = np.clip(4 * armw * (1 - armw), 0, 1); pit = domain.astype(float)
    for _ in range(6): pit = lap.smooth(pit, .5)
    for _ in range(4): junction = lap.smooth(junction, .5)
    seam = np.clip(np.maximum(pit, junction), 0, 1) * mu
    keys = []
    for stage, (name, direction, lift, forward) in enumerate(poses):
        base = active(direction) if active else np.zeros_like(bind)
        spec = raised_pose(direction, lift, forward); G = tsk.pose(tsk.arm_local(spec)); X = cskin.skin(bind + base, idx, w, G, dq)
        S1 = even(X); t1, b1, n1 = frames(S1)
        Y = X + mu[:, None] * (S1 + local[:, :1] * t1 + local[:, 1:2] * b1 + local[:, 2:] * n1 - X)
        # The cap of the shoulder keeps its girth about the bone. Skin shared between arm and torso is carried along
        # chords and sinks toward the joint: the top of the deltoid lost a quarter to a third of its radius, leaving a
        # groove between a raised arm and the neck where a contracted deltoid stands proud. Underneath, the armpit is
        # left to hollow.
        pos = lambda nm: G[tsk.idx[nm]][:3, :3] @ tsk.h(nm) + G[tsk.idx[nm]][:3, 3]; webbed = 0.0
        for c, sign in (('L', 1), ('R', -1)):
            h = tsk.h(f'CC_Base_{c}_Upperarm'); el = tsk.h(f'CC_Base_{c}_Forearm'); L = np.linalg.norm(el - h); ax = (el - h) / L
            v = bind - h; t = (v @ ax) / L; rad = v - np.outer(v @ ax, ax); r0 = np.linalg.norm(rad, axis=1); top = rad[:, 2] / np.maximum(r0, 1e-9)
            hp = pos(f'CC_Base_{c}_Upperarm'); ap = pos(f'CC_Base_{c}_Forearm') - hp; ap /= np.linalg.norm(ap)
            vp = Y - hp; radp = vp - np.outer(vp @ ap, ap); r = np.linalg.norm(radp, axis=1)
            u = smoothstep((top + .15) / .6) * smoothstep((t + .12) / .14) * (1 - smoothstep((t - .38) / .22)) * mu * (bind[:, 0] * sign > 0) * (r0 < .2)
            dr = np.maximum(0, a.girth * r0 - r) * u
            for _ in range(10): dr = lap.smooth(dr, .5)
            Y = Y + dr[:, None] * radp / np.maximum(r, 1e-9)[:, None]
            # The arm below the folds of the armpit keeps its own section too. The folds of an armpit (the edge of the
            # chest muscle in front, of the lat behind) leave the arm about a fifth of the way down it. The reference
            # weights hold skin on the underside of the arm to the trunk as far as half way down, so a raised arm
            # drags a flat web out from the ribs to the middle of the triceps: the lat reads as a wing and the armpit
            # has no hollow. Skin the arm owns below the folds is drawn in to the radius it has about the bone in the
            # bind; the folds then run from the top of the arm to the trunk with the hollow between them.
            if a.web:
                under = smoothstep((-top - .1) / .5) * smoothstep((t - a.web_from) / .12) * (1 - smoothstep((t - .8) / .15))
                held = under * mu * (bind[:, 0] * sign > 0) * (r0 < .2) * smoothstep((armw - .35) / .4)
                pull = np.minimum(0, r0 - r) * held * a.web
                for _ in range(6): pull = lap.smooth(pull, .5)
                Y = Y + pull[:, None] * radp / np.maximum(r, 1e-9)[:, None]
                webbed = max(webbed, float(-pull.min()))
        # Creases. Along that seam the floor of every valley is lifted along the surface normal to the height of the
        # evened surface around it (ridges, which are anatomy, a third as much). Nothing slides, so nothing folds.
        strength = a.crease * min(1.0, (stage + 2) / len(poses))
        for _ in range(a.crease_rounds):
            Sm = Y.copy()
            for _ in range(a.crease_scale): Sm = Sm + .5 * live[:, None] * (lap.Avg @ Sm - Sm)
            N = cskin.vertex_normals(Y, F); lift_ = ((Sm - Y) * N).sum(1); lift_ = np.where(lift_ > 0, lift_, .33 * lift_) * seam * strength
            for _ in range(4): lift_ = lap.smooth(lift_, .5)
            Y = Y + lift_[:, None] * N
        if reach:
            # The arm itself keeps the shape the skin gives it. Evening is for the shoulder's large forms; carried down
            # the arm it thinned the upper arm to little over half its section in the forward and lowered key. Skin the
            # arm owns goes back to the plain skin, from a fifth of the way down the arm on.
            for c, sign in (('L', 1), ('R', -1)):
                h = tsk.h(f'CC_Base_{c}_Upperarm'); el = tsk.h(f'CC_Base_{c}_Forearm'); t = ((bind - h) @ (el - h)) / ((el - h) @ (el - h))
                owned = col((f'CC_Base_{c}_Upperarm', f'CC_Base_{c}_Forearm', f'CC_Base_{c}_Elbow', f'CC_Base_{c}_Hand'))
                keep = smoothstep((owned - .8) / .15) * smoothstep((t - a.arm_from) / .25) * (bind[:, 0] * sign > 0)
                for _ in range(6): keep = lap.smooth(keep, .5)
                Y = Y + keep[:, None] * (X - Y)
        if reach and a.contact:                                             # the arm against the chest: they meet, they do not cross
            for c, sign in (('L', 1), ('R', -1)):
                Y, was, left = chest_contact(Y, bind, tsk, G, F, c, sign, smoothstep((mu - .002) / a.contact_edge), a.contact_give, a.contact_firm)
                print('  %s %s: arm and chest lay %.1f mm into each other; %.1f mm once each has given what flesh gives' % (name, c, 1e3 * was, 1e3 * left))
        # Relief the pose itself creates (the bind's folds turned against each other in the armpit) is ironed: skin
        # may keep the fine relief it has in the bind, not gain more.
        for _ in range(3):
            S = fine(Y); wt = np.clip((np.linalg.norm(Y - S, axis=1) - own - a.rough_lo) / (a.rough_hi - a.rough_lo), 0, 1) * live
            for _ in range(3): wt = np.maximum(wt, lap.Avg @ wt)
            for _ in range(6): wt = .5 * wt + .5 * (lap.Avg @ wt)
            wt = np.clip(wt * 1.3, 0, 1) * live; Y = Y + wt[:, None] * (S - Y)
        for _ in range(3):                                                  # and skin folded back on itself is laid open
            fn = np.cross(Y[F[:, 1]] - Y[F[:, 0]], Y[F[:, 2]] - Y[F[:, 0]]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
            vn = cskin.vertex_normals(Y, F); dev = np.ones(n)
            for k in range(3): np.minimum.at(dev, F[:, k], (fn * vn[F[:, k]]).sum(1))
            bad = (dev < .35) & live
            if not bad.any(): break
            wt = bad.astype(float)
            for _ in range(3): wt = np.maximum(wt, lap.Avg @ wt)
            for _ in range(4): wt = .5 * wt + .5 * (lap.Avg @ wt)
            wt = np.clip(wt * 1.5, 0, 1) * live
            for _ in range(40): Y = Y + .5 * wt[:, None] * (lap.Avg @ Y - Y)
        A_, t_ = cskin.skin_maps(idx, w, G, dq)
        delta = np.linalg.solve(A_, (Y - X)[..., None])[..., 0]; delta[~live] = 0
        miss = np.abs(cskin.skin(bind + base + delta, idx, w, G, dq) - Y)[live].max()
        aim = np.array(direction, float) / np.linalg.norm(direction); _, out_, fwd_ = chest_axes(tsk)
        rise = float(np.degrees(np.arcsin(np.clip(aim @ up, -1, 1))))
        key = (float(np.degrees(np.arctan2(aim @ fwd_, aim @ out_))), rise) if reach else rise - float(np.degrees(np.arcsin(np.clip(tsk.arm_dir('L') @ up, -1, 1))))
        size = np.linalg.norm(Y - X, axis=1)
        print('  %s corrective (collar %d up, %d forward): key at %s; skin moves %.1f mm at most, %.1f mm on average over %d vertices; web under the arm drawn in by up to %.1f mm; the runtime misses it by %.4f mm' % (
            name, lift, forward, 'azimuth %.1f, elevation %.1f deg' % key if reach else '%.1f deg of arm elevation' % key, 1e3 * size.max(), 1e3 * size[live].mean(), int(live.sum()), 1e3 * webbed, 1e3 * miss))
        keys.append((name, key, delta.astype(np.float32)))
    return keys


def rebuild(a):
    work = a.work / a.character
    b = cskin.Body(work / 'body.npz', 'dense'); dan = cskin.Body(a.work / 'dan.npz', 'dense'); n = len(b.P)
    print(a.character, '%d vertices' % n)
    vmap = reference_map(b, dan); lap = recon.Laplacian(n, b.edges())
    # skin weights: the reference's authored weights wherever it skins the same joints; joints it lacks (toes) keep ours
    W = b.Wb.copy(); own = b.Wb[:, [i for i, nm in enumerate(b.skel.names) if nm not in dan.skel.idx]].sum(1)
    use = own < 1e-6; Wr = np.zeros_like(W)
    for j, nm in enumerate(dan.skel.names):
        if nm in b.skel.idx: Wr[:, b.skel.idx[nm]] = dan.Wb[vmap, j]
    W[use] = (Wr / np.maximum(Wr.sum(1, keepdims=True), 1e-12))[use]
    print('  reference weights on %d vertices; they differ from the source by more than 0.01 on %d' % (int(use.sum()), int((np.abs(W - b.Wb).max(1) > .01).sum())))
    W = carry_roll(W, b, a)
    idx, w = cskin.top4(W)
    donor = work / 'torso-donor.npz'
    donor = np.load(donor, allow_pickle=True)['dense_co'].astype(float) if donor.exists() else None
    sculpt = b.P; clean = clean_back(b, lap, a, donor) if a.back_iters or donor is not None else sculpt
    cfg = phys.PROPORTIONS.get(a.character) if a.physique else None        # girths and corded relief (scripts/color_physique.py)
    if cfg:
        before = phys.measure(clean, b); clean = phys.fair(phys.proportion(clean, b, lap, cfg), b, lap, cfg); after = phys.measure(clean, b)
        print('  tape (cm): ' + ', '.join('%s %.1f -> %.1f' % (k, 100 * before[k], 100 * after[k]) for k in before if abs(after[k] - before[k]) > 5e-4))
    clean = slim_arms(clean, b, a)
    clean = trim_lats(slim_neck(clean, b, lap, a), b, lap, a)
    if cfg: clean = phys.unfold(clean, b, lap, b.F, cfg)
    roll = arm_roll(b, dan, vmap) if a.canonical_roll else None
    if roll: print('  arms turned about their own axis to hinge like the capture rig: left %+.1f, right %+.1f degrees (right-handed about the arm; outward is %s for the left arm)' % (roll['L'], roll['R'], 'negative'))
    tsk, turns = recon.t_skeleton(b.skel, roll=roll); tsk.upperarm_twist = tuple(float(v) for v in a.twist.split(','))
    dq = dq_field(W, b.skel, lap, a.dq)
    G_down = recon.swing_pose(tsk, turns)                                   # T -> the sculpt's rest, as the runtime poses it
    U = recon.unpose(clean, idx, w, G_down, dq)
    dtsk, dturns = recon.t_skeleton(dan.skel)
    DT = recon.unpose(dan.P, dan.idx, dan.w, recon.swing_pose(dtsk, dturns), dq_field(dan.Wb, dan.skel, recon.Laplacian(len(dan.P), dan.edges()), a.dq))[vmap]

    ao = np.load(work / 'visibility.npy')[:, 0]
    trust = smoothstep((ao - a.trust_lo) / (a.trust_hi - a.trust_lo))
    zs = b.skel.h('CC_Base_L_Upperarm')[2]
    col = lambda keys: W[:, [i for i, nm in enumerate(b.skel.names) if any(k in nm for k in keys)]].sum(1)
    away = col(('Forearm', 'Hand', 'Thumb', 'Index', 'Mid', 'Ring', 'Pinky', 'Head', 'Neck', 'Facial', 'Jaw', 'Thigh', 'Calf', 'Foot', 'Toe', 'Pelvis', 'Hip'))
    zone = (np.abs(b.P[:, 0]) > .09) & (b.P[:, 2] < zs + .03) & (b.P[:, 2] > zs - .40) & (away < .25)
    hid = (ao < a.thr) & zone
    ncomp, lab = connected_components(lap.A[hid][:, hid], directed=False); hi = np.where(hid)[0]; keep = np.zeros(n, bool)
    for sign in (1, -1):                                                    # the arm/torso contact is the largest hidden patch on each side
        side = (b.P[hi, 0] * sign) > 0
        keep[hi[(lab == np.bincount(lab[side], minlength=ncomp).argmax()) & side]] = True
    m = keep.astype(float)
    for _ in range(a.grow): m = np.maximum(m, (lap.A @ m > 0).astype(float)) * zone
    for _ in range(2): m = (lap.Avg @ m > .5).astype(float)
    fill = m > .5
    print('  hidden skin: %d vertices, rebuilt core %d' % (int(keep.sum()), int(fill.sum())))
    alpha = {c: col((f'CC_Base_{c}_Upperarm', f'CC_Base_{c}_Forearm', f'CC_Base_{c}_Elbow', f'CC_Base_{c}_Hand')) for c in 'LR'}

    def round_arm(X, dom, dl, Lm, tr):
        X = X.copy(); Wd = (sp.diags(Lm.diagonal()) - Lm).tocsr()
        Au = sp.diags(1 / np.maximum(np.asarray((Wd > 0).sum(1)).ravel(), 1)) @ (Wd > 0).astype(float)
        for c in 'LR':
            h = tsk.h(f'CC_Base_{c}_Upperarm'); ax = tsk.arm_dir(c); al = alpha[c][dom]
            v = X - h; t = v @ ax; rad = v - np.outer(t, ax); r = np.linalg.norm(rad, axis=1)
            arm = np.where(al > .5)[0]
            if not len(arm): continue
            clean = (tr[arm] > .9) & (dl[arm] > 0)                           # fully visible arm skin carries the radius
            if clean.all() or not clean.any(): continue
            Ws = Wd[arm][:, arm]; Ls = (sp.diags(np.asarray(Ws.sum(1)).ravel()) - Ws).tocsr()
            ku = np.where(~clean)[0]; kk = np.where(clean)[0]
            rr = r[arm].copy(); rr[ku] = spla.factorized((Ls[ku][:, ku] + 1e-9 * sp.identity(len(ku))).tocsc())(-(Ls[ku][:, kk] @ r[arm][kk]))
            dr = np.zeros(len(dom)); dr[arm] = np.maximum(rr - r[arm], -.002)
            # full on skin the arm owns, none on torso skin, harmonic between
            hi_ = al >= a.round_hi; lo = (al <= a.round_lo) | (dl > a.band); mid = np.where(~hi_ & ~lo)[0]; kn = np.where(hi_ | lo)[0]
            dr[lo] = 0
            if len(mid): dr[mid] = spla.factorized((Lm[mid][:, mid] + 1e-9 * sp.identity(len(mid))).tocsc())(-(Lm[mid][:, kn] @ dr[kn]))
            dr *= a.round * np.clip((a.band + 1 - dl) / 2, 0, 1)
            # toward the armpit the arm is no free cylinder: it runs into the chest and back folds the fit provides
            Lu = np.linalg.norm(tsk.h(f'CC_Base_{c}_Forearm') - h); dr *= smoothstep((t / Lu - a.taper0) / (a.taper1 - a.taper0))
            X += dr[:, None] * rad / np.maximum(r, 1e-9)[:, None]
            # the contact's inward wall now lies folded on the new surface: slide that skin until it is evenly spread,
            # holding every vertex at its radius
            target_r = r + dr; lam = np.zeros(len(dom))
            lam[arm] = .5 * np.maximum(1 - tr[arm], (dl[arm] <= 0).astype(float)) * (~clean); lam *= np.clip((a.band - dl) / 2, 0, 1)
            moving = lam > 0
            for _ in range(a.relax):
                Xn = X + lam[:, None] * (Au @ X - X)
                v2 = Xn - h; t2 = v2 @ ax; rad2 = v2 - np.outer(t2, ax); r2 = np.linalg.norm(rad2, axis=1)
                Xn[moving] = (h + np.outer(t2, ax) + rad2 / np.maximum(r2, 1e-9)[:, None] * target_r[:, None])[moving]
                X = Xn
            big = np.abs(dr) > 1e-3
            print('  %s arm rounded: %d vertices by more than 1 mm, median %.1f mm, most %.1f mm' % (c, int(big.sum()), 1e3 * np.median(dr[big]) if big.any() else 0, 1e3 * np.abs(dr).max()))
        return X

    bind, domain, depth = fit_structure(U, DT, b.F, lap, fill, trust, a, round_arm)
    # arms-down corrective: the bind-space offset that makes the runtime land on the sculpt
    A_, t_ = cskin.skin_maps(idx, w, G_down, dq)
    down = np.linalg.solve(A_, (clean - (np.einsum('nij,nj->ni', A_, bind) + t_))[..., None])[..., 0]; down[~domain] = 0
    back = cskin.skin(bind + down, idx, w, G_down, dq)
    elev = {c: float(np.degrees(np.arcsin(np.clip(b.skel.arm_dir(c)[2], -1, 1)))) for c in 'LR'}
    print('  arms-down corrective: %d vertices, median %.1f mm, most %.1f mm; the hanging arm misses the sculpt by at most %.4f mm' % (
        int((np.linalg.norm(down, axis=1) > 1e-5).sum()), 1e3 * np.median(np.linalg.norm(down[domain], axis=1)), 1e3 * np.linalg.norm(down, axis=1).max(), 1e3 * np.abs(back - clean).max()))
    # What the runtime already blends in at a pose. The arms-down corrective by the arm's elevation below the bind
    # (as the export installs it: none on skin the forearm and the elbow move); the reach keys by its direction.
    up, out, fwd = chest_axes(tsk); unit = lambda v: np.asarray(v, float) / np.linalg.norm(v); rise = lambda d: float(np.degrees(np.arcsin(np.clip(unit(d) @ up, -1, 1))))
    down_key = rise(b.skel.arm_dir('L')) - rise(tsk.arm_dir('L'))
    installed = down * (1 - np.clip(2.5 * col(('Forearm', 'Hand', 'Elbow')), 0, 1))[:, None]
    lowered = lambda direction: float(cskin.key_weights([down_key], rise(direction) - rise(tsk.arm_dir('L')))[0]) * installed
    poses = reach_poses(tsk)
    reach = raised_correctives(bind, W, idx, w, dq, tsk, b.F, lap, a, domain, poses, reach=True, active=lowered) if a.mush and a.reach else []
    reached = lambda direction: sum(float(share) * k[2].astype(float) for share, k in zip(cskin.reach_weights([k[1] for k in reach], unit(direction), up, out, fwd), reach))
    raised = raised_correctives(bind, W, idx, w, dq, tsk, b.F, lap, a, domain, active=reached if reach else None) if a.mush else []
    # What each corrective does to the vertex normals (cskin.normal_offset): the export writes these in place of the
    # normals a shape key would give.
    def turned(delta, G, base=0.0):
        A, _ = cskin.skin_maps(idx, w, G, dq); return cskin.normal_offset(cskin.skin(bind + base, idx, w, G, dq), cskin.skin(bind + base + delta, idx, w, G, dq), A, b.F).astype(np.float32)
    down_normal = turned(down, G_down)
    raised_normal = [turned(k[2], tsk.pose(tsk.arm_local(raised_pose(direction, lift, forward))), reached(direction) if reach else 0.0) for k, (_, direction, lift, forward) in zip(raised, RAISED)]
    reach_normal = [turned(k[2], tsk.pose(tsk.arm_local(raised_pose(direction, lift, forward))), lowered(direction)) for k, (_, direction, lift, forward) in zip(reach, poses)]
    np.savez_compressed(work / 'rebuild.npz', bind=bind, sculpt=sculpt, clean=clean, down=down, dq=dq, idx=idx, w=w, fill=fill, domain=domain, depth=depth, trust=trust,
                        down_normal=down_normal, raised_normal=np.stack(raised_normal) if raised_normal else np.zeros((0, n, 3), np.float32),
                        raised_names=np.array([k[0] for k in raised]), raised_elev=np.array([k[1] for k in raised]), raised=np.stack([k[2] for k in raised]) if raised else np.zeros((0, n, 3), np.float32),
                        reach_names=np.array([k[0] for k in reach]), reach_azimuth=np.array([k[1][0] for k in reach]), reach_elevation=np.array([k[1][1] for k in reach]),
                        reach=np.stack([k[2] for k in reach]) if reach else np.zeros((0, n, 3), np.float32),
                        reach_normal=np.stack(reach_normal) if reach_normal else np.zeros((0, n, 3), np.float32),
                        tris=b.F, bone_names=np.array(b.skel.names), bone_parent=b.skel.parent, bone_head=tsk.head, bone_tail=tsk.tail, bone_rest=tsk.rest,
                        turn_L=turns['L'], turn_R=turns['R'], roll_L=(roll or {}).get('L', 0.0), roll_R=(roll or {}).get('R', 0.0), upperarm_twist=np.array([float(v) for v in a.twist.split(',')]), elev_L=elev['L'], elev_R=elev['R'], side=np.sign(b.P[:, 0]),
                        loop_vert=b.loop_vert, loop_uv=b.loop_uv, loop_start=b.loop_start, loop_total=b.loop_total, poly_mat=b.poly_mat)
    print('  saved', work / 'rebuild.npz')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--character', required=True, choices=list(SETTINGS)); ap.add_argument('--work', type=Path, default=ROOT / 'artifacts/color-shoulders')
    ap.add_argument('--thr', type=float, help='visibility below which skin counts as hidden'); ap.add_argument('--grow', type=int, default=3); ap.add_argument('--band', type=int, default=8)
    ap.add_argument('--iters', type=int, default=60); ap.add_argument('--data', type=float, default=1.0)
    ap.add_argument('--dq', type=float, default=.35, help='dual-quaternion share of the shoulder skin (0 = linear)')
    ap.add_argument('--trust-lo', type=float, default=.45); ap.add_argument('--trust-hi', type=float, default=.95)
    ap.add_argument('--round-lo', type=float, default=.08); ap.add_argument('--round-hi', type=float, default=.9)
    ap.add_argument('--taper0', type=float, default=.22); ap.add_argument('--taper1', type=float, default=.5)
    ap.add_argument('--relax', type=int, default=60); ap.add_argument('--fair', type=int, default=30)
    ap.add_argument('--twist', help="share of the arm's roll the two upper-arm twist joints take, shoulder end first (runtime default 0,0.5)")
    ap.add_argument('--slim-major', type=float, help='fraction taken off the long axis of the upper-arm section'); ap.add_argument('--slim-minor', type=float)
    ap.add_argument('--round', type=float, help='strength of the inner-arm completion')
    ap.add_argument('--neck-trap', type=float, help='share by which the trapezius slope is drawn toward the neck axis'); ap.add_argument('--neck-column', type=float, help='the same for the neck above it')
    ap.add_argument('--lat-inset', type=float, help='metres the flank is brought in between waist and armpit')
    ap.add_argument('--reach', action=argparse.BooleanOptionalAction, help='forward-reach correctives (REACH); default: the setting of the character')
    ap.add_argument('--web', type=float, default=1.0, help='how far skin on the underside of the arm, below the armpit folds, is drawn back to its own radius about the bone in the raised and reach keys (0 = off)')
    ap.add_argument('--web-from', type=float, default=.2, help='share of the way down the upper arm where the armpit folds leave it')
    ap.add_argument('--contact', action=argparse.BooleanOptionalAction, default=True, help='in the reach keys, make arm and chest meet where they would cross')
    ap.add_argument('--contact-give', type=float, default=.015, help='metres the chest gives where the arm meets it'); ap.add_argument('--contact-firm', type=float, default=.005, help='metres the arm gives there')
    ap.add_argument('--arm-from', type=float, default=.2, help='share of the way down the upper arm from which the reach keys leave the arm as the skin shapes it')
    ap.add_argument('--contact-edge', type=float, default=.03, help='share of the corrective region (its mask, 0..1) over which the contact push fades out at its edge')
    ap.add_argument('--physique', action=argparse.BooleanOptionalAction, default=True, help='rescale girths and fair corded relief (scripts/color_physique.py)')
    ap.add_argument('--roll-from', type=float, default=.08, help='share of the way down the upper arm where its skin starts to take up the roll'); ap.add_argument('--roll-to', type=float, default=.5, help='and where it has taken all of it (the deltoid insertion); equal to --roll-from keeps the source weights')
    ap.add_argument('--canonical-roll', action=argparse.BooleanOptionalAction, default=True, help='turn each arm about its axis in the bind so its elbow hinges like the capture rig (see arm_roll)')
    ap.add_argument('--mush', type=int, default=450, help='smoothing passes that even out a raised shoulder (0 = no raised-arm correctives)')
    ap.add_argument('--girth', type=float, default=1.0, help='share of its bind radius about the bone the raised shoulder cap is restored to (0 = off)')
    ap.add_argument('--crease', type=float, default=1.0, help='how far valley floors along the arm/torso seam are lifted in the raised keys (0 = off)'); ap.add_argument('--crease-scale', type=int, default=60); ap.add_argument('--crease-rounds', type=int, default=3)
    ap.add_argument('--rough-lo', type=float, default=.0004); ap.add_argument('--rough-hi', type=float, default=.0016)
    ap.add_argument('--back-iters', type=int, help='smoothing passes for serrated back relief; 0 keeps the back as sculpted'); ap.add_argument('--back-lo', type=float, default=.0006); ap.add_argument('--back-hi', type=float, default=.0018)
    args = ap.parse_args()
    for key, value in SETTINGS[args.character].items():
        if getattr(args, key) is None: setattr(args, key, value)
    rebuild(args)
