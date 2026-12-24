"""Physique of a Color dancer's sculpt: proportions and surface, before the shoulders are rebuilt.

Mr. Color's body is a generated sculpt carried onto the CC4 reference mesh. Measured with a tape (convex girths) on
his 181 cm frame it had 75 cm thighs over 40 cm knees and 39 cm calves, a 114 cm seat under an 87 cm waist, and every
muscle of the thigh and seat cut as separate cords two mesh edges wide. In motion that reads as a balloon of hip and
thigh on thin shins, and the cords smear into streaks whenever the thigh bends. Two things are done here, both on the
arms-down sculpt and both leaving every joint, the feet, the hands, the head and the UV layout where they were:

  proportion  girths are rescaled about the bones that carry them (thigh, shank, pelvis), by a profile along each bone,
              blended by the skin weights so the hip, the knee and the ankle stay continuous;
  fair        relief finer than a muscle is taken down where it was cut as cords (thighs, seat, back of the knee),
              leaving the forms of the muscles themselves;
  unfold      skin crumpled through itself is laid open. The sculpt's nipples are knots of skin folded through
              themselves (about 500 triangles each cut another), with slits beside them; they catch the light as
              torn patches and no pose can smooth them.

`measure` gives the tape measurements used to choose the profiles and to check the result.
"""
import numpy as np
from scipy.spatial import ConvexHull
import color_skin as cskin


def smoothstep(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def _col(b, keys, side=None):
    names = b.skel.names
    cols = [i for i, n in enumerate(names) if any(k in n for k in keys) and (side is None or n.startswith(f'CC_Base_{side}_'))]
    return b.Wb[:, cols].sum(1)


# Girth profiles: (station along the bone, scale of the radius about the bone). Stations run 0 at the joint the bone
# starts from to 1 at the joint it ends in. The knee is one station shared by thigh and shank.
PROPORTIONS = {
    'mr-color': dict(
        thigh=((-.2, .93), (0, .92), (.25, .895), (.5, .87), (.75, .865), (.9, .90), (1, .95)),
        shank=((0, .95), (.1, 1.0), (.2, 1.07), (.32, 1.11), (.5, 1.08), (.7, 1.02), (.85, 1.0), (1, 1.0)),
        calf_back=.05,          # further share added to the back of the calf at its belly, so the calf muscle shows
        seat=(.93, .92),        # pelvis: scale across and front to back, about the line through the hip joints' middle
        fair=dict(thigh=.82, seat=.5, knee=.9, passes=10),
        unfold=('Breast', 'Spine0', 'RibsTwist', 'Clavicle', 'Upperarm')),   # joints whose skin is unfolded: chest, back and upper arms
}


def proportion(P, b, lap, cfg, report=print):
    """The sculpt with its girths rescaled (see PROPORTIONS)."""
    if not cfg: return P
    sk = b.skel; out = np.zeros_like(P); total = np.zeros(len(P))
    for c in 'LR':
        hip, knee, ankle = sk.h(f'CC_Base_{c}_Thigh'), sk.h(f'CC_Base_{c}_Calf'), sk.h(f'CC_Base_{c}_Foot')
        mine = (P[:, 0] > 0) == (c == 'L')
        share = _col(b, ('KneeShare',), c)
        for name, a0, a1, own in (('thigh', hip, knee, _col(b, ('Thigh',), c) + .5 * share), ('shank', knee, ankle, _col(b, ('Calf',), c) + .5 * share)):
            L = np.linalg.norm(a1 - a0); ax = (a1 - a0) / L; v = P - a0; t = (v @ ax) / L; rad = v - np.outer(v @ ax, ax)
            st, sv = zip(*cfg[name]); s = np.interp(t, st, sv)
            if name == 'shank' and cfg.get('calf_back'):
                behind = np.clip(rad[:, 1] / np.maximum(np.linalg.norm(rad, axis=1), 1e-9), 0, 1)      # +y is the back of the leg
                s = s + cfg['calf_back'] * behind * smoothstep((t - .05) / .2) * (1 - smoothstep((t - .38) / .3))
            out += own[:, None] * (s[:, None] - 1) * rad; total += own
    # the pelvis, about the vertical line through the middle of the hip joints
    mid = .5 * (sk.h('CC_Base_L_Thigh') + sk.h('CC_Base_R_Thigh')); own = _col(b, ('CC_Base_Pelvis', 'CC_Base_Hip'))
    d = P - mid; sx, sy = cfg['seat']; out += own[:, None] * np.stack([(sx - 1) * d[:, 0], (sy - 1) * d[:, 1], np.zeros(len(P))], 1)
    Q = P + out
    report('  proportions: %d vertices moved more than 1 mm, most %.1f mm' % (int((np.linalg.norm(out, axis=1) > 1e-3).sum()), 1e3 * np.linalg.norm(out, axis=1).max()))
    return Q


def cords(weight, lap, f, seat=True):
    """How far the corded relief is taken down at each vertex (0..1). `weight(keys)` gives the skin weight of the
    joints whose names contain one of `keys`. The paint and the normal map carry the same cords, on the legs only
    (the seat is under the shorts), so the skin maps use this field too with `seat` off."""
    w = f['thigh'] * weight(('Thigh',)) + f['knee'] * np.clip(3 * weight(('KneeShare',)), 0, 1)
    if seat: w = w + f['seat'] * weight(('CC_Base_Pelvis', 'CC_Base_Hip'))
    w = np.clip(w, 0, 1)
    for _ in range(4): w = lap.smooth(w, .5)
    return w


def fair(P, b, lap, cfg, report=print):
    """The sculpt with relief finer than a muscle taken down where it was cut as cords."""
    f = (cfg or {}).get('fair')
    if not f: return P
    w = cords(lambda keys: _col(b, keys), lap, f)
    S = P.copy()
    for _ in range(f['passes']):
        for lam in (.5, -.53): S = S + lam * (lap.Avg @ S - S)
    Q = P + w[:, None] * (S - P); moved = np.linalg.norm(Q - P, axis=1)
    report('  cords faired on %d vertices: median %.2f mm, most %.2f mm' % (int((w > .3).sum()), 1e3 * np.median(moved[w > .3]), 1e3 * moved.max()))
    return Q


def unfold(P, b, lap, F, cfg, report=print):
    """The sculpt with crumpled skin laid open: where a face turns more than 70 degrees away from the surface around
    it, the patch is relaxed until it lies open, round by round."""
    keys = (cfg or {}).get('unfold')
    if not keys: return P
    where = _col(b, keys) > .5; Q = P.copy(); total = 0
    for rnd in range(6):
        fn = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
        vn = cskin.vertex_normals(Q, F); dev = np.ones(len(Q))
        for k in range(3): np.minimum.at(dev, F[:, k], (fn * vn[F[:, k]]).sum(1))
        bad = (dev < .35) & where
        if not bad.any(): break
        total = max(total, int(bad.sum())); w = bad.astype(float)
        for _ in range(3): w = np.maximum(w, lap.Avg @ w)
        for _ in range(4): w = .5 * w + .5 * (lap.Avg @ w)
        w = np.clip(w * 1.5, 0, 1) * where
        for _ in range(40): Q = Q + .5 * w[:, None] * (lap.Avg @ Q - Q)
    moved = np.linalg.norm(Q - P, axis=1)
    report('  crumpled skin laid open: %d folded vertices, %d moved more than 0.2 mm, most %.1f mm; %d still folded' % (total, int((moved > 2e-4).sum()), 1e3 * moved.max(), int(bad.sum())))
    return Q


def _girth(P, mask, origin, axis, t, band=.004):
    axis = axis / np.linalg.norm(axis); d = (P - origin) @ axis; sel = mask & (np.abs(d - t) < band)
    if sel.sum() < 6: return float('nan')
    a = np.cross(axis, [0, 1, 0]); a = a if np.linalg.norm(a) > .3 else np.cross(axis, [1, 0, 0]); a /= np.linalg.norm(a); c = np.cross(axis, a)
    q = P[sel] - origin; q = np.stack([q @ a, q @ c], 1); h = ConvexHull(q); p = q[h.vertices]
    return float(np.linalg.norm(p - np.roll(p, 1, 0), axis=1).sum())


def measure(P, b):
    """Tape measurements in metres of an arms-down or T-pose body on this skeleton (left side for the limbs)."""
    sk = b.skel; dom = np.array(sk.names)[b.Wb.argmax(1)]; has = lambda *keys: np.array([any(k in n for k in keys) for n in dom]); up = np.array([0, 0, 1.0]); o = np.zeros(3)
    torso = has('Spine', 'Waist', 'Pelvis', 'Hip', 'Ribs', 'Breast', 'Clavicle', 'NeckTwist'); seat = torso | has('Thigh'); left = P[:, 0] > 0
    leg = left & has('L_Thigh', 'L_Calf', 'L_Knee', 'L_Foot', 'Pelvis', 'Hip'); arm = left & has('L_Upperarm', 'L_Forearm', 'L_Elbow', 'L_Hand')
    out = {'height': float(np.ptp(P[:, 2]))}
    out['chest'] = np.nanmax([_girth(P, torso, o, up, z) for z in np.linspace(1.26, 1.40, 15)])
    out['waist'] = np.nanmin([_girth(P, torso, o, up, z) for z in np.linspace(1.02, 1.18, 17)])
    out['seat'] = np.nanmax([_girth(P, seat, o, up, z) for z in np.linspace(.86, 1.0, 15)])
    hip, knee, ankle = sk.h('CC_Base_L_Thigh'), sk.h('CC_Base_L_Calf'), sk.h('CC_Base_L_Foot'); L = np.linalg.norm(knee - hip)
    out['thigh'] = np.nanmax([_girth(P, leg, hip, knee - hip, t * L) for t in np.linspace(.12, .9, 27)])
    out['mid thigh'] = _girth(P, leg, hip, knee - hip, .5 * L); out['lower thigh'] = _girth(P, leg, hip, knee - hip, .75 * L); out['knee'] = _girth(P, leg, hip, knee - hip, L)
    L = np.linalg.norm(ankle - knee); g = [_girth(P, leg, knee, ankle - knee, t * L) for t in np.linspace(.1, .95, 30)]
    out['calf'] = np.nanmax(g[:18]); out['ankle'] = np.nanmin(g[18:])
    sh, el, wr = sk.h('CC_Base_L_Upperarm'), sk.h('CC_Base_L_Forearm'), sk.h('CC_Base_L_Hand'); L = np.linalg.norm(el - sh)
    out['upper arm'] = np.nanmax([_girth(P, arm, sh, el - sh, t * L) for t in np.linspace(.4, .85, 16)])
    L = np.linalg.norm(wr - el); g = [_girth(P, arm, el, wr - el, t * L) for t in np.linspace(.08, .97, 30)]
    out['forearm'] = np.nanmax(g[:15]); out['wrist'] = np.nanmin(g[18:])
    return out
