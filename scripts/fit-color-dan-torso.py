"""Mr. Color v3, step 2 (system Python: numpy, scipy): fit Dan's layout to Mr. Color's sculpt.

Reads the casts from scripts/rebuild-color-dan-torso.py. Each vertex takes a signed distance along its smoothed
normal to the sculpt (the candidate on the same sheet as its neighbours), and a screened least-squares solve keeps
sculpt detail where the cast is reliable and fills the skin that touches the other body part when the arms are down
(the front and back armpit folds and the hollow under the arm) smoothly. The fill tapers into the data, the nipple
poles are filled smoothly, and any fold-over left in the fill is relaxed in the A pose.

    python scripts/fit-color-dan-torso.py

Writes artifacts/mr-color-dan-rebuild/stage2.npz: TA (A-pose rest, Multires level 3) and Tdown (the same surface in
the original arms-down rest, lying on the original sculpt; the ground truth for the lowered-arm correctives).
"""
import numpy as np, json, sys
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from pathlib import Path
OUT = str(Path(__file__).resolve().parents[1] / 'artifacts/mr-color-dan-rebuild')
P = dict(maxd=0.065, taubin=20, lam_lo=0.05, lam_hi=60.0, soft_grow=10, fold_iters=1, relax_iters=40, contact_near=0.035, contact_far=0.07, lam_nip=30.0, taper=45, slide_grow=10, slide_iters=0)
z = np.load(OUT + '/stage1.npz'); c2 = np.load(OUT + '/stage2_cast.npz')
names = list(z['names']); DW = z['DW']; tv = z['tv']; de = z['ded']; pm = z['pm']; tp = z['tp']
Pr = z['Pr'].astype(np.float64); Pp = z['Pp'].astype(np.float64)
bk = list(z['bone_keys']); bv = z['bone_vals']; bone = {k: bv[i] for i, k in enumerate(bk)}
arm_pose = json.load(open(OUT + '/arm_pose.json'))
SA, Sdown, Rrot, hits, loc = c2['SA'], c2['Sdown'], c2['Rrot'], c2['hits'], c2['loc']
NA = c2['NA']; Ndown = c2['Ndown']
nv = len(SA)
DWn = DW / np.maximum(DW.sum(1, keepdims=True), 1e-9)
gsum = lambda pred: DWn[:, [j for j, n in enumerate(names) if pred(n)]].sum(1)
upper = {c: gsum(lambda n, c=c: n.startswith(f'CC_Base_{c}_') and ('Upperarm' in n or 'Elbow' in n)) for c in 'LR'}
fore = {c: gsum(lambda n, c=c: n.startswith(f'CC_Base_{c}_') and any(k in n for k in ('Forearm', 'Hand', 'Thumb', 'Index', 'Mid', 'Ring', 'Pinky'))) for c in 'LR'}
torso_w = gsum(lambda n: any(k in n for k in ('Waist', 'Spine01', 'Spine02', 'Ribs', 'Breast', 'Clavicle')))
neck1 = gsum(lambda n: n == 'CC_Base_NeckTwist01')
neck2 = gsum(lambda n: n in ('CC_Base_NeckTwist02', 'CC_Base_Head', 'CC_Base_FacialBone', 'CC_Base_JawRoot', 'CC_Base_UpperJaw'))
hip = gsum(lambda n: n in ('CC_Base_Hip', 'CC_Base_Pelvis') or 'Thigh' in n)
mat_v = np.full(nv, -1)
for k in range(3): mat_v[tv[:, k]] = pm[tp]
# --- graph
A = sp.coo_matrix((np.ones(2 * len(de)), (np.r_[de[:, 0], de[:, 1]], np.r_[de[:, 1], de[:, 0]])), shape=(nv, nv)).tocsr()
deg = np.asarray(A.sum(1)).ravel()
Avg = sp.diags(1 / np.maximum(deg, 1)) @ A


def smooth(x, it=1, k=0.5, mask=None):
    for _ in range(it):
        d = Avg @ x - x
        x = x + (k if mask is None else (k * mask)[:, None] if x.ndim == 2 else k * mask) * d
    return x


# --- region (from the cage blend, subdivided)
r = c2['r_d'].clip(0, 1)
sh = {c: bone[f'CC_Base_{c}_Upperarm'][:3] for c in 'LR'}
# --- candidate signed distances along the (smoothed) cast direction
Nd = c2['Ndown']
cand = np.full((nv, 2), np.nan); ctri = np.full((nv, 2), -1)
for k, sgn in enumerate((1, -1)):
    d = hits[:, k, 0]; dot = hits[:, k, 1]
    good = np.isfinite(d) & (dot > 0.35) & (d < P['maxd'])
    cand[good, k] = sgn * d[good]; ctri[good, k] = hits[good, k, 2].astype(int)
armw = sum(upper[c] + fore[c] for c in 'LR')
near_sh = np.zeros(nv)
for c in 'LR': near_sh = np.maximum(near_sh, np.clip((0.22 - np.linalg.norm(SA - bone[f'CC_Base_{c}_Upperarm'][:3], axis=1)) / 0.04, 0, 1))
for k in range(2):
    m = ctri[:, k] >= 0
    ha = np.zeros(nv); ha[m] = armw[tv[ctri[m, k]]].mean(1)
    cross = m & (near_sh > 0) & (((armw < 0.35) & (ha > 0.55)) | ((armw > 0.65) & (ha < 0.35)))
    cand[cross, k] = np.nan
cand[r <= 0.001] = np.nan
# --- junction: the hollow under the arm in the A pose
under = np.zeros(nv)
for c in 'LR':
    h = sh[c]; s_ = 1 if c == 'L' else -1
    dv = SA - h; down = -dv[:, 2]; lat = s_ * dv[:, 0]
    below = np.clip((down - 0.02) / 0.04, 0, 1) * np.clip((0.20 - down) / 0.05, 0, 1)
    side = np.clip((lat + 0.06) / 0.04, 0, 1) * np.clip((0.12 - lat) / 0.04, 0, 1)
    depth = np.clip((0.085 - np.abs(dv[:, 1])) / 0.03, 0, 1)
    facing = np.clip(-(NA @ np.array([0, 0, 1.0])) * 1.5 + 0.3, 0, 1) + np.clip(-s_ * NA[:, 0] * 1.5, 0, 1)
    under = np.maximum(under, below * side * depth * np.clip(facing, 0, 1) * ((upper[c] + torso_w) > 0.3))
# contact zone: skin that touches the other body part when the arms are down (front/back armpit folds, under the arm)
from scipy.spatial import cKDTree
contact = np.zeros(nv)
for c in 'LR':
    armc = (upper[c] + fore[c]) > 0.7; tor = (upper[c] + fore[c] < 0.3) & (r > 0.001)
    ia = np.nonzero(armc & (r > 0.001))[0]; it_ = np.nonzero(tor)[0]
    if len(ia) == 0: continue
    da, _ = cKDTree(Sdown[ia]).query(Sdown[it_]); dt, _ = cKDTree(Sdown[it_]).query(Sdown[ia])
    for idx, dd in ((it_, da), (ia, dt)):
        f = np.clip((P['contact_far'] - dd) / (P['contact_far'] - P['contact_near']), 0, 1)
        contact[idx] = np.maximum(contact[idx], f * f * (3 - 2 * f))
contact = np.clip(smooth(contact, it=6) * 1.3, 0, 1)
# nipples: Dan's nipple is a valence-8 pole; any uneven offset around a pole reads as a star. Fill it smoothly.
valence = np.bincount(de.ravel(), minlength=nv)
nip = np.zeros(nv)
for c in 'LR':
    b = bone[f'CC_Base_{c}_Breast'][:3]
    near = np.nonzero((np.linalg.norm(SA - b, axis=1) < 0.09) & (valence >= 7))[0]
    if len(near):
        pole = SA[near[np.argmin(np.linalg.norm(SA[near] - b, axis=1))]]
        nip = np.maximum(nip, np.clip((0.045 - np.linalg.norm(SA - pole, axis=1)) / 0.02, 0, 1))
junction = np.clip(smooth(np.clip(np.maximum(under, contact), 0, 1), it=4), 0, 1)
reg = np.nonzero(r > 0.001)[0]
ri = -np.ones(nv, int); ri[reg] = np.arange(len(reg))
e = de[(ri[de[:, 0]] >= 0) & (ri[de[:, 1]] >= 0)]
i0, i1 = ri[e[:, 0]], ri[e[:, 1]]; n_ = len(reg)


def screened(data, w, lam_v):
    lam_e = 0.5 * (lam_v[e[:, 0]] + lam_v[e[:, 1]])
    Ll = sp.coo_matrix((np.r_[lam_e, lam_e, -lam_e, -lam_e], (np.r_[i0, i1, i0, i1], np.r_[i0, i1, i1, i0])), shape=(n_, n_)).tocsr()
    Cd = w[reg] + 1e-4
    x = spl.spsolve((sp.diags(Cd) + Ll).tocsc(), Cd * data[reg])
    out = np.zeros(nv); out[reg] = x; return out


# pass 1: nearest candidate, heavily smoothed consensus
d0 = np.where(np.abs(np.nan_to_num(cand[:, 0], nan=9)) <= np.abs(np.nan_to_num(cand[:, 1], nan=9)), cand[:, 0], cand[:, 1])
w0 = np.isfinite(d0) & (junction < 0.45)
cons = screened(np.nan_to_num(d0), w0.astype(float), np.full(nv, 8.0))
# pass 2: per vertex, the candidate on the same sheet as its neighbours
dev = np.abs(np.nan_to_num(cand, nan=9) - cons[:, None])
pick = np.argmin(dev, 1)
d = cand[np.arange(nv), pick]
valid = np.isfinite(d) & (dev[np.arange(nv), pick] < 0.012) & (junction < 0.45)
d = np.nan_to_num(d)
for it in range(3):
    cnt = A @ valid.astype(float)
    mean = (A @ (d * valid)) / np.maximum(cnt, 1)
    bad = valid & (cnt >= 2) & (np.abs(d - mean) > 0.005)
    valid &= ~bad
    print('outliers', int(bad.sum()))
print('valid %.1f%% of region' % (100 * valid[reg].mean()))
missing = (~valid).astype(float) * (r > 0.001)
soft = np.clip(smooth(np.maximum(missing, junction), it=P['soft_grow']) * 2.0, 0, 1)
lam_v = P['lam_lo'] + (P['lam_hi'] - P['lam_lo']) * soft + P['lam_nip'] * nip
# data confidence tapers into the fill zone so the transition is smooth (no kink where data stops)
jt = np.clip(smooth(junction, it=P['taper']) * 1.6, 0, 1)
conf = valid.astype(float) * (1 - jt * jt * (3 - 2 * jt)) * (1 - nip * nip * (3 - 2 * nip))
Rt = np.transpose(Rrot, (0, 2, 1))


def build(dd):
    OAx = np.einsum('nij,nj->ni', Rt, dd[:, None] * Nd)
    return SA + OAx, OAx


def tri_n(Pt):
    n = np.cross(Pt[tv[:, 1]] - Pt[tv[:, 0]], Pt[tv[:, 2]] - Pt[tv[:, 0]])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)


treg = (r[tv] > 0.001).any(1)


def folds(Pt):
    """triangles turned more than 75 deg away from a smoothed copy of the same surface (local fold-overs)"""
    Ps = smooth(Pt, it=30)
    n1, a1 = tri_n(Pt), None
    n2 = tri_n(Ps)
    area = np.linalg.norm(np.cross(Pt[tv[:, 1]] - Pt[tv[:, 0]], Pt[tv[:, 2]] - Pt[tv[:, 0]]), axis=1) / 2
    return treg & (area > 2e-7) & (np.einsum('ij,ij->i', n1, n2) < 0.25)


base = int(folds(Pr).sum()); print('fold baseline (original sculpt, arms down):', base)
for it in range(P['fold_iters']):
    dsol = screened(d, conf, lam_v)
    TA_reg, OA = build(dsol)
    wb = np.clip(r / 0.08, 0, 1); wb = wb * wb * (3 - 2 * wb)
    TA_try = wb[:, None] * TA_reg + (1 - wb[:, None]) * Pp
    Od = np.einsum('nij,nj->ni', Rrot, OA)
    Td_try = wb[:, None] * (Sdown + Od) + (1 - wb[:, None]) * Pr
    fa = folds(TA_try); fd = folds(Td_try)
    print('fold pass', it, 'A pose', int(fa.sum()), 'arms down', int(fd.sum()))
    flip = fa | fd
    if flip.sum() <= base: break
    fv = np.zeros(nv); fv[tv[flip].ravel()] = 1
    fv = np.clip(smooth(fv, it=6) * 4, 0, 1)
    lam_v = lam_v * (1 + 9 * fv)
np.save(OUT + '/lam_v.npy', lam_v)
TA_reg = SA + OA
# --- armpit fill keeps Dan's own edge structure. Offsets along converging normals in the hollow would bunch the
# vertices; instead the fill takes Dan's differential coordinates (L x = L SA), pinned to the fitted sculpt around it,
# so the hollow keeps Dan's even spacing and is simply inflated to meet the muscles around it.
jf = np.clip((junction - 0.25) / 0.35, 0, 1); jf = jf * jf * (3 - 2 * jf)
free = np.nonzero((jf > 0.02) & (r > 0.001))[0]; fixed = np.setdiff1d(np.arange(nv), free)
Lg = (sp.diags(deg) - A).tocsr()
Lff = Lg[free][:, free].tocsc(); Lfx = Lg[free][:, fixed]
rhs = (Lg @ SA)[free] - Lfx @ TA_reg[fixed]
lu_fill = spl.splu(Lff)
fill = np.stack([lu_fill.solve(rhs[:, a]) for a in range(3)], 1)
TA_reg[free] = TA_reg[free] + jf[free, None] * (fill - TA_reg[free])
print('ARMPIT FILL %d verts from Dan\'s edge structure' % len(free), flush=True)
tm = np.clip(smooth(junction, it=3) * 1.3, 0, 1) * (r > 0.001) * (1 - jf)
for it in range(P['taubin']):
    TA_reg = TA_reg + (0.55 * tm)[:, None] * (Avg @ TA_reg - TA_reg)
    TA_reg = TA_reg - (0.57 * tm)[:, None] * (Avg @ TA_reg - TA_reg)
OA = TA_reg - SA
wb = np.clip(r / 0.08, 0, 1); wb = wb * wb * (3 - 2 * wb)
# --- fold removal. On sculpt-backed skin: relax along Mr. Color's surface in the arms-down pose and snap back to it.
#     In the armpit fill (no surface to follow): relax the A-pose positions directly.
from scipy.spatial import cKDTree
NPr = c2['NPr']; kdt = cKDTree(Pr)
onsurf = valid & (r > 0.001)


def snap(Q, idx):
    _, j = kdt.query(Q[idx], k=1)
    n = NPr[j]; return Q[idx] - np.einsum('ij,ij->i', Q[idx] - Pr[j], n)[:, None] * n


def grow(mask, n):
    m = mask.astype(float)
    for _ in range(n): m = np.maximum(m, (A @ m > 0).astype(float))
    return m > 0


for it in range(P['relax_iters']):
    TA_now = wb[:, None] * (SA + OA) + (1 - wb[:, None]) * Pp
    Td_reg = Sdown + np.einsum('nij,nj->ni', Rrot, OA)
    Td_now = wb[:, None] * Td_reg + (1 - wb[:, None]) * Pr
    fa = folds(TA_now); fd = folds(Td_now)
    nf = int(fa.sum() + fd.sum())
    if it % 5 == 0 or nf <= base: print('relax', it, 'folds A', int(fa.sum()), 'down', int(fd.sum()))
    if nf <= base: break
    fvd = np.zeros(nv, bool); fvd[tv[fd].ravel()] = True
    fva = np.zeros(nv, bool); fva[tv[fa].ravel()] = True
    md = np.zeros(nv, bool)
    ma = grow(fva | fvd, 4) & (r > 0.001) & (junction > 0.2)
    if md.any():
        lapv = Avg @ Td_reg - Td_reg
        _, j = kdt.query(Td_reg[md], k=1); n = NPr[j]
        tl = lapv[md] - np.einsum('ij,ij->i', lapv[md], n)[:, None] * n
        Td_reg[md] += 0.6 * tl
        Td_reg[md] = snap(Td_reg, np.nonzero(md)[0])
        OA[md] = np.einsum('nji,nj->ni', Rrot[md], Td_reg[md] - Sdown[md])
    if ma.any():
        TAr = SA + OA
        TAr[ma] += 0.6 * ((Avg @ TAr - TAr) - (Avg @ SA - SA))[ma]       # toward Dan's local shape, no bunching
        OA[ma] = TAr[ma] - SA[ma]
TA_reg = SA + OA
TA = wb[:, None] * TA_reg + (1 - wb[:, None]) * Pp
Odown = np.einsum('nij,nj->ni', Rrot, OA)
Tdown = wb[:, None] * (Sdown + Odown) + (1 - wb[:, None]) * Pr
# --- skin slide. Where the arms-down layout is crushed compared with the A pose (the front of the shoulder, where
# lowering the arm folds skin into the armpit crease), the arms-down vertices slide along the sculpt until their
# neighbourhoods have the A pose's shape. The arms-down surface stays the same; only which point of the sculpt each
# vertex carries changes, so painted skin and tattoos no longer tear open when the arm rises.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from color_dan_geometry import Surface, vert_normals


def vstretch(Pa, Pb):
    aa = np.linalg.norm(np.cross(Pa[tv[:, 1]] - Pa[tv[:, 0]], Pa[tv[:, 2]] - Pa[tv[:, 0]]), axis=1)
    ab = np.linalg.norm(np.cross(Pb[tv[:, 1]] - Pb[tv[:, 0]], Pb[tv[:, 2]] - Pb[tv[:, 0]]), axis=1)
    st = np.sqrt(aa / np.maximum(ab, 1e-14))
    return np.bincount(tv.ravel(), weights=np.repeat(st, 3), minlength=nv) / np.maximum(np.bincount(tv.ravel(), minlength=nv), 1)


st0 = vstretch(TA, Tdown)
band = np.clip((st0 - 1.10) / 0.25, 0, 1)
for _ in range(P['slide_grow']): band = np.maximum(band, np.clip(Avg @ band * 1.2, 0, 1))
band *= wb
slide = np.nonzero(band > 0.01)[0]
surf = Surface(Pr, tv)
dA = TA - Avg @ TA                                     # A-pose differential coordinates
onsurf_s = (valid & (junction < 0.3))[slide]
for it in range(P['slide_iters']):
    tgt = Avg @ Tdown + np.einsum('nij,nj->ni', Rrot, dA)
    step = (0.5 * band[slide])[:, None] * (tgt[slide] - Tdown[slide])
    X = Tdown[slide] + step
    if onsurf_s.any():
        idx = np.nonzero(onsurf_s)[0]
        Nn = vert_normals(Tdown, tv)[slide[idx]]
        t_, b_, _ = surf.locate(X[idx], Nq=Nn)
        okk = t_ >= 0
        X[idx[okk]] = surf.point(t_[okk], b_[okk])
    Tdown[slide] = X
st1 = vstretch(TA, Tdown)
m = (r[tv] > 0.5).all(1)
print('SKIN SLIDE %d verts; A/down stretch p99.9 %.2f -> %.2f, max %.2f -> %.2f' % (len(slide), np.quantile(st0[r > .5], .999), np.quantile(st1[r > .5], .999), st0[r > .5].max(), st1[r > .5].max()), flush=True)
mag = np.linalg.norm(OA, axis=1)
print('OFFSET median %.1f mm p95 %.1f max %.1f' % (1e3 * np.median(mag[r > .5]), 1e3 * np.quantile(mag[r > .5], .95), 1e3 * mag.max()))
gap = np.linalg.norm(Tdown - Pr, axis=1)
print('arms-down target vs Mr. Color sculpt at the region rim (r<0.1) p95 %.2f mm' % (1e3 * np.quantile(gap[(r > 0.0) & (r < 0.1)], .95)))
np.savez_compressed(OUT + '/stage2.npz', contact=contact, nip=nip, TA=TA, Tdown=Tdown, r=r, junction=junction, valid=valid, OA=OA, mag=mag, SA=SA, Sdown=Sdown, lam=lam_v)
print('SOLVE DONE')
