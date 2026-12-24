"""Carry Mr. Color's skin maps onto the Dan-structured torso (system Python: numpy, scipy, Pillow).

The rebuilt torso keeps CC4's UV layout, but its vertices now sit at Dan's anatomical places on the body, so the
same UV now covers a different patch of skin. Every texel of the rebuilt region is matched to the point on the
original sculpt it now covers (in the arms-down rest, where the rebuilt surface lies on the original one), and each
map is resampled there. Tattoos, painted muscle shading and highlight masks therefore stay where they were on the
skin. Tangent-space normals are turned with the local UV rotation. Unchanged texels are copied bit for bit.

    python scripts/transfer-color-dan-textures.py            # source maps -> assets/characters/mr-color/hybrid/tex_v3
    python scripts/transfer-color-dan-textures.py --runtime  # reviewed runtime atlases -> artifacts/mr-color-dan-rebuild/tex
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'artifacts/mr-color-dan-rebuild'
CHAR = ROOT / 'assets/characters'
HYB = CHAR / 'mr-color/hybrid/tex'
V1 = CHAR / 'shared/mr-color-v1/tex/out4k'
REPAIR = ROOT / 'artifacts/color-side-repair/mr-color'
TILES = {0: 'Head', 1: 'Body', 2: 'Arm', 3: 'Leg'}
SIZE = 4096

ap = argparse.ArgumentParser()
ap.add_argument('--runtime', action='store_true')
ap.add_argument('--kinds', help='comma list of source maps (default: all)')
ap.add_argument('--out-dir', type=Path, help='destination for source maps (default: hybrid/tex_v3)')
args = ap.parse_args()

z = np.load(WORK / 'stage1.npz'); s2 = np.load(WORK / 'stage2.npz')
Pr = z['Pr'].astype(np.float64); tv = z['tv']; tl = z['tl']; tp = z['tp']; pm = z['pm']; uv = z['uv'].astype(np.float64)
Tdown = s2['Tdown'].astype(np.float64); r = s2['r']
tri_mat = pm[tp]; nv = len(Pr); nt = len(tv)
# CC4 places each material in its own UV tile (u in [k, k+1]); the images wrap, so work in tile-local UVs.
uv = uv.copy(); uv[tl.ravel(), 0] -= np.repeat(tri_mat, 3)
assert uv[:, 0].min() > -0.01 and uv[:, 0].max() < 1.01


# ---------------------------------------------------------------- closest points on the original surface
def closest_on_tri(p, a, b, c):
    """vectorized closest point on triangles (Ericson); returns barycentrics (n,3)"""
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


order = np.argsort(tv.ravel(), kind='stable'); vt = (order // 3).astype(np.int64)
starts = np.searchsorted(tv.ravel()[order], np.arange(nv + 1))
MAXV = int(np.diff(starts).max())
inc = np.full((nv, MAXV), -1, np.int64)
cnt = np.diff(starts)
for k in range(MAXV):
    m = cnt > k; inc[m, k] = vt[starts[:-1][m] + k]
kd = cKDTree(Pr)


def tri_normals(P):
    n = np.cross(P[tv[:, 1]] - P[tv[:, 0]], P[tv[:, 2]] - P[tv[:, 0]])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)


def vert_normals(P):
    n = np.cross(P[tv[:, 1]] - P[tv[:, 0]], P[tv[:, 2]] - P[tv[:, 0]])
    N = np.zeros_like(P)
    for k in range(3):
        for a in range(3): N[:, a] += np.bincount(tv[:, k], weights=n[:, a], minlength=len(P))
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-20)


NT_old = tri_normals(Pr)


def locate(X, k=4, Nq=None):
    """closest point on the original sculpt facing the same way (normals within 70 deg) -> (triangle, barycentric, distance)"""
    k = k if Nq is None else 48
    _, nn = kd.query(X, k=k)
    cand = inc[nn].reshape(len(X), -1)
    best_t = np.full(len(X), -1); best_b = np.zeros((len(X), 3)); best_d = np.full(len(X), np.inf)
    for j in range(cand.shape[1]):
        t = cand[:, j]; ok = t >= 0
        if not ok.any(): continue
        if Nq is not None: ok &= np.einsum('ij,ij->i', NT_old[np.where(ok, t, 0)], Nq) > 0.35
        if not ok.any(): continue
        tt = np.where(ok, t, 0)
        a, b, c = Pr[tv[tt, 0]], Pr[tv[tt, 1]], Pr[tv[tt, 2]]
        bc = closest_on_tri(X, a, b, c)
        q = bc[:, :1] * a + bc[:, 1:2] * b + bc[:, 2:] * c
        d = np.linalg.norm(q - X, axis=1); better = ok & (d < best_d)
        best_d[better] = d[better]; best_t[better] = t[better]; best_b[better] = bc[better]
    return best_t, best_b, best_d


t0 = time.time()
changed_v = r > 0.0005
reg_tris = np.nonzero(changed_v[tv].any(1))[0]
vidx = np.unique(tv[reg_tris])
N_new = vert_normals(Tdown)
vt_old, vb_old, vd = locate(Tdown[vidx], Nq=N_new[vidx])
miss = vt_old < 0
if miss.any():                                          # nothing facing the same way nearby: plain closest point
    t2, b2, d2 = locate(Tdown[vidx][miss]); vt_old[miss] = t2; vb_old[miss] = b2; vd[miss] = d2
v_tile = np.full(nv, -1); v_uv = np.zeros((nv, 2))
v_tile[vidx] = tri_mat[vt_old]
v_uv[vidx] = np.einsum('nk,nkj->nj', vb_old, uv[tl[vt_old]])
print('vertices located: %d, distance to original surface p50 %.2f mm p99 %.2f mm (%.1fs)' % (len(vidx), 1e3 * np.median(vd), 1e3 * np.quantile(vd, .99), time.time() - t0), flush=True)


# ---------------------------------------------------------------- rasterize the region per tile
def raster(tris):
    """texels covered by triangles (in this tile): returns (y, x, tri, bary)"""
    U = uv[tl[tris]]                                   # (n,3,2)
    px = U[..., 0] * SIZE - 0.5; py = (1 - U[..., 1]) * SIZE - 0.5
    x0 = np.floor(px.min(1)).astype(int); x1 = np.ceil(px.max(1)).astype(int)
    y0 = np.floor(py.min(1)).astype(int); y1 = np.ceil(py.max(1)).astype(int)
    span = np.maximum(x1 - x0, y1 - y0) + 1
    out = []
    for lo, hi in ((0, 8), (8, 24), (24, 10 ** 6)):
        sel = np.nonzero((span > lo) & (span <= hi))[0]
        if not len(sel): continue
        S = min(int(span[sel].max()), 400)
        for dy in range(S):
            for dx in range(S):
                X = x0[sel] + dx; Y = y0[sel] + dy
                ok = (X <= x1[sel]) & (Y <= y1[sel]) & (X >= 0) & (Y >= 0) & (X < SIZE) & (Y < SIZE)
                if not ok.any(): continue
                s = sel[ok]; Xo = X[ok].astype(float); Yo = Y[ok].astype(float)
                a = np.stack([px[s, 0], py[s, 0]], 1); b = np.stack([px[s, 1], py[s, 1]], 1); c = np.stack([px[s, 2], py[s, 2]], 1)
                v0 = b - a; v1 = c - a; v2 = np.stack([Xo, Yo], 1) - a
                den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
                with np.errstate(divide='ignore', invalid='ignore'):
                    bb = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den; cc = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
                aa = 1 - bb - cc; e = -1e-6
                inside = (aa >= e) & (bb >= e) & (cc >= e) & np.isfinite(bb)
                if inside.any():
                    out.append((Yo[inside].astype(int), Xo[inside].astype(int), tris[s[inside]], np.stack([aa, bb, cc], 1)[inside]))
    if not out: return np.zeros(0, int), np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3))
    y, x, t, b = (np.concatenate([o[i] for o in out]) for i in range(4))
    # one entry per texel (a texel on a shared edge keeps the first triangle)
    key = y * SIZE + x; _, first = np.unique(key, return_index=True)
    return y[first], x[first], t[first], b[first]


maps = {}
for tile in (1, 2):
    tris = reg_tris[tri_mat[reg_tris] == tile]
    y, x, t, b = raster(tris)
    cv = tv[t]                                         # corner vertices
    ct = v_tile[cv]; cu = v_uv[cv]                     # corner old tile / old uv
    spread = np.max(np.linalg.norm(cu[:, :, None, :] - cu[:, None, :, :], axis=-1).reshape(len(t), -1), 1)
    good = (ct[:, 0] == ct[:, 1]) & (ct[:, 1] == ct[:, 2]) & (spread < 0.012) & (ct[:, 0] >= 0)
    old_tile = np.where(good, ct[:, 0], -1); old_uv = np.einsum('nk,nkj->nj', b, cu)
    bad = np.nonzero(~good)[0]
    if len(bad):
        X = np.einsum('nk,nkj->nj', b[bad], Tdown[cv[bad]])
        Nx = np.einsum('nk,nkj->nj', b[bad], N_new[cv[bad]]); Nx /= np.linalg.norm(Nx, axis=1, keepdims=True) + 1e-20
        tt, bb, _ = locate(X, Nq=Nx)
        m2 = tt < 0
        if m2.any():
            t2, b2, _ = locate(X[m2]); tt[m2] = t2; bb[m2] = b2
        old_tile[bad] = tri_mat[tt]; old_uv[bad] = np.einsum('nk,nkj->nj', bb, uv[tl[tt]])
    # rotation of the UV frame (new -> old), per triangle, for tangent-space normals
    tri_u = uv[tl[t]]; e1 = tri_u[:, 1] - tri_u[:, 0]; e2 = tri_u[:, 2] - tri_u[:, 0]
    o1 = cu[:, 1] - cu[:, 0]; o2 = cu[:, 2] - cu[:, 0]
    Nm = np.stack([e1, e2], 2); Om = np.stack([o1, o2], 2)
    with np.errstate(all='ignore'):
        J = Om @ np.linalg.pinv(Nm)
    ang = np.arctan2(J[:, 1, 0] - J[:, 0, 1], J[:, 0, 0] + J[:, 1, 1]); ang[~good | ~np.isfinite(ang)] = 0
    same = (old_tile == tile) & (np.abs(old_uv[:, 0] - ((x + 0.5) / SIZE)) < 0.5 / SIZE) & (np.abs(old_uv[:, 1] - (1 - (y + 0.5) / SIZE)) < 0.5 / SIZE)
    maps[tile] = dict(y=y, x=x, tile=old_tile, uv=old_uv, ang=ang, same=same)
    print('%s: %d texels remapped (%d by surface search, %d unchanged); cross-tile %s; |rotation| p95 %.1f deg' % (
        TILES[tile], len(y), len(bad), int(same.sum()), {TILES[k]: int(v) for k, v in zip(*np.unique(old_tile[old_tile != tile], return_counts=True))},
        math.degrees(np.quantile(np.abs(ang), .95))), flush=True)


# coverage of every UV island per tile (for re-padding)
def coverage(tile):
    tris = np.nonzero(tri_mat == tile)[0]
    y, x, _, _ = raster(tris)
    m = np.zeros((SIZE, SIZE), bool); m[y, x] = True
    return m


cover = {tile: coverage(tile) for tile in (1, 2)}


def load(path):
    if path is None: return None
    im = Image.open(path); mode = im.mode
    return np.asarray(im).astype(np.float32), mode


def sample(img, u, v):
    """bilinear, wrapping texel centres; img (H,W,C)"""
    H, W = img.shape[:2]
    fx = u * W - 0.5; fy = (1 - v) * H - 0.5
    x0 = np.floor(fx).astype(int); y0 = np.floor(fy).astype(int); ax = (fx - x0)[:, None]; ay = (fy - y0)[:, None]
    x0c = np.clip(x0, 0, W - 1); x1c = np.clip(x0 + 1, 0, W - 1); y0c = np.clip(y0, 0, H - 1); y1c = np.clip(y0 + 1, 0, H - 1)
    return (img[y0c, x0c] * (1 - ax) * (1 - ay) + img[y0c, x1c] * ax * (1 - ay) + img[y1c, x0c] * (1 - ax) * ay + img[y1c, x1c] * ax * ay)


def remap(sources, dest_dir, kind):
    """sources: {tile_id: path or None (white)}; writes the Body and Arm results"""
    imgs = {}
    for k, p in sources.items():
        if p is None: continue
        a, mode = load(p)
        if a.ndim == 2: a = a[..., None]
        imgs[k] = (a, mode, p)
    report = {}
    for tile in (1, 2):
        if tile not in imgs: continue
        base, mode, path = imgs[tile]; out = base.copy(); M = maps[tile]
        sel = ~M['same']
        y, x = M['y'][sel], M['x'][sel]; ot = M['tile'][sel]; ou = M['uv'][sel]
        vals = np.zeros((len(y), base.shape[2]), np.float32)
        for k in np.unique(ot):
            m = ot == k
            src = imgs.get(int(k))
            if src is None:
                vals[m] = 255.0                    # a tile without this map (e.g. no head tattoo) reads as neutral
                continue
            vals[m] = sample(src[0], ou[m, 0], ou[m, 1])[:, :base.shape[2]]
        if kind == 'normal':
            n = vals[:, :2] / 127.5 - 1; a = -M['ang'][sel]
            c, s = np.cos(a), np.sin(a)
            vals[:, 0] = (c * n[:, 0] - s * n[:, 1] + 1) * 127.5; vals[:, 1] = (s * n[:, 0] + c * n[:, 1] + 1) * 127.5
        out[y, x] = vals
        # re-pad island edges next to changed texels from the nearest covered texel
        touched = np.zeros((SIZE, SIZE), bool); touched[y, x] = True
        near = ndimage.binary_dilation(touched, iterations=16) & ~cover[tile]
        _, (iy, ix) = ndimage.distance_transform_edt(~cover[tile], return_indices=True)
        out[near] = out[iy[near], ix[near]]
        res = np.clip(np.round(out), 0, 255).astype(np.uint8)
        if res.shape[2] == 1: res = res[..., 0]
        dest = dest_dir / Path(path).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(res, mode=mode if mode in ('RGB', 'RGBA', 'L') else None).save(dest, optimize=False, compress_level=6)
        report[str(dest.relative_to(ROOT))] = int(len(y))
        print('  wrote', dest.relative_to(ROOT), len(y), 'texels', flush=True)
    return report


summary = {}
if args.runtime:
    out = WORK / 'tex'
    for kind, name, nk in (('color', 'seamless', None), ('normal', 'side-normals', 'normal')):
        src = {1: REPAIR / f'MrColor-Body-{name}.png', 2: REPAIR / f'MrColor-Arm-{name}.png'}
        summary[name] = remap(src, out, nk or kind)
else:
    out = (args.out_dir.resolve() if args.out_dir else CHAR / 'mr-color/hybrid/tex_v3')
    def tile_paths(kind):
        if kind == 'base': return {0: HYB / 'Head_base.png', 1: HYB / 'Body_base.png', 2: HYB / 'Arm_base.png', 3: HYB / 'Leg_base_feet.png'}
        if kind == 'tattoo': return {0: None, 1: HYB / 'Body_tattoo.png', 2: HYB / 'Arm_tattoo.png', 3: HYB / 'Leg_tattoo.png'}
        if kind == 'rough': return {0: HYB / 'Head_rough.png', 1: HYB / 'Body_rough.png', 2: HYB / 'Arm_rough.png', 3: HYB / 'Leg_rough_feet.png'}
        if kind == 'bump': return {0: HYB / 'Head_bump.png', 1: HYB / 'Body_bump.png', 2: HYB / 'Arm_bump.png', 3: HYB / 'Leg_bump_feet.png'}
        if kind == 'nrm': return {0: V1 / 'Head_nrm.png', 1: V1 / 'Body_nrm.png', 2: HYB / 'Arm_nrm.png', 3: HYB / 'Leg_nrm_feet.png'}
        return {k: V1 / f'{TILES[k]}_{kind}.png' for k in range(4)}
    for kind in (args.kinds.split(',') if args.kinds else ('base', 'tattoo', 'rough', 'bump', 'nrm', 'm0', 'm1', 'm2', 'm3', 'm4', 'red', 'x0', 'x1', 'x2', 'xred')):
        print(kind, flush=True)
        summary[kind] = remap(tile_paths(kind), out, 'normal' if kind == 'nrm' else 'color')
if not args.kinds: (WORK / ('textures-runtime.json' if args.runtime else 'textures-source.json')).write_text(json.dumps(summary, indent=1))
print('TEXTURES DONE %.0fs' % (time.time() - t0))
