"""Texture tools for the Color dancers' body maps, used by repair-color-hidden-skin.py.

A body is one mesh painted over several UV tiles (Head, Body, Arm, Leg). Whatever must agree on both sides of a seam
between two tiles (a skin tone, a garment's outline) is worked out per vertex of the mesh, where it has one value,
and only then drawn into each tile. Whatever is fine detail (pores, mottling, prints) stays in the tile's own texels.
"""
import os
import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def smoothstep(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def read(path, flags=cv2.IMREAD_UNCHANGED):
    img = cv2.imread(str(path), flags); assert img is not None, path
    return img


def save(path, img):
    """Write a map under another name, then rename it: an export running meanwhile never finds it missing or half written."""
    tmp = path.with_name(path.stem + '.writing' + path.suffix)
    assert cv2.imwrite(str(tmp), img), tmp
    os.replace(tmp, path)


def ellipse(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def grow(mask, radius):
    return cv2.dilate(mask.astype(np.uint8), ellipse(radius)).astype(bool)


def shrink(mask, radius):
    return cv2.erode(mask.astype(np.uint8), ellipse(radius)).astype(bool)


# ---------------------------------------------------------------------------------------------------------------- texels
class Chart:
    """One UV tile of the mesh: for every texel inside an island, its triangle and where in the triangle it lies."""

    def __init__(self, size, uv, tris):
        """uv (m,3,2): the tile's triangles in UV space (0..1, v up); tris (m,3): their vertices in the mesh."""
        self.size = size; px = (uv * [size, size]).astype(np.float32); px[..., 1] = size - px[..., 1]
        tid = np.full((size, size), -1, np.int32); fixed = np.round((px - .5) * 16).astype(np.int32)
        for k in range(len(fixed)): cv2.fillConvexPoly(tid, fixed[k], k, lineType=cv2.LINE_8, shift=4)
        self.cover = tid >= 0; self.ys, self.xs = np.nonzero(self.cover); self.tri = tid[self.ys, self.xs]; del tid
        self.w = np.empty((len(self.tri), 3), np.float32)
        for s in range(0, len(self.tri), 1 << 21):
            e = s + (1 << 21); a, b, c = (px[self.tri[s:e], k] for k in range(3)); x = self.xs[s:e] + .5; y = self.ys[s:e] + .5
            den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1]); den = np.where(np.abs(den) < 1e-9, 1e-9, den)
            w0 = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / den
            w1 = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / den
            w = np.clip(np.stack([w0, w1, 1 - w0 - w1], 1), -.5, 1.5); self.w[s:e] = w / w.sum(1, keepdims=True)
        self.verts = tris[self.tri].astype(np.int32)

    def draw(self, values, fill=0.0):
        """Per-vertex values (n,) or (n,k), interpolated over the islands -> (size, size[, k]) float32."""
        v = np.asarray(values, np.float32); flat = v.ndim == 1; v = v[:, None] if flat else v
        out = np.full((self.size, self.size, v.shape[1]), fill, np.float32)
        for s in range(0, len(self.tri), 1 << 21):
            e = s + (1 << 21); out[self.ys[s:e], self.xs[s:e]] = (self.w[s:e, :, None] * v[self.verts[s:e]]).sum(1)
        return out[..., 0] if flat else out

    def faces(self, flag):
        """A flag per triangle of this tile -> the texels of the flagged triangles."""
        out = np.zeros((self.size, self.size), bool); out[self.ys, self.xs] = flag[self.tri]; return out


def island(size, uv):
    """Texels inside the triangles uv (m,3,2)."""
    px = uv * [size, size]; px[..., 1] = size - px[..., 1]
    mask = np.zeros((size, size), np.uint8); cv2.fillPoly(mask, list(np.round(px).astype(np.int32)), 1)
    return mask.astype(bool)


def nearest(valid):
    """For every texel: the distance to the nearest texel where `valid` holds, and that texel's flat index."""
    dist, label = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    return dist, np.flatnonzero(valid)[label - 1]


def pad(img, inside, reach=24):
    """Carry an island's texels out into the gutter (nearest texel), so filtering at its edge reads the island."""
    dist, index = nearest(inside); put = np.flatnonzero(~inside & (dist <= reach))
    flat = img.reshape(len(index.ravel()), -1); flat[put] = flat[index.ravel()[put]]
    return img


def normblur(img, mask, sigma):
    """Gaussian average of img over the texels of `mask` only, and the share of the mask in each neighbourhood."""
    m = mask.astype(np.float32); share = cv2.GaussianBlur(m, (0, 0), sigma)
    total = cv2.GaussianBlur(img * (m[..., None] if img.ndim == 3 else m), (0, 0), sigma)
    return total / np.maximum(share[..., None] if img.ndim == 3 else share, 1e-4), share


def mirror_fill(detail, valid, want):
    """Detail for texels that have none of their own: each takes the detail found at its mirror image in the nearest
    texel of `valid`, so the texture of the skin beside a patch runs on into it without a join. Deep in a wide patch
    the mirror image is taken at a shorter reach; returns the filled detail and where a mirror image was found."""
    h, w = valid.shape; dist, index = nearest(valid); ys, xs = np.nonzero(want & ~valid); out = detail.copy()
    by, bx = np.divmod(index[ys, xs], w); found = np.zeros(len(ys), bool)
    for reach in (1.0, .6, .35, .15):
        todo = ~found
        if not todo.any(): break
        ry = np.clip(np.round(by[todo] + reach * (by[todo] - ys[todo])).astype(np.int64), 0, h - 1)
        rx = np.clip(np.round(bx[todo] + reach * (bx[todo] - xs[todo])).astype(np.int64), 0, w - 1)
        ok = valid[ry, rx]; at = np.flatnonzero(todo)[ok]
        out[ys[at], xs[at]] = detail[ry[ok], rx[ok]]; found[at] = True
    rest = ~found; out[ys[rest], xs[rest]] = detail[by[rest], bx[rest]]
    got = np.zeros((h, w), bool); got[ys, xs] = True
    return out, got


def swatch_fill(filled, detail, valid, want, size=192, least=30000, search=420):
    """Detail for the large patches among `want`. Mirroring works for a rim a few texels deep; in a patch as wide as an
    armpit it sets every vein and fold of the skin beside it against its own mirror image, and any band of tone turns
    into a pattern. Each large patch instead gets plain grain: the finest detail only (pores), as strong and as coarse
    as in one swatch of sound skin nearby (the one with the usual strength and the fewest lines) but with nothing of the
    swatch's own layout left in it: the swatch's spectrum with its phases drawn afresh, which also tiles without a
    join. `filled`: detail with the patches mirror-filled (kept for the small ones); `detail`: the source's; `valid`:
    where that is sound. Returns the detail and the number of patches given grain."""
    out = filled; whole_log = np.log(np.clip(detail, .2, 5)).astype(np.float32); grain = whole_log - cv2.GaussianBlur(whole_log, (0, 0), 6); done = 0
    grey = grain.mean(2); ok = valid.astype(np.float32); rng = np.random.default_rng(7); window = np.outer(np.hanning(size), np.hanning(size))
    box = lambda img: cv2.boxFilter(img, -1, (size, size), normalize=True, borderType=cv2.BORDER_CONSTANT)
    whole = box(ok) > .999; strength = np.sqrt(box(grey * grey * ok)); peak = np.sqrt(np.sqrt(box((grey * ok) ** 4)))
    count, label, stats, _ = cv2.connectedComponentsWithStats(want.astype(np.uint8))
    for k in range(1, count):
        x, y, w, h, texels = stats[k]
        if texels < least: continue
        y0, y1, x0, x1 = max(y - search, 0), min(y + h + search, want.shape[0]), max(x - search, 0), min(x + w + search, want.shape[1])
        cy, cx = np.nonzero(whole[y0:y1:16, x0:x1:16]); cy = cy * 16 + y0; cx = cx * 16 + x0
        if not len(cy): continue
        e = strength[cy, cx]; p = peak[cy, cx]; usual = np.median(e); fair = (e > .8 * usual) & (e < 1.25 * usual)
        if not fair.any(): continue
        best = np.flatnonzero(fair)[np.argmin((p / np.maximum(e, 1e-6))[fair])]
        sy, sx = cy[best] - size // 2, cx[best] - size // 2; swatch = grain[sy:sy + size, sx:sx + size].astype(np.float64)
        phases = np.exp(1j * np.angle(np.fft.fft2(rng.standard_normal((size, size)))))        # one draw for all channels: the grain keeps its colour
        fresh = np.stack([np.fft.ifft2(np.fft.fft2((swatch[..., j] - swatch[..., j].mean()) * window) * phases).real for j in range(3)], 2)
        fresh *= swatch.std() / max(fresh.std(), 1e-9)
        tiled = np.exp(fresh[np.arange(h) % size][:, np.arange(w) % size]).astype(np.float32); here = label[y:y + h, x:x + w] == k
        out[y:y + h, x:x + w][here] = tiled[here]; done += 1
    return out, done


def remove_specks(img, largest=600):
    """Take stray dabs of another colour out of a skin map: small spots that are bluer than they are green (skin never
    is), painted over from the skin round them. Changes `img` (BGR, 0..1) in place; returns how many spots."""
    odd = (img[..., 0] > img[..., 1] + .047) & (img[..., 2] > img[..., 1] + .11)
    count, label, stats, _ = cv2.connectedComponentsWithStats(grow(odd, 2).astype(np.uint8)); done = 0
    for k in range(1, count):
        x, y, w, h, texels = stats[k]
        if texels > largest: continue
        y0, y1, x0, x1 = max(y - 12, 0), y + h + 12, max(x - 12, 0), x + w + 12
        part = np.clip(img[y0:y1, x0:x1] * 255 + .5, 0, 255).astype(np.uint8); spot = grow(label[y0:y1, x0:x1] == k, 2).astype(np.uint8)
        img[y0:y1, x0:x1] = np.where(spot[..., None] > 0, cv2.inpaint(part, spot, 4, cv2.INPAINT_TELEA).astype(np.float32) / 255, img[y0:y1, x0:x1]); done += 1
    return done


def cloth_texels(base, level, largest_print):
    """Texels of black cloth painted into a skin map, and the prints (logos) on it. Cloth is what is darker than
    `level` in its brightest channel; bright islands in it smaller than `largest_print` texels are prints if they are
    grey and flecks of skin if they are skin-coloured, and both count as cloth."""
    dark = cv2.GaussianBlur(base, (0, 0), 1.2).max(2) < level
    count, label, stats, _ = cv2.connectedComponentsWithStats((~dark).astype(np.uint8), connectivity=4)
    small = stats[:, cv2.CC_STAT_AREA] < largest_print; small[0] = False       # label 0 is the cloth itself
    tint = np.bincount(label.ravel(), weights=(base.max(2) - base.min(2)).ravel(), minlength=count) / np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
    return dark | small[label], (small & (tint < .06))[label]


# -------------------------------------------------------------------------------------------------------------- vertices
def rings(A, mask, count):
    """`mask` grown by `count` rings of neighbours."""
    mask = mask.copy()
    for _ in range(count): mask |= A @ mask.astype(float) > 0
    return mask


def feather(lap, mask, spread=3, soften=6):
    """A 0..1 weight that is 1 on `mask` and falls off over a few rings of vertices around it."""
    w = rings(lap.A, mask > .5, spread).astype(float); w = np.maximum(w, mask)
    for _ in range(soften): w = .5 * w + .5 * (lap.Avg @ w)
    return np.maximum(smoothstep(w), mask)


def screened(L, area, fixed, values, reach):
    """A field that takes `values` on the vertices `fixed` and dies away from them over about `reach` metres
    (zero far away), smooth in between: (L + area / reach^2) x = 0."""
    n = L.shape[0]; out = np.zeros((n,) + values.shape[1:]); out[fixed] = values
    free = np.flatnonzero(~fixed); held = np.flatnonzero(fixed)
    if not len(held): return out
    M = (L + sp.diags(area / reach ** 2)).tocsr(); solve = spla.factorized(M[free][:, free].tocsc()); B = M[free][:, held]
    v = values.reshape(len(held), -1); x = np.stack([solve(-(B @ v[:, k])) for k in range(v.shape[1])], 1)
    out[free] = x.reshape((len(free),) + values.shape[1:])
    return out


def garment_outline(g, P, F, lap, L, area, share, wide, seen, guessed):
    """Redraw a painted garment's outline as a smooth curve on the body's surface.

    share: per vertex, how much of the paint around it is cloth (0..1); wide: the same over a wider neighbourhood;
    seen: vertices the garment's tiles cover; guessed: how far the sculpt hid the skin there (0..1).
    Where the share is diffused over the surface, its half-way line is the old outline with everything finer than
    `smooth` ironed out: scallops go, flecks go, straps and corners stay. The share is made the same on the body's two
    sides first. Returns per vertex `inside` (metres inside the outline along the surface; negative is skin), `zone`
    (the band round the outline that is repainted), `stained` (zone skin whose tone the paint cannot give: it was
    cloth or stands beside it), `cut` (zone cloth well inside the garment, which no skin tone may cross) and
    `member` (inside the new outline)."""
    n = len(P); A = lap.A
    # the garment: one large patch of cloth, the highest or the lowest on the body
    ci = np.where(seen & (share > .5))[0]
    count, label = connected_components(A[ci][:, ci], directed=False)
    large = np.where(np.bincount(label) > 400)[0]; height = [P[ci[label == k], 2].mean() for k in large]
    patch = np.zeros(n, bool); patch[ci[label == large[np.argmax(height) if g['pick'] == 'highest' else np.argmin(height)]]] = True
    rim = (patch & (A @ (~patch).astype(float) > 0)) | (~patch & (A @ patch.astype(float) > 0))
    ends = lap.e[rim[lap.e].any(1)]; span = float(np.median(np.linalg.norm(P[ends[:, 0]] - P[ends[:, 1]], axis=1)))
    zone = rings(A, rim, int(np.ceil(3.5 * g['smooth'] / span))) & seen
    # the same garment on both sides: each vertex's share, and how far it was hidden, meet their mirror image half way
    # (before the diffusion, which then irons out what the nearest mirrored vertex is off by)
    gap, twin = cKDTree(P).query(P * [-1, 1, 1]); match = 1 - smoothstep((gap - .003) / .005)
    u = share + .5 * match * (share[twin] - share); guessed = guessed + .5 * match * (guessed[twin] - guessed)
    # diffusion of the cloth share over the surface (four implicit steps: close to a Gaussian of width `smooth`).
    # Where the sculpt hid the skin the outline was a guess, and is ironed at `guess` times that width.
    reach = sp.diags(1 + (g['guess'] - 1) * np.clip(guessed, 0, 1)); pull = reach @ (sp.diags(L.diagonal()) - L) @ reach
    Lg = (sp.diags(np.asarray(pull.sum(1)).ravel()) - pull).tocsr()
    fi = np.where(zone)[0]; bi = np.where(~zone)[0]; t = g['smooth'] ** 2 / 2 / 4
    step = spla.factorized((sp.diags(area[fi]) + t * Lg[fi][:, fi]).tocsc()); held = t * (Lg[fi][:, bi] @ u[bi])
    for _ in range(4): u[fi] = step(area[fi] * u[fi] - held)
    member = u > .5
    # how far each vertex lies inside the outline, in metres along the surface: the share over its slope. One value a
    # vertex, so the outline is the same line on both sides of a seam between two tiles.
    e1 = P[F[:, 1]] - P[F[:, 0]]; e2 = P[F[:, 2]] - P[F[:, 0]]; nrm = np.cross(e1, e2); twice = np.maximum(np.linalg.norm(nrm, axis=1), 1e-20)
    grad = (np.cross(nrm, e1) * (u[F[:, 2]] - u[F[:, 0]])[:, None] - np.cross(nrm, e2) * (u[F[:, 1]] - u[F[:, 0]])[:, None]) / twice[:, None] ** 2
    steep = np.linalg.norm(grad, axis=1); slope = np.zeros(n); total = np.zeros(n)
    for k in range(3): np.add.at(slope, F[:, k], steep * twice); np.add.at(total, F[:, k], twice)
    slope /= np.maximum(total, 1e-20)
    for _ in range(4): slope = .5 * slope + .5 * (lap.Avg @ slope)
    inside = (u - .5) / np.maximum(slope, 2.0)
    near = (member & (A @ (~member).astype(float) > 0)) | (~member & (A @ member.astype(float) > 0))
    cut = zone & member & ~rings(A, near, 2)
    # skin the old cloth stained: what was cloth, and what stands within `stain` metres of it
    stained = zone & ~cut & (rings(A, seen & (share > .3), int(np.ceil(g['stain'] / span))) | (wide > .01))
    moved = zone & (member != (share > .5))
    print('  %s: outline redrawn through %d vertices (%.1f mm apart), %d change side; %d skin vertices retoned' % (
        g['name'], int(zone.sum()), 1e3 * span, int(moved.sum()), int((stained & ~member).sum())))
    return dict(inside=inside, zone=zone, cut=cut, stained=stained, member=member)


def paint_garment(g, base, old, printed, skin, inside, band, flat):
    """One tile of a garment repainted to its new outline.

    base: source map; old: its cloth texels; printed: the prints on them; skin: the finished skin layer (drawn under
    the old cloth too); inside: metres inside the outline, drawn per texel; band: texels of the repainted band;
    flat: the cloth's colour.
    Returns the tile's band composited (elsewhere `skin`), the cloth cover (0..1) and the share of source cloth kept."""
    # (nothing here is filtered across texels: a filter reads one-sidedly at an island's edge, and would step the
    # outline where it crosses from one tile to the next)
    alpha = (np.clip(.5 + inside / g['edge'], 0, 1) * band)[..., None]
    if g['cloth'] == 'flat':
        # one flat colour, with the darker line the source draws just inside the hem drawn again along the new hem
        # (the old one would be left as stray arcs in the cloth); prints are kept, with their soft edge
        kept = cv2.GaussianBlur(grow(printed, 4).astype(np.float32), (0, 0), 1.5)[..., None]
    else:
        # the source's cloth where it was as dark as the cloth is (seams and folds are painted on it), less its frayed rim
        kept = cv2.GaussianBlur(shrink(old & (base.max(2) < 1.4 * flat.max()), g['rim']).astype(np.float32), (0, 0), 2)[..., None]
    cloth = (base * kept + flat * (1 - kept)) * (1 - g['stitch'] * np.exp(-((inside / g['edge'] - .85) / .5) ** 2))[..., None]
    return np.where(band[..., None], skin * (1 - alpha) + cloth * alpha, skin), alpha, kept


def seam_match(F, tri_mat, slots, tone, energy, ok, lap, L, area, reach):
    """Make the tiles agree where they meet. Two tiles painted at different times differ along their seam in tone and
    in how strongly the skin is mottled; each is brought half way to the other at the seam, the change dying away
    into the tile over `reach` metres.

    tone[slot] (n,3), energy[slot] (n,), ok[slot] (n,) bool: per vertex, the tile's own low-frequency skin tone, the
    strength of its fine detail and whether both can be trusted there. Returns per slot `gain` (n,3: log of the factor
    for the tone) and `power` (n,: exponent for the detail, 1 = unchanged)."""
    n = lap.A.shape[0]; member = {s: np.zeros(n, bool) for s in slots}
    for s in slots: member[s][F[tri_mat == s].ravel()] = True
    gain = {s: np.zeros((n, 3)) for s in slots}; power = {s: np.ones(n) for s in slots}
    for i, a in enumerate(slots):
        for b in slots[i + 1:]:
            seam = member[a] & member[b] & ok[a] & ok[b]
            if seam.sum() < 8: continue
            step = .5 * (np.log(tone[b][seam] + .01) - np.log(tone[a][seam] + .01))        # a's half of the way to b
            rough = .5 * (np.log(energy[b][seam] + 1e-4) - np.log(energy[a][seam] + 1e-4))
            # along the seam the measurements are noisy (mottling): average each with its neighbours on the seam
            idx = np.flatnonzero(seam); As = lap.A[idx][:, idx]; deg = np.maximum(np.asarray(As.sum(1)).ravel(), 1)
            for _ in range(6): step = .5 * step + .5 * (As @ step) / deg[:, None]; rough = .5 * rough + .5 * (As @ rough) / deg
            rough = np.clip(rough, -.7, .7)
            for s, sign in ((a, 1), (b, -1)):
                inner = np.flatnonzero(member[s]); fixed = seam[inner]; Ls = L[inner][:, inner]
                gain[s][inner] += screened(Ls, area[inner], fixed, sign * step, reach)
                power[s][inner] *= np.exp(screened(Ls, area[inner], fixed, sign * rough[:, None], reach)[:, 0])
            print('  seam %d/%d: %d vertices, tone step %.1f%% (most %.1f%%), detail strength ratio %.2f' % (
                a, b, int(seam.sum()), 100 * np.abs(np.expm1(2 * step)).mean(), 100 * np.abs(np.expm1(2 * step)).max(), float(np.exp(2 * rough).mean())))
    return gain, power


def keep_ink(ink, patch, share=.5, apart=14):
    """Tattoo ink (a multiply layer, white where there is none) on skin that was repainted (`patch`, 0..1).
    Artwork that lies mostly on sound skin is kept whole, strokes and all, where it runs on into the patch; a piece
    that lies mostly inside the patch (a fragment the sculpt projected across the gap between arm and body) is taken
    out whole. Nothing is faded part of the way, so no stroke ends in a smear. Pieces closer than `apart` texels
    belong to one artwork."""
    marked = ink.min(2) < .92
    count, label = cv2.connectedComponents(grow(marked, apart).astype(np.uint8))
    area = np.bincount(label[marked], minlength=count); lost = np.bincount(label[marked], weights=(patch[marked] > .5).astype(float), minlength=count)
    drop = (lost > share * np.maximum(area, 1)) & (area > 0); drop[0] = False
    out = ink.copy(); out[drop[label]] = 1.0
    return out, int(drop.sum()), int((area > 0).sum())
