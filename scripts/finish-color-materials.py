"""Bake metric sportswear trim, PBR response and detail into the supplied GLBs.

Use after finish-color-rig.py. No changes to the body UVs, rest mesh or facial animation.
The seam field lives on the welded surface, so adjoining texture sets share the same hem.
"""

import sys

import cv2
import numpy as np
from color_finish import ROOT, WORK, Actor, laplace, norm, put, step
from color_maps import Chart, nearest
from color_tangents import tangents
from scipy.spatial import cKDTree

cv2.setNumThreads(6)


def color(v):
    return np.clip(np.rint(v), 0, 255).astype(np.uint8)


def load(g, i):
    return cv2.imdecode(np.frombuffer(g.view_bytes(g.gltf["images"][i]["bufferView"]), np.uint8), -1)


def bake(g, i, data):
    ok, buf = cv2.imencode(
        ".png",
        data,
        [cv2.IMWRITE_PNG_COMPRESSION, 4, cv2.IMWRITE_PNG_STRATEGY, cv2.IMWRITE_PNG_STRATEGY_FILTERED],
    )
    assert ok
    g.gltf["images"][i].update(bufferView=g.add_view(buf.tobytes()), mimeType="image/png")


def create(g, name, data):
    i = len(g.gltf["images"])
    g.gltf["images"].append({"name": name})
    bake(g, i, data)
    g.gltf["textures"].append({"source": i})
    return len(g.gltf["textures"]) - 1


def uv_coords(a, i):
    return a.g.accessor(a.ps[i]["attributes"]["TEXCOORD_0"]) - [i, 0]


def textile(a):
    # Extract the original garment boundaries from the roughness channel (tattoos
    # can be as dark as the cloth). The white screen print belongs to the fabric.
    a.weld()
    vertices, signs, cuts = [], [], []
    for i in range(4):
        uv = uv_coords(a, i)
        rough = load(a.g, i * 3 + 2)[:, :, 1]
        cloth = (rough > 177).astype(np.uint8)
        if a.who == "ms-color" and i == 1:
            cloth[633:853, 1780:2310] = 1
            cloth[2880:3032, 2450:2570] = 1

        def test(q, cloth=cloth):
            return cloth[(q[:, 1] * 4096).astype(int) % 4096, (q[:, 0] * 4096).astype(int) % 4096] > 0

        flag = test(uv)
        vertices.append(a.welded[a.slice(i)])
        signs.append(flag)
        if not flag.any():
            continue
        face = a.g.accessor(a.ps[i]["indices"]).reshape(-1, 3)
        edges = np.vstack((face[:, [0, 1]], face[:, [1, 2]], face[:, [2, 0]]))
        l, r = edges[flag[edges[:, 0]] & ~flag[edges[:, 1]]].T
        t = np.full((len(l), 1), 0.5)
        for k in range(7):
            hit = test(uv[l] + t * (uv[r] - uv[l]))
            t += np.where(hit, 1.0, -1.0)[:, None] * 0.25 * 0.5**k
        p = a.P[a.slice(i)]
        cuts.append(p[l] + t * (p[r] - p[l]))
    votes = np.bincount(np.concatenate(vertices), np.concatenate(signs) * 2.0 - 1, minlength=len(a.p))
    distance = cKDTree(np.vstack(cuts)).query(a.p)[0] * np.where(votes > 0, 1, -1)
    lap = laplace(len(a.p), a.edges, 1 / np.maximum(a.length, 0.0005))
    for _ in range(5):
        distance += 0.34 * (lap @ distance)
    return distance[a.welded].astype("f") * 1000


def bump(height, scale):
    # Texture rows increase downward, tangent-space y points up.
    u = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3, scale=-scale / 8)
    v = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3, scale=scale / 8)
    return color(norm(np.stack((np.ones_like(u), v, u), 2)) * 127.5 + 127.5)


def pores(g, i, mask, base, nrm, rough, female):
    # Blend band-limited fine bump into sparse/smooth regions, with a correlated
    # low frequency response to break up flat constant specular highlights.
    rng = np.random.default_rng(217 + i)
    size = len(base)
    grain = rng.standard_normal((192, 192), dtype="f")
    tile = cv2.GaussianBlur(grain, (5, 5), 0.78)
    tile -= cv2.GaussianBlur(tile, (11, 11), 2.2)
    tile *= 1 / max(tile.std(), 1e-6)
    dy, dx = np.gradient(tile)
    broad = cv2.resize(
        rng.standard_normal((128, 128), dtype="f"), (size, size), interpolation=cv2.INTER_CUBIC
    )
    for y in range(0, size, 192):
        row = slice(y, y + 192)
        m = mask[row]
        if not m.any():
            continue
        ny = len(m)

        def pattern(t, ny=ny):
            return np.tile(t[:ny], (1, 1 + size // 192))[:, :size]

        field = pattern(tile)
        # Keep the strength of existing normals, including nail and tattoo detail.
        strength = 5.1 if female else 2.6
        for k, channel in [(2, dx), (1, -dy)]:
            part = nrm[row, :, k]
            part[m] = color(part[m] + strength * pattern(channel)[m])
        r = rough[row, :, 1]
        r[m] = color(0.65 * r[m] + 0.35 * (142 if female else 139) + broad[row][m] * 3 + field[m] * 1.65)
        if female:
            pigment = color(base[row, :, :3].astype("f") + (0.97 * field + 0.7 * broad[row])[..., None])
            base[row, :, :3][m] = pigment[m]


def garment(a, i, sd):
    g = a.g
    female = a.who == "ms-color"
    nr, base, mr = [load(g, 3 * i + k) for k in range(3)]
    assert base.shape[:2] == (4096, 4096)
    dist = sd[a.slice(i)]
    pr = a.ps[i]
    f = g.accessor(pr["indices"]).reshape(-1, 3)
    if dist.max() > 0:
        uv = uv_coords(a, i).copy()
        uv[:, 1] = 1 - uv[:, 1]
        f = f[dist[f].max(1) > -28]
        chart = Chart(len(base), uv[f], f)
        p = a.P[a.slice(i)].astype("f") * 1000
        # Horizontal and vertical trim are set in millimetres, independent of UV scale.
        d = chart.draw(dist, fill=-60)
        level = chart.draw(p[:, 1])
        along = chart.draw(p[:, 0] + 0.62 * p[:, 2] + 0.41 * p[:, 1])
        valid = chart.cover
        del chart
        cover = (d > -6) & valid
        rim, prop = nearest(valid)
        pad = (rim <= 18) & ~valid
        for value in (level, along, d):
            value[pad] = value.ravel()[prop[pad]]
        # Fair the interpolated field away from chart cuts. Preserve the common
        # boundary value at the cuts, since a blur there would move one side only.
        interior = cv2.distanceTransform(valid.astype("uint8"), cv2.DIST_L2, 3)
        filtered = cv2.GaussianBlur(d, (65, 65), 11)
        d += step((interior - 3) / 28) * (filtered - d)
        del interior, filtered
        del rim, prop
        old = mr[:, :, 1] > 174
        original_print = np.zeros_like(old, dtype="f")
        if female and i == 1:
            for box in (np.s_[633:853, 1780:2310], np.s_[2880:3032, 2450:2570]):
                original_print[box] = np.clip((base[box][:, :, 0].astype("f") - 26) / 208, 0, 1)
                old[box] = True
        # If smoothing exposed a sliver formerly covered by the garment, extend the
        # adjacent unprinted skin rather than allowing a dark fringe to remain.
        missing = (
            (d < 0.65) & valid & (old | (cv2.dilate(old.astype("uint8"), np.ones((5, 5), "uint8")) > 0))
        )
        if missing.any():
            clean = valid & ~old & (d > -23) & (d < -1.0)
            clean &= cv2.dilate(old.astype("uint8"), np.ones((7, 7), "uint8")) == 0
            if clean.any():
                _, ind = nearest(clean)
                for img in (base, nr, mr):
                    img[missing] = img.reshape(-1, img.shape[2])[ind[missing]]
                del ind

        # A softly rolled edge and a narrow double row of cover stitching.
        # The waistband and the lower bra band have a wider ribbed facing.
        def bell(x, s):
            return np.exp(-np.square(x / s))

        waist = step((level - 921) / 37) * step((1120 - level) / 64)
        under = step((level - 1120) / 50) * step((1270 - level) / 52)
        width = 8 + 21 * waist + 10 * under
        roll = step((d + 0.25) / 1.42)
        facing = step((width - d) / 1.25)
        fold = bell(d - width, 1.03)
        stitch = bell(d - width + 1.65, 0.45) + bell(d - width - 1.47, 0.45)
        stitch *= 0.6 + 0.4 * np.cos(along * 2.06)
        yarn = np.cos(4.85 * d) * facing
        height = 0.58 * roll + 0.16 * facing - 0.20 * fold + 0.10 * stitch + 0.028 * yarn
        # Support the embroidery and the facing with separate surface relief.
        height += 0.13 * cv2.GaussianBlur(original_print, (5, 5), 1.1)
        height *= step((d + 1.2) / 1.2)
        height = cv2.GaussianBlur(height, (7, 7), 1.06)
        cloth_nrm = bump(height, 6.1)
        ys, xs = np.where(cover)
        rng = np.random.default_rng(313 + i)
        for k in range(0, len(ys), 320000):
            idx = (ys[k : k + 320000], xs[k : k + 320000])
            dd = d[idx]
            ink = original_print[idx]
            alpha = step((dd + 0.38) / 0.76)
            # Twill at a scale that resolves in close-ups and filters away at distance.
            y, x = [v.astype("f") for v in idx]
            weave = (
                0.7 * np.sin((x + y) * 1.97)
                + 0.44 * np.sin((x - y) * 1.35)
                + rng.standard_normal(len(x), dtype="f") * 0.56
            )
            cloth = (
                25
                + 4.5 * facing[idx]
                + 2.8 * yarn[idx]
                - 11 * fold[idx]
                + 22 * stitch[idx]
                + 3.8 * weave
            )
            if not female:
                cloth += 0.50 * np.clip(base[idx][:, 1].astype("f") - 32, -17, 8)
            # Contact occlusion outside the trim and a fine inside edge highlight.
            cloth += 3.6 * bell(dd - 1.3, 0.64) - 5.5 * bell(dd, 0.45)
            fabric = (cloth[:, None] + np.array([3.0, 1.0, 0.0], dtype="f")) * (1 - ink[:, None]) + ink[
                :, None
            ] * 236
            tinted = base[idx][:, :3] * (1 - 0.138 * bell(dd, 1.74)[:, None])
            base[idx[0], idx[1], :3] = color(tinted * (1 - alpha[:, None]) + fabric * alpha[:, None])
            mr[idx[0], idx[1], 1] = color(
                mr[idx][:, 1] * (1 - alpha) + alpha * (196 + weave * 6 + facing[idx] * 7 - ink * 62)
            )
            surface = cloth_nrm[idx].astype("f")
            surface[:, 1] += 8 * weave
            surface[:, 2] -= 7 * weave
            amount = step((dd + 1.3) / 1.5)
            nr[idx] = color(nr[idx] * (1 - amount[:, None]) + surface * amount[:, None])
        # Dilation is restricted to the garment neighbourhood, away from other islands.
        _, prop = nearest(valid)
        fringe = pad & (d > -3)
        for img in (base, nr, mr):
            img[fringe] = img.reshape(-1, img.shape[2])[prop[fringe]]
        del (
            prop,
            level,
            along,
            waist,
            under,
            height,
            roll,
            fold,
            stitch,
            facing,
            yarn,
            width,
            cloth_nrm,
            original_print,
        )
        print("  cloth tile", i, "texels", len(ys), flush=True)
    # Conservative, tiled texture detail in existing skin areas, never over the ink.
    if i > 0 or not female:
        skin = (mr[:, :, 1] < 166) & (base[:, :, 2] > (92 if female else 149)) & (base[:, :, 0] > 26)
        if dist.max() > 0:
            skin &= d < -1.5
        pores(g, i, skin, base, nr, mr, female)
    for k, img in enumerate((nr, base, mr)):
        bake(g, 3 * i + k, img)
    print("  baked", i, flush=True)


def headband(a):
    # The export used just 90 vertical pixels of a 1024px atlas. Repack the original
    # surface to a dedicated 4096x512 sheet and sample the source embroidery mask.
    g = a.g
    pr = g.gltf["meshes"][4]["primitives"][0]
    uv = g.accessor(pr["attributes"]["TEXCOORD_0"])
    low, high = uv.min(0), uv.max(0)
    pr["attributes"]["TEXCOORD_0"] = put(g, (uv - low) / (high - low) * [0.996, 0.982] + [0.002, 0.009])
    w, h = 4096, 512
    y, x = np.indices((h, w), dtype="f")
    u = low[0] + ((x + 0.5) / w - 0.002) / 0.996 * (high[0] - low[0])
    v = low[1] + ((y + 0.5) / h - 0.009) / 0.982 * (high[1] - low[1])
    mask = cv2.imread(str(ROOT / "assets/characters/mr-color/hybrid/tex/band_text.png"), 0)
    ys, xs = np.where(mask > 127)
    mx = (u * 2048 - 553) / 204 * (xs.max() - xs.min()) + xs.min()
    # The outside of this folded band runs bottom to top in glTF's v direction.
    my = ys.max() - (v * 1024 - 989) / 23 * (ys.max() - ys.min())
    ink = cv2.remap(mask, mx.astype("f"), my.astype("f"), cv2.INTER_LINEAR).astype("f") / 255
    ink = cv2.GaussianBlur(ink, (5, 5), 0.68)
    rng = np.random.default_rng(9)
    fiber = (
        np.sin(0.83 * x + 0.55 * np.sin(y * 0.89)) * np.cos(y * 0.92)
        + 0.36 * np.sin(x * 0.66 - y * 0.82)
        + rng.standard_normal(x.shape, dtype="f") * 0.26
    )
    thread = np.cos(x * 1.6 + y * 0.83)
    dist = abs(y - 385)
    hem = np.exp(-(((dist - 103) / 3.2) ** 2))
    knit = np.array([31, 188, 229], dtype="f") * (1 + fiber[..., None] * 0.063 - hem[..., None] * 0.105)
    letters = np.array([22, 21, 19], dtype="f") + thread[..., None] * 5.0
    bake(g, 20, color(knit * (1 - ink[..., None]) + letters * ink[..., None]))
    height = (
        0.21 * fiber * (1 - ink)
        + 0.13 * thread * ink
        + 1.73 * cv2.GaussianBlur(ink, (9, 9), 1.7)
        - 0.8 * hem
    )
    idx = create(g, "Band knit and raised lettering", bump(height, 1.8))
    mat = g.gltf["materials"][13]
    mat["normalTexture"] = {"index": idx, "scale": 0.61}
    mat["pbrMetallicRoughness"]["roughnessFactor"] = 0.71


def hair(a):
    g = a.g
    # Reuse the original opacity for the short scalp, taking the abrupt grey
    # edge down toward a close fade, and breaking up the cutout with short fibres.
    cap = load(g, 19)
    alpha = cap[:, :, 3].astype("f") / 255
    rng = np.random.default_rng(103)
    fleck = cv2.GaussianBlur(rng.standard_normal(alpha.shape, dtype="f"), (3, 5), 0.58, sigmaY=0.86)
    shade = (1 - step((alpha - 0.29) / 0.7))[:, :, None]
    base = np.array([21.0, 22.0, 25.0], dtype="f") + shade * np.array([39.0, 51.0, 78.0], dtype="f")
    cap[:, :, :3] = color(base + fleck[:, :, None] * 22 + (cap[:, :, :3].astype("f") - 108) * 0.14)
    cap[:, :, 3] = color(255 * (alpha + 0.15 * fleck))
    bake(g, 19, cap)
    g.gltf["materials"][12]["pbrMetallicRoughness"]["roughnessFactor"] = 0.81
    g.gltf["materials"][12]["alphaCutoff"] = 0.49
    for i in (7, 9):
        g.gltf["materials"][i]["pbrMetallicRoughness"]["roughnessFactor"] = 0.31


def face(a):
    g = a.g
    # Her 8k face has colour and roughness, but no bump. Add restrained pore-scale
    # normals, following the skin mask of the original atlas. Preserve the UV cuts.
    rough = load(g, 16)
    response = rough[:, :, 1]
    skin = cv2.resize((response < 142).astype("f"), (4096, 4096), interpolation=cv2.INTER_AREA)
    response[response < 142] += 7
    bake(g, 16, rough)
    neck = load(g, 22)
    neck[:, :, 1] += 7
    bake(g, 22, neck)
    grain = np.random.default_rng(67).standard_normal((256, 256), dtype="f")
    grain = cv2.GaussianBlur(grain, (5, 5), 0.67) - cv2.GaussianBlur(grain, (11, 11), 1.87)
    normal = bump(np.tile(grain, (16, 16)) * skin, 0.50)
    tex = create(g, "Ms Color skin microrelief", normal)
    for i in [5, 7]:
        g.gltf["materials"][i]["normalTexture"] = {"index": tex, "scale": 0.52}


def main(who):
    print(who, flush=True)
    a = Actor(WORK / "rig" / f"{who}.glb")
    sd = textile(a)
    if who == "mr-color":
        headband(a)
        hair(a)
    else:
        face(a)
    for i in (1, 2, 3, 0):
        garment(a, i, sd)
    tangents(a.g)
    print("saved", a.g.save(WORK / "after" / f"{who}.glb"), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or ("ms-color", "mr-color"):
        main(name)
