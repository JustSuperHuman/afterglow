"""Best-of build: the newest rig and joints with the muscle relief, skin shading and sheen of the older versions.

    .cache/mocap/venv/Scripts/python.exe scripts/color_best/build.py <who> <out tag> [--gain 1.0]

Base: check203 (rest proportions, 240+ pose keys, twist rules). Relief: v4 (2026-11-11), same vertices, same UVs. What is
transferred is only the relief: the displacement between the two surfaces, along the normal, with everything broader
than SCALE taken out, so proportions, joints and seams stay as they are. Per-region gains leave out the parts where the
older sculpt was wrong (armpit, collar, hands, toes, garments). The hanging arm has its own relief: v4 kept its sculpt in
the arms-down key, so the part of it the rest pose does not have goes into this model's arms-down keys.
"""
import argparse, json, sys
import cv2, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from relief import B, ROOT, Smoother, studio, cotan
import color_finish
from color_finish import put, displacements
from maps import image
from color_glb import Glb

SCALE, WIDE = .03, .065                                           # metres; the wide one on the arms, whose muscle bellies are longer
GAIN = {
    'mr-color': {'Spine': 1., 'Spine1': 1., 'Spine2': .6, 'Breast': .36, 'Shoulder': .3, 'UpperarmTwist01': .3, 'UpperarmTwist02': .8, 'ElbowShare': .8,
                 'ForearmTwist': 1., 'ThighTwist02': .9, 'KneeShare': .9, 'CalfTwist': .9, 'Pelvis': 0.},
    'ms-color': {'Spine': .8, 'Spine1': .8, 'UpperarmTwist01': .8, 'UpperarmTwist02': 1., 'ElbowShare': .4, 'Shoulder': .4,
                 'ForearmTwist': 1., 'ThighTwist02': .6, 'KneeShare': .7, 'CalfTwist': .8}}
KNEE = .6
SPECULAR = {'mr-color': .74, 'ms-color': .86}
SKIN = ('Dance MrColor Head', 'Dance MrColor Body', 'Dance MrColor Arm', 'Dance MrColor Leg', 'Dance MrColor Nails', 'MsColor neck skin')


def normals(p, f):
    n = np.zeros_like(p); c = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    for k in range(3): np.add.at(n, f[:, k], c)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def turn(a, b, v):
    """Rotate v by the turn that takes a onto b (unit rows)."""
    c = np.cross(a, b); d = (a * b).sum(1, keepdims=True)
    return v + np.cross(c, v) + np.cross(c, np.cross(c, v)) / np.maximum(1 + d, 1e-3)


def geometry(who, new, old, gain):
    s = Smoother(new.p, new.f); first = new.first; n = normals(new.p, new.f)
    # Primitives the older file lacks (Ms. Color's neck skin) have no relief to give.
    have = np.zeros(len(new.P), bool); P = new.P.copy(); k = min(len(old.P), len(new.P)); same = len(old.ps) if len(old.ps) < len(new.ps) else len(new.ps)
    for i in range(same):
        a, b = new.slice(i), old.slice(i)
        if a.stop - a.start == b.stop - b.start: P[a] = old.P[b]; have[a] = True
    region = np.zeros(len(new.P)); table = GAIN[who]
    for j, name in enumerate(new.joints):
        g = next((v for key, v in table.items() if (name == key or (key not in ('Spine', 'Spine1', 'Spine2') and key in name))), 0.)
        if g: region += g * (new.W * (new.J == j)).sum(1)
    region *= have
    region = np.clip(s(region[first], .02), 0, 1.2) * gain
    # Armpit and collar: the older sculpt was one fused crease there.
    for side in ('Left', 'Right'):
        c = new.head(side + 'Arm'); pit = c + [0, -.075, 0.]
        region *= 1 - np.exp(-(np.linalg.norm(new.p - pit, axis=1) / .085) ** 4)
    arm = np.zeros(len(new.P))
    for j, name in enumerate(new.joints):
        if 'UpperarmTwist' in name or 'ForearmTwist' in name or 'ElbowShare' in name: arm += (new.W * (new.J == j)).sum(1)
    arm = np.clip(s(arm[first], .02), 0, 1)
    def relief(d): return ((d - s(d, SCALE)) * n).sum(1) * (1 - arm) + ((d - s(d, WIDE)) * n).sum(1) * arm
    # The point of the elbow: a pit in the older sculpt.
    if who == 'ms-color':
        for side in ('Left', 'Right'):
            e = new.head(side + 'ForeArm'); region *= 1 - .85 * np.exp(-(np.linalg.norm(new.p - e - [0, 0, -.035], axis=1) / .036) ** 4)
    base = relief(P[first] - new.p) * region
    base = np.clip(s(base, .0025), -.009, .006)
    # The arms-down keys, evaluated where a hanging arm is.
    keys = {}
    pose = lambda m, src: sum((w * m.morph(str(k)) for k, w in zip(src['shapes'], src['w'][0]) if abs(w) > 1e-3 and 'Response' not in str(k)), np.zeros_like(m.P))
    cn, co = (np.load(B / 'perform' / t / who / 'curl.npz') for t in (new.tag, old.tag))
    a = pose(new, cn); b0 = pose(old, co); b = np.zeros_like(a)
    for i in range(same):
        x, y = new.slice(i), old.slice(i)
        if x.stop - x.start == y.stop - y.start: b[x] = b0[y]
    extra = np.clip(s(relief((b - a)[first]) * region, .0035), -.004, .004)
    for side, sign in (('Left', 1), ('Right', -1)):
        w = float(cn['w'][0][cn['shapes'].tolist().index(f'ArmPose{side}Down')])
        half = np.clip(.5 + sign * new.p[:, 0] / .04, 0, 1); keys[f'ArmPose{side}Down'] = (extra * half / max(w, .5))
        print('  hanging weight', side, round(w, 2))
    print('  rest relief mm p95', np.percentile(abs(base[region > .1]), 95) * 1000, 'max', abs(base).max() * 1000, ' hanging', np.percentile(abs(extra[region > .1]), 95) * 1000)
    return base[:, None] * n, {k: v[:, None] * n for k, v in keys.items()}, n


def install(g, new, d, keys):
    p1 = new.p + d; n0, n1 = normals(new.p, new.f), normals(p1, new.f); w = new.welded
    for i, pr in enumerate(new.ps):
        sl = new.slice(i); r = w[sl]
        N = turn(n0[r], n1[r], new.N[sl]); N /= np.linalg.norm(N, axis=1, keepdims=True)
        if 'TANGENT' in pr['attributes']:
            T = g.accessor(pr['attributes']['TANGENT']).astype(float); t = turn(n0[r], n1[r], T[:, :3]); t -= N * (t * N).sum(1, keepdims=True)
            T[:, :3] = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9); pr['attributes']['TANGENT'] = put(g, T)
        pr['attributes']['POSITION'] = put(g, new.P[sl] + d[r], bounds=True); pr['attributes']['NORMAL'] = put(g, N)
        for name, e in keys.items():
            k = new.names.index(name); tg = pr['targets'][k]; old = g.accessor(tg['POSITION']).astype(float)
            full = new.morph(name)[new.first]; m0 = normals(new.p + full, new.f); m1 = normals(p1 + full + e, new.f)
            nn = g.accessor(tg['NORMAL']).astype(float) + (m1[r] - m0[r]) - (n1[r] - n0[r])
            tg['POSITION'] = displacements(g, old + e[r], True); tg['NORMAL'] = displacements(g, nn, False)
    # Everything the Body carries on its own surface (necklace, tattoo decals) moves by millimetres at most and is left.


def decode(g, tex): return cv2.imdecode(np.frombuffer(image(g, tex), 'u1'), cv2.IMREAD_UNCHANGED)[..., :3].astype('f')


def replace(g, tex, im):
    ok, data = cv2.imencode('.png', np.clip(np.rint(im), 0, 255).astype('u1')); assert ok
    i = g.gltf['images'][g.gltf['textures'][tex]['source']]; i['bufferView'] = g.add_view(data.tobytes()); i['mimeType'] = 'image/png'


def box(h, w, x0, x1, y0, y1, soft):
    X, Y = np.meshgrid((np.arange(w) + .5) / w, (np.arange(h) + .5) / h)
    t = lambda v: np.clip(v / soft, 0, 1)
    m = np.minimum.reduce([t(X - x0), t(x1 - X), t(Y - y0), t(y1 - Y)]); return (m * m * (3 - 2 * m)).astype('f')


def blur(a, s):
    k = max(1, int(s // 6)); small = cv2.resize(a, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), s / k), a.shape[1::-1], interpolation=cv2.INTER_CUBIC)


def paint(who, g, old):
    mats = {m['name']: m for m in g.gltf['materials']}; past = {m['name']: m for m in old.g.gltf['materials']}
    col = lambda m: m['pbrMetallicRoughness']['baseColorTexture']['index']; nor = lambda m: m['normalTexture']['index']
    if who == 'mr-color':
        for part in ('Body', 'Arm', 'Leg'):
            name = 'Dance MrColor ' + part; a, b = decode(g, col(mats[name])), decode(old.g, col(past[name])); h, w = a.shape[:2]
            if part == 'Body': m = .85 * box(h, w, .24, .76, .315, .66, .05)       # below the nipples: v4's are painted elsewhere
            elif part == 'Arm': m = .5 * box(h, w, .02, .98, .36, .70, .07)
            else: m = .34 * box(h, w, .02, .98, .08, .80, .08)
            # Ink and cloth stay the newer version's: anywhere either map is far darker than the skin around it, or strongly coloured.
            ink = np.zeros((h, w), 'f')
            for im in (a, b):
                far = blur(im, 90); ink = np.maximum(ink, (np.abs(im - far).max(2) > 46).astype('f')); ink = np.maximum(ink, (im.max(2) < 95).astype('f'))
            ink = cv2.dilate(ink, np.ones((25, 25), 'u1')); m = m * (1 - np.clip(cv2.GaussianBlur(ink, (0, 0), 14) * 1.6, 0, 1))
            hf = (b - blur(b, 130)) - (a - blur(a, 130)); replace(g, col(mats[name]), a + m[..., None] * np.clip(hf, -46, 34))
            x, y = decode(g, nor(mats[name])), decode(old.g, nor(past[name]))
            if x.shape != y.shape: y = cv2.resize(y, x.shape[1::-1], interpolation=cv2.INTER_AREA)
            gain = {'Body': 1.05, 'Arm': 1.5, 'Leg': 1.6}[part]; q = np.clip(m * gain, 0, .9)[..., None]
            v = (x + q * (y - x)) / 127.5 - 1; v /= np.linalg.norm(v, axis=2, keepdims=True); replace(g, nor(mats[name]), (v + 1) * 127.5)
        brows(g, col(mats['Dance MrColor Head']))
    if who == 'ms-color': straps(g, mats, past, old); hairline(g)
    for part in ('Body', 'Leg'):
        # The yellow tag painted on the side seams of the garments.
        name = 'Dance MrColor ' + part; a = decode(g, col(mats[name])); h, w = a.shape[:2]
        tag = ((a[..., 1] > .6 * a[..., 2]) & (a[..., 0] < .42 * a[..., 1]) & (a[..., 2] > 100)).astype('u1')
        tag = cv2.dilate(tag, np.ones((21, 21), 'u1')); print('  tag texels', int(tag.sum()))
        q = cv2.resize(cv2.inpaint(np.clip(a, 0, 255).astype('u1'), tag, 9, cv2.INPAINT_TELEA), (w, h)).astype('f')
        grain = np.roll(a - blur(a, 12), 160, axis=0); t = cv2.GaussianBlur(tag.astype('f'), (0, 0), 3)[..., None]; replace(g, col(mats[name]), a * (1 - t) + (blur(q, 6) + grain * .8) * t)
    for n in SKIN:
        if n in mats: mats[n].setdefault('extensions', {}).setdefault('KHR_materials_specular', {})['specularFactor'] = SPECULAR[who]
    if 'Dance MsColor head' in mats: mats['Dance MsColor head']['extensions']['KHR_materials_specular']['specularFactor'] = .72


def straps(g, mats, past, old):
    """The stitching of her top's hems was repeated across the whole width of the straps (rings like wood grain)."""
    for part, hem in (('Body', 62), ('Arm', 13), ('Head', 13)):
        m = mats['Dance MrColor ' + part]; tex, nt = m['pbrMetallicRoughness']['baseColorTexture']['index'], m['normalTexture']['index']
        a, n = decode(g, tex), decode(g, nt); b = decode(old.g, past['Dance MrColor ' + part]['pbrMetallicRoughness']['baseColorTexture']['index'])
        cloth = (b.max(2) < 75).astype('u1'); cloth = cv2.morphologyEx(cloth, cv2.MORPH_OPEN, np.ones((3, 3), 'u1')); d = cv2.distanceTransform(cloth, cv2.DIST_L2, 5)
        f = np.clip((d - hem) / (hem * .3), 0, 1).astype('f'); f = cv2.GaussianBlur(f, (0, 0), 2)
        if part == 'Body': f *= box(*f.shape, -.05, 1.05, -.05, .30, .04)                   # the shorts keep their folds
        lit = v = n / 127.5 - 1; k = cloth.astype('f')[..., None]; low = blur(v * k, 7) / np.maximum(blur(k[..., 0], 7)[..., None], .05)
        flat = v - low * np.array([0, 1, 1], 'f'); flat[..., 0] = np.maximum(v[..., 0], .5); out = v + (flat - v) * f[..., None]; out /= np.linalg.norm(out, axis=2, keepdims=True); replace(g, nt, (out + 1) * 127.5)
        if part != 'Body':
            mean = blur(a * k, 60) / np.maximum(blur(k[..., 0], 60)[..., None], .05); rng = np.random.default_rng(4); grain = cv2.GaussianBlur(rng.normal(0, 9, a.shape[:2]).astype('f'), (0, 0), 1.1)[..., None]
            replace(g, tex, a + (mean + grain - a) * f[..., None])


def hairline(g):
    """Her edges: the sculpted strands between forehead and hair stood up as pale ridges. They are laid down on the scalp,
    darkened toward the hair and made less glossy; the hair itself loses its grey sheen."""
    gl = g.gltf; mesh = next(m for m in gl['meshes'] if any(gl['materials'][p['material']]['name'] == 'Dance MsColor head' for p in m['primitives'])); pr = mesh['primitives'][0]; at = pr['attributes']
    P = g.accessor(at['POSITION']).astype(float); UV = g.accessor(at['TEXCOORD_0']).astype(float); F = g.accessor(pr['indices']).reshape(-1, 3).astype(int); mat = gl['materials'][pr['material']]
    ct, rt, nt = mat['pbrMetallicRoughness']['baseColorTexture']['index'], mat['pbrMetallicRoughness']['metallicRoughnessTexture']['index'], mat['normalTexture']['index']
    raw = cv2.imdecode(np.frombuffer(image(g, ct), 'u1'), cv2.IMREAD_UNCHANGED); a = raw[..., :3].astype('f'); H, Wd = a.shape[:2]
    _, first, w = np.unique(P.round(6), axis=0, return_index=True, return_inverse=True); w = w.ravel(); p = P[first]; f = w[F]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    small = cv2.resize(a, (2048, 2048), interpolation=cv2.INTER_AREA); px = np.clip((UV * 2048).astype(int), 0, 2047); lum = small[px[:, 1], px[:, 0]][:, 2][first]            # red: hair near 30, skin 130 and up
    s = Smoother(p, f); hair = s(np.clip((105 - lum) / 60, 0, 1), .007); hair = np.clip(hair, 0, 1)
    ease = lambda t: (lambda c: c * c * (3 - 2 * c))(np.clip(t, 0, 1))
    # Forehead and temples only: above the brows in front, and beside the face down to the ear; never brows, lids or lashes.
    top = p[:, 1].max(); eye = 1.681; face = ease((p[:, 1] - (eye + .046)) / .012) + ease((np.abs(p[:, 0]) - .058) / .008) * ease((.128 - p[:, 2]) / .014) * ease((p[:, 1] - (eye - .035)) / .012); face = np.clip(face, 0, 1)
    edge = ease(hair / .22) * ease((.93 - hair) / .25) * face; print('  hairline: vertices', int((edge > .3).sum()), 'top', round(top, 3), 'hair', int((hair > .9).sum()))
    n0 = normals(p, f); q = p.copy()
    for _ in range(2): q += .5 * (s(q, .0045) - q) * edge[:, None] * 1.6
    move = np.linalg.norm(q - p, axis=1).max() * 1000; n1 = normals(q, f); print('  strands laid down by up to', round(move, 2), 'mm')
    N = turn(n0[w], n1[w], g.accessor(at['NORMAL']).astype(float)); soft = s(n1, .004); soft = np.where(np.linalg.norm(n1, axis=1, keepdims=True) > .5, soft / np.maximum(np.linalg.norm(soft, axis=1, keepdims=True), 1e-9), 0); edge = edge * (np.linalg.norm(n1, axis=1) > .5); N += (soft[w] - N) * (.6 * edge[w])[:, None]; N /= np.linalg.norm(N, axis=1, keepdims=True)
    T = g.accessor(at['TANGENT']).astype(float); t = T[:, :3] - N * (T[:, :3] * N).sum(1, keepdims=True); T[:, :3] = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    at['POSITION'] = put(g, P + (q - p)[w], bounds=True); at['NORMAL'] = put(g, N); at['TANGENT'] = put(g, T)
    # Bake both masks to the head's own layout.
    R = 4096; bake = np.zeros((R, R, 3), 'f'); tri = np.rint(UV[F] * R * 16).astype(np.int32); val = np.stack([edge, hair, edge * 0], 1)[w][F].mean(1); near = val.max(1) > .02
    for t3, v in zip(tri[near], val[near]): cv2.fillConvexPoly(bake, t3, v.tolist(), cv2.LINE_8, 4)
    bake = cv2.GaussianBlur(cv2.dilate(bake, np.ones((3, 3), 'u1')), (0, 0), 3); bake = cv2.resize(bake, (Wd, H), interpolation=cv2.INTER_LINEAR); e, hr = bake[..., :1], bake[..., 1:2]
    dark = np.array([22, 24, 32], 'f'); amount = e * np.clip((hr - .12) / .55, 0, 1) * .8; a2 = a * (1 - .10 * e) ; a2 = a2 + (dark + (a2 - dark) * .25 - a2) * amount
    if raw.shape[2] == 4: raw = np.dstack([np.clip(np.rint(a2), 0, 255).astype('u1'), raw[..., 3]])
    else: raw = np.clip(np.rint(a2), 0, 255).astype('u1')
    ok, data = cv2.imencode('.png', raw); im = gl['images'][gl['textures'][ct]['source']]; im['bufferView'] = g.add_view(data.tobytes()); im['mimeType'] = 'image/png'
    r = decode(g, rt); m = cv2.resize(np.dstack([e, hr]), r.shape[1::-1], interpolation=cv2.INTER_LINEAR); print('  hair roughness', np.median(r[..., 1][m[..., 1] > .95]), 'skin', np.median(r[..., 1][m[..., 1] < .02]))
    r[..., 1] = np.maximum(r[..., 1], 255 * np.clip(.68 * np.maximum(m[..., 0], np.clip((m[..., 1] - .5) * 2, 0, 1) * .85), 0, 1)); replace(g, rt, r)
    # The hair's normal map carries a woven grid; keep a third of it there.
    x = decode(g, nt) / 127.5 - 1; m = cv2.resize(np.dstack([e, hr]), x.shape[1::-1], interpolation=cv2.INTER_LINEAR); keep = 1 - .7 * np.clip(np.maximum(m[..., 0], m[..., 1]), 0, 1)
    x[..., 1:] *= keep[..., None]; x[..., 0] = np.maximum(x[..., 0], .3); x /= np.linalg.norm(x, axis=2, keepdims=True); replace(g, nt, (x + 1) * 127.5)


def brows(g, tex):
    """Mr. Color's brows: the newer hair strokes, less black, thinning out toward the temple."""
    a = decode(g, tex); h, w = a.shape[:2]; y0, y1, x0, x1 = (int(v * h) for v in (.297, .357, .33, .67)); c = a[y0:y1, x0:x1]
    dark = (blur(c, 60).max(2) * 0 + (c[..., 2] < 150)).astype('u1'); dark = cv2.dilate(dark, np.ones((13, 13), 'u1'))
    small = cv2.resize(np.clip(c, 0, 255).astype('u1'), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); md = cv2.resize(dark, small.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    skin = cv2.resize(cv2.inpaint(small, md, 5, cv2.INPAINT_TELEA), c.shape[1::-1], interpolation=cv2.INTER_CUBIC).astype('f'); skin = blur(skin, 14)
    X = np.abs((np.arange(x0, x1) + .5) / w - .5); t = np.clip((X - .10) / .062, 0, 1); keep = (.86 - .66 * t * t * (3 - 2 * t))[None, :, None]
    warm = c * np.array([1.02, 1.03, 1.05], 'f') + np.array([4, 6, 8], 'f'); m = cv2.GaussianBlur(dark.astype('f'), (0, 0), 3)[..., None]
    a[y0:y1, x0:x1] = c * (1 - m) + (skin * (1 - keep) + warm * keep) * m; replace(g, tex, a)


def joints(g, new, old):
    """Hip and knee keys in the deep bends, where the older silhouettes read better. The hip keys were fitted against the
    thigh crossing the belly; on the outside and the back they only crumple the shorts, so behind the front crease
    they keep the slide along the skin (it takes the stretch out) and a third of the push in and out. Mr. Color's shorts do not crumple: his stay as they are. Behind the knee the newer keys hold calf and thigh apart; the older ones close the fold."""
    p = new.p; edit = {}; ease = lambda t: (lambda c: c * c * (3 - 2 * c))(np.clip(t, 0, 1))
    hn = normals(p, new.f)
    front = {side: ease((p[:, 2] - new.head(side + 'UpLeg')[2] - .01) / .06) for side in ('Left', 'Right')}
    for name in new.names:
        for side in front:
            if new.who == 'ms-color' and side + 'Hip' in name:
                full = new.morph(name)[new.first].astype(float); out = (full * hn).sum(1); edit[name] = -hn * (out * .7 * (1 - front[side]))[:, None]
    if new.who == 'ms-color':
        same = len(old.ps); O = np.zeros_like(new.P); has = np.zeros(len(new.P), bool)
        for i in range(same):
            x, y = new.slice(i), old.slice(i)
            if x.stop - x.start == y.stop - y.start: O[x] = old.P[y] - new.P[x]; has[x] = True
        rest = O[new.first]; s = Smoother(new.p, new.f)
        past = {}
        for b in old.bend:
            for k in b['keys']:
                v = np.zeros_like(new.P); m = old.morph(k['shape'])
                for i in range(same):
                    x, y = new.slice(i), old.slice(i)
                    if x.stop - x.start == y.stop - y.start: v[x] = m[y]
                past[k['shape']] = v[new.first]
        for b in new.bend:
            if not b['joint'].endswith('leg') or 'up' in b['joint']: continue
            side = 'Left' if b['joint'].startswith('left') else 'Right'; row = next(q for q in old.bend if q['joint'] == b['joint'])['keys']; knee = new.head(side + 'Leg')
            near = np.exp(-(np.linalg.norm((p - knee) * [1, .8, 1], axis=1) / .12) ** 4) * ease((knee[2] + .012 - p[:, 2]) / .03) * has[new.first] * (np.sign(p[:, 0]) == np.sign(knee[0])) * ease((np.abs(p[:, 0]) - abs(knee[0]) + .02) / .03)     # outer side: v4 has a spike inside the knee
            for k in b['keys']:
                if k['degrees'] < 80: continue
                w = color_finish.skin.key_weights([q['degrees'] for q in row], k['degrees']); was = sum(v * past[q['shape']] for v, q in zip(w, row))
                d = (rest + was - new.morph(k['shape'])[new.first]) * (KNEE * near)[:, None]; edit[k['shape']] = edit.get(k['shape'], 0) + s(d, .003)
    # A 2-3 mm step across the top of each shoulder in the arms-down and shoulder keys.
    s8 = Smoother(new.p, new.f); tops = [(-.128, 1.503, .013), (.128, 1.503, .013)] if new.who == 'ms-color' else [(-.05, 1.508, .054), (.05, 1.508, .054), (.111, 1.456, .096), (-.111, 1.456, .096)]
    ball = np.clip(sum(np.exp(-(np.linalg.norm(p - np.array(c), axis=1) / .034) ** 4) for c in tops), 0, 1)[:, None]
    for name in new.names:
        if name.startswith('ArmPose') or 'Shoulder' in name or 'Elbow' in name:
            full = new.morph(name)[new.first].astype(float)
            if np.abs(full * ball).max() > 3e-4: edit[name] = edit.get(name, 0) + (s8(full, .011) - full) * ball
    for name, e in edit.items():
        k = new.names.index(name); full = new.morph(name)[new.first].astype(float); m0, m1 = normals(p + full, new.f), normals(p + full + e, new.f)
        for i, pr in enumerate(new.ps):
            r = new.welded[new.slice(i)]; tg = pr['targets'][k]
            if np.abs(e[r]).max() < 1e-7: continue
            tg['POSITION'] = displacements(g, g.accessor(tg['POSITION']).astype(float) + e[r], True)
            tg['NORMAL'] = displacements(g, g.accessor(tg['NORMAL']).astype(float) + m1[r] - m0[r], False)
    print('  joint keys edited', len(edit))


def compat():
    real = Glb.__init__
    def patched(self, *a, **k):
        real(self, *a, **k)
        for n in self.gltf['nodes']:
            if n.get('name') == 'Body':
                e = n.setdefault('extras', {}); e.setdefault('afterglow_reach_correctives', '{"left":[],"right":[]}'); e.setdefault('afterglow_bend_correctives', '[]')
    Glb.__init__ = patched


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('who'); ap.add_argument('out'); ap.add_argument('--gain', type=float, default=1.); ap.add_argument('--base', default='check203'); ap.add_argument('--old', default='v4'); a = ap.parse_args()
    compat(); new, old = studio.Model(a.who, a.base), studio.Model(a.who, a.old, weld=False)
    d, keys, _ = geometry(a.who, new, old, a.gain); joints(new.g, new, old); install(new.g, new, d, keys); paint(a.who, new.g, old)
    out = B / 'versions' / a.out / f'{a.who}.glb'; out.parent.mkdir(exist_ok=True, parents=True)
    for m in new.g.gltf['meshes']:
        for pr in m['primitives']:
            for k, i in list(pr['attributes'].items()) + [(k, i) for t in pr.get('targets', []) for k, i in t.items()]: assert np.isfinite(new.g.accessor(i).astype(float)).all(), (m['name'], k)
    if out.exists(): out.unlink()                                     # never write through a hard link
    print(a.who, a.out, new.g.save(out) >> 20, 'MB')
