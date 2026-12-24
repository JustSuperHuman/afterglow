"""JustGains marshmallow crew as dance-ready skinned GLBs.
Run: blender --background --factory-startup --python scripts/prepare-marshmallows.py [-- mal,pinky,...]

The source characters (J:/ads/AmazingAds/marshmallow-gym-3d/src/mallow) are procedural three.js
meshes rebuilt every frame from limb targets; they have no skeleton. This rebuilds the same design
(lathe body, noodle limbs, mitten hands, sneakers, accessories, ink face) at scale 1 in a Mixamo
T-pose and binds it to a Mixamo-named skeleton so the shared dance library retargets onto it.
Limbs have no elbows or knees: the upper/lower joints blend over a long span, so they bend like noodles.
The brand face shader is baked into the body texture (one expression per character).
"""
import bpy, bmesh, sys, math
import numpy as np
from pathlib import Path
from mathutils import Vector

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'assets/public/models'

TINTS = {
    'white': ('#fbfaf6', '#ecebe6'), 'pink': ('#ffc4d4', '#f5a9bf'), 'golden': ('#f8dcaa', '#d99a52'),
    'mint': ('#bdefd3', '#9adcbb'), 'lilac': ('#d6c4ff', '#bda6f2'), 'sky': ('#bcdcff', '#9cc5f2'),
}
# The film's named cast (marshmallow-gym-3d/src/film/world.ts CAST), plus a face from FACE.md's vocabulary.
CAST = {
    'mal': dict(tint='white', headband='#FFD200', wristbands='#FFD200', shoes='#1c1c1c', sole='#f4f2ec', face='confident', blush=.35),
    'pinky': dict(tint='pink', shorts='#2d3b8c', shoes='#f4f2ec', headband='#f4f2ec', face='happy', blush=.6),
    'toast': dict(tint='golden', headband='#e0574f', shoes='#e0574f', shorts='#1c1c1c', face='determined'),
    'lilac': dict(tint='lilac', shoes='#f4f2ec', shorts='#171717', face='content', blush=.5),
    'minty': dict(tint='mint', headband='#171717', shoes='#171717', face='proud'),
    'sky': dict(tint='sky', shoes='#ff7a3a', shorts='#f4f2ec', face='happy', blush=.4),
    'bitty': dict(tint='white', headband='#e0574f', shoes='#e0574f', wristbands='#e0574f', face='confident', blush=.5),
}
NEUTRAL = dict(open=1, size=1, happy=0, browAngle=0, browRaise=0, mouth='line', curve=.35, mouthOpen=.6, mouthW=1)
EXPRESSIONS = {
    'content': dict(curve=.8, browRaise=.004),
    'happy': dict(happy=1, mouth='grin', mouthOpen=.7, browRaise=.01, browAngle=-6),
    'proud': dict(happy=.85, curve=1, browAngle=8, browRaise=.004),
    'confident': dict(browAngle=16, curve=.9, mouthW=.9),
    'determined': dict(browAngle=24, curve=-.35, mouthW=.8),
}

# Base proportions (Mallow.ts M / limbs.ts LIMB), scale 1. Mallow frame: X = character's left, Y up, Z forward.
R, H, LEG = .3, .6, .2
SHOULDER_Y, HIP_X = .27, .12
ARM_R, ARM_REST, LEG_R, ANKLE = .056, .3, .06, .05
MIT_W, MIT_L, MIT_T, MIT_WRIST = .066, .084, .054, .058
BODY_Y = LEG  # body bottom above the floor

def srgb(hex_):
    h = hex_.lstrip('#'); return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])
def lin(c): return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def ss(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)
def B(v): return Vector((v[0], -v[2], v[1]))  # mallow (Y up, +Z forward) -> Blender (Z up, -Y forward)

# ------------------------------------------------------------------ geometry builders (mallow frame)
class Part:
    def __init__(self, V, F, mat, weights, UV=None):
        self.V, self.F, self.mat, self.weights, self.UV = np.asarray(V, float), F, mat, weights, UV

def profile():
    pts = [(1e-4, 0.)]; fb, ft = .07, .085
    for i in range(11):
        a = -math.pi / 2 + i / 10 * math.pi / 2; pts.append((R - fb + math.cos(a) * fb, fb + math.sin(a) * fb))
    for i in range(1, 16):
        t = i / 16; pts.append((R * (1 + .035 * math.sin(math.pi * t)), fb + t * (H - fb - ft)))
    for i in range(13):
        a = i / 12 * math.pi / 2; pts.append((R - ft + math.cos(a) * ft, H - ft + math.sin(a) * ft))
    for i in range(1, 9):
        t = i / 8; pts.append((max(1e-4, (R - ft) * (1 - t)), H + .012 * math.sin(math.pi / 2 * t)))
    return np.array(pts)

def lathe(pts, cols=96):
    """Rings of vertices; returns V, faces and per-face-corner UVs (u around, v along the profile)."""
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]); v = arc / arc[-1]
    V = []
    for r, y in pts:
        for j in range(cols):
            th = (j / cols - .5) * 2 * math.pi; V.append((r * math.sin(th), y, r * math.cos(th)))
    F, UV = [], []
    for i in range(len(pts) - 1):
        for j in range(cols):
            jn = (j + 1) % cols; a, b, c, d = i * cols + j, i * cols + jn, (i + 1) * cols + jn, (i + 1) * cols + j
            F.append((a, d, c, b)); u0, u1 = j / cols, (j + 1) / cols
            UV.append([(u0, v[i]), (u0, v[i + 1]), (u1, v[i + 1]), (u1, v[i])])
    return np.array(V), F, UV, arc

def ellipsoid(center, axes, nu=32, nv=20):
    """axes: three orthogonal semi-axis vectors (the third is the pole axis)."""
    c, ax = np.asarray(center, float), [np.asarray(a, float) for a in axes]
    V = [c - ax[2]]
    for i in range(1, nv):
        ph = -math.pi / 2 + i / nv * math.pi
        for j in range(nu):
            th = j / nu * 2 * math.pi; V.append(c + ax[0] * math.cos(ph) * math.cos(th) + ax[1] * math.cos(ph) * math.sin(th) + ax[2] * math.sin(ph))
    V.append(c + ax[2]); top = len(V) - 1; F = []
    for j in range(nu): F.append((0, 1 + (j + 1) % nu, 1 + j))
    for i in range(nv - 2):
        for j in range(nu):
            a, b = 1 + i * nu + j, 1 + i * nu + (j + 1) % nu; F.append((a, b, b + nu, a + nu))
    base = 1 + (nv - 2) * nu
    for j in range(nu): F.append((base + j, base + (j + 1) % nu, top))
    return np.array(V), F

def ring_band(y0, y1, r0, r1, n=96, cap=None, rows=10):
    """Open (or bottom-capped) vertical band, facing outward. Rows let it follow the body as it bends."""
    V = [((r0 + (r1 - r0) * k / rows) * math.sin(j / n * 2 * math.pi), y0 + (y1 - y0) * k / rows, (r0 + (r1 - r0) * k / rows) * math.cos(j / n * 2 * math.pi)) for k in range(rows + 1) for j in range(n)]
    F = [(k * n + j, k * n + (j + 1) % n, (k + 1) * n + (j + 1) % n, (k + 1) * n + j) for k in range(rows) for j in range(n)]
    if cap is not None:
        s = len(V); V += [(r0 * math.sin(j / n * 2 * math.pi), y0, r0 * math.cos(j / n * 2 * math.pi)) for j in range(n)] + [(0, y0, 0)]
        F += [(s + (j + 1) % n, s + j, s + n) for j in range(n)]
    return np.array(V), F

def torus(center, axis, major, minor, nu=96, nv=10):
    c, ax = np.asarray(center, float), np.asarray(axis, float) / np.linalg.norm(axis)
    e1 = np.cross(ax, [0, 1, 0] if abs(ax[1]) < .9 else [1, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
    V = []
    for i in range(nu):
        a = i / nu * 2 * math.pi; d = e1 * math.cos(a) + e2 * math.sin(a)
        for j in range(nv):
            b = j / nv * 2 * math.pi; V.append(c + d * (major + minor * math.cos(b)) + ax * minor * math.sin(b))
    F = [(i * nv + j, i * nv + (j + 1) % nv, ((i + 1) % nu) * nv + (j + 1) % nv, ((i + 1) % nu) * nv + j) for i in range(nu) for j in range(nv)]
    return np.array(V), F

def cuff(center, axis, rad, h, n=40):
    c, ax = np.asarray(center, float), np.asarray(axis, float)
    e1 = np.cross(ax, [0, 1, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1); V = []
    for y in (-h / 2, h / 2):
        for j in range(n):
            a = j / n * 2 * math.pi; V.append(c + ax * y + (e1 * math.cos(a) + e2 * math.sin(a)) * rad)
    F = [(j, n + j, n + (j + 1) % n, (j + 1) % n) for j in range(n)]
    Vt, Ft = torus(c - ax * h / 2, ax, rad, rad * .09, n, 8); Vb, Fb = torus(c + ax * h / 2, ax, rad, rad * .09, n, 8)
    return merge([(np.array(V), F), (Vt, Ft), (Vb, Fb)])

def box(center, size, rot_x=0.):
    hx, hy, hz = np.asarray(size) / 2
    V = np.array([(x, y, z) for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)], float)
    c, s = math.cos(rot_x), math.sin(rot_x); V = V @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]]) + center
    F = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return V, F

def elliptic_cylinder(center, rx, h, rz, n=32):
    c = np.asarray(center, float); V = []
    for y in (-h / 2, h / 2):  # side ring
        V += [c + (rx * math.sin(j / n * 2 * math.pi), y, rz * math.cos(j / n * 2 * math.pi)) for j in range(n)]
    F = [(j, (j + 1) % n, n + (j + 1) % n, n + j) for j in range(n)]
    for k, y in enumerate((-h / 2, h / 2)):  # flat caps on separate vertices, so smooth shading stays flat
        s = len(V); V += [c + (rx * math.sin(j / n * 2 * math.pi), y, rz * math.cos(j / n * 2 * math.pi)) for j in range(n)] + [c + (0, y, 0)]
        F += [((s + j, s + (j + 1) % n, s + n) if k else (s + (j + 1) % n, s + j, s + n)) for j in range(n)]
    return np.array(V), F

def merge(parts):
    V, F, off = [], [], 0
    for v, f in parts: V.append(v); F += [tuple(i + off for i in face) for face in f]; off += len(v)
    return np.concatenate(V), F

def noodle(p0, p1, p2, p3, r0, r1, flare, seg=44, rad=24):
    """limbs.ts Noodle: Bezier tube with parallel-transport frames, closed at both ends."""
    P = [np.asarray(p, float) for p in (p0, p1, p2, p3)]; V, F = [], []; N = None; prevT = None; centres = []
    for i in range(seg + 1):
        t = i / seg; mt = 1 - t
        pt = P[0] * mt ** 3 + P[1] * 3 * mt * mt * t + P[2] * 3 * mt * t * t + P[3] * t ** 3
        T = (P[1] - P[0]) * 3 * mt * mt + (P[2] - P[1]) * 6 * mt * t + (P[3] - P[2]) * 3 * t * t; T /= np.linalg.norm(T)
        if N is None:
            N = np.array([0, 0, 1.]) if abs(T[2]) < .9 else np.array([1, 0, 0.])
        else:
            ax = np.cross(prevT, T); s = np.linalg.norm(ax)
            if s > 1e-6:
                ax /= s; ang = math.atan2(s, prevT @ T); N = N * math.cos(ang) + np.cross(ax, N) * math.sin(ang) + ax * (ax @ N) * (1 - math.cos(ang))
        N = N - T * (N @ T); N /= np.linalg.norm(N); Bn = np.cross(T, N); prevT = T
        fl = 1 - float(ss(0, .3, t)); r = (r0 + (r1 - r0) * t) * (.94 + .03 * math.cos(2 * math.pi * t) + .03) * (1 + flare * fl * fl)
        for j in range(rad):
            a = j / rad * 2 * math.pi; V.append(pt + (N * math.cos(a) + Bn * math.sin(a)) * r)
        centres.append(pt)
    for i in range(seg):
        for j in range(rad):
            a, b = i * rad + j, i * rad + (j + 1) % rad; F.append((a, a + rad, b + rad, b))
    s = len(V); V += [centres[0], centres[-1]]
    F += [(j, (j + 1) % rad, s) for j in range(rad)]
    F += [(seg * rad + (j + 1) % rad, seg * rad + j, s + 1) for j in range(rad)]
    return np.array(V), F

# ------------------------------------------------------------------ skeleton (Mixamo names, T-pose)
S_X = R * .96; S_Y = BODY_Y + SHOULDER_Y; WRIST_D = ARM_REST - MIT_WRIST  # shoulder->wrist along the arm
HIP_Y = BODY_Y + .035
def skeleton():
    b = {'Hips': ((0, BODY_Y + .02, 0), (0, .3, 0), None), 'Spine': ((0, .3, 0), (0, .4, 0), 'Hips'),
         'Spine1': ((0, .4, 0), (0, .5, 0), 'Spine'), 'Spine2': ((0, .5, 0), (0, .66, 0), 'Spine1'),
         'Neck': ((0, .66, 0), (0, .74, 0), 'Spine2'), 'Head': ((0, .74, 0), (0, .82, 0), 'Neck'),
         'HeadTop_End': ((0, .82, 0), (0, .86, 0), 'Head')}
    for side, s in (('Left', 1), ('Right', -1)):
        x = lambda d: s * (S_X + d)
        b[side + 'Shoulder'] = ((s * .07, S_Y, 0), (x(0), S_Y, 0), 'Spine2')
        b[side + 'Arm'] = ((x(0), S_Y, 0), (x(.13), S_Y, 0), side + 'Shoulder')
        b[side + 'ForeArm'] = ((x(.13), S_Y, 0), (x(WRIST_D), S_Y, 0), side + 'Arm')
        b[side + 'Hand'] = ((x(WRIST_D), S_Y, 0), (x(WRIST_D + .1), S_Y, 0), side + 'ForeArm')
        b[side + 'HandMiddle1'] = ((x(WRIST_D + .1), S_Y, 0), (x(WRIST_D + .14), S_Y, 0), side + 'Hand')
        b[side + 'UpLeg'] = ((s * HIP_X, HIP_Y, 0), (s * HIP_X, .14, 0), 'Hips')
        b[side + 'Leg'] = ((s * HIP_X, .14, 0), (s * HIP_X, ANKLE, 0), side + 'UpLeg')
        b[side + 'Foot'] = ((s * HIP_X, ANKLE, 0), (s * HIP_X, .015, .07), side + 'Leg')
        b[side + 'ToeBase'] = ((s * HIP_X, .015, .07), (s * HIP_X, .015, .11), side + 'Foot')
        b[side + 'Toe_End'] = ((s * HIP_X, .015, .11), (s * HIP_X, .015, .14), side + 'ToeBase')
    return b

def chain(x, stops):
    """Blend weights along a chain of (bone, centre) stops with smoothstep between neighbours."""
    x = np.asarray(x, float); W = {name: np.zeros_like(x) for name, _ in stops}
    W[stops[0][0]] += x <= stops[0][1]; W[stops[-1][0]] += x > stops[-1][1]
    for (a, xa), (b, xb) in zip(stops, stops[1:]):
        inside = (x > xa) & (x <= xb); t = ss(xa, xb, x); W[a] += inside * (1 - t); W[b] += inside * t
    return W

def body_weights(V):
    y = V[:, 1]; W = chain(y, [('Hips', .23), ('Spine', .34), ('Spine1', .46), ('Spine2', .57)])
    h = .5 * ss(.62, .81, y)  # the top of the body nods with the head, at most half way
    for k in W: W[k] = W[k] * (1 - h)
    W['Neck'] = h * .45; W['Head'] = h * .55; return W
def arm_weights(side, s):
    return lambda V: chain(s * V[:, 0] - S_X, [('Spine2', -.1), (side + 'Shoulder', -.03), (side + 'Arm', .05), (side + 'ForeArm', .19), (side + 'Hand', WRIST_D + .005)])
def leg_weights(side):
    return lambda V: chain(-V[:, 1], [('Hips', -.27), (side + 'UpLeg', -.2), (side + 'Leg', -.1), (side + 'Foot', -.058)])
def foot_weights(side):
    def f(V):
        t = .6 * ss(.05, .11, V[:, 2]); return {side + 'Foot': 1 - t, side + 'ToeBase': t}
    return f

# ------------------------------------------------------------------ baked body texture (face.ts FACE_GLSL)
def fEll(px, py, rx, ry): return (np.hypot(px / rx, py / ry) - 1) * min(rx, ry)
def fArc(px, py, ra, ap, th):
    px = np.abs(px); sx, sy = math.sin(ap), math.cos(ap)
    return np.where(sy * px > sx * py, np.hypot(px - sx * ra, py - sy * ra), np.abs(np.hypot(px, py) - ra)) - th
def fSegT(px, py, a, b, w0, w1):
    bax, bay = b[0] - a[0], b[1] - a[1]; pax, pay = px - a[0], py - a[1]
    h = np.clip((pax * bax + pay * bay) / (bax * bax + bay * bay), 0, 1); return np.hypot(pax - bax * h, pay - bay * h) - (w0 + (w1 - w0) * h)

def face_masks(px, py, f, aa):
    fAA = lambda d: 1 - ss(-aa, aa, d)
    ink = np.zeros_like(px); tongue = np.zeros_like(px); st = .0088
    for s in (1, -1):
        bang = math.radians(f['browAngle']); size = f['size']
        qx, qy = px - s * .084 * (1 + (size - 1) * .3), py; rx, ry = .031 * size, .046 * size
        lid = (-ry + (ry * 1.05 + ry) * f['open']) - (qx * s) * math.tan(bang) * .9 * (bang > 0)
        eye = np.maximum(fEll(qx, qy, rx, ry), qy - lid)
        hap = fArc(qx, qy + rx * .5, rx * 1.25, 1.05, st * 1.1)
        eye = eye * (1 - f['happy']) + hap * f['happy']
        ink = np.maximum(ink, fAA(eye))
        by = min(.078 + f['browRaise'] + (size - 1) * .02, .094); bl, bw = .042, .0145
        inner = (s * .088 - s * math.cos(bang) * bl, by - math.sin(bang) * bl); outer = (s * .088 + s * math.cos(bang) * bl, by + math.sin(bang) * bl)
        ink = np.maximum(ink, fAA(fSegT(px, py, inner, outer, bw * .95, bw * .7)))
    mx, my = px, py + .088; mw = .034 * f['mouthW']; mo = f['mouthOpen']
    if f['mouth'] == 'line':
        cv = f['curve'] * .55; x = np.clip(mx, -mw, mw); y = cv * (x * x / mw - mw * .5); slope = 2 * cv * x / mw
        d = np.where(np.abs(mx) > mw, np.hypot(mx - x, my - y), np.abs(my - y) / np.sqrt(1 + slope * slope)); ink = np.maximum(ink, fAA(d - st))
    else:  # grin: open D with a tongue
        h = .012 + .022 * mo; gy = my - .004; dd = np.maximum(fEll(mx, gy, mw * 1.05, h), gy); ink = np.maximum(ink, fAA(dd))
        tongue = fAA(np.maximum(fEll(mx, gy + h * .72, mw * .55, h * .42), dd + .002))
    blush = f.get('blush', 0) * sum(np.exp(-np.hypot((px - cx) / .028, (py + .04) / .014) ** 2) for cx in (.105, -.105))
    return ink, tongue, blush

def body_texture(cfg, pts, arc, size=2048):
    body, top = srgb(TINTS[cfg['tint']][0]), srgb(TINTS[cfg['tint']][1]); toasted = cfg['tint'] == 'golden'
    v = (np.arange(size) + .5) / size; u = (np.arange(size) + .5) / size
    r = np.interp(v * arc[-1], arc, pts[:, 0]); y = np.interp(v * arc[-1], arc, pts[:, 1])
    Y, RR = y[:, None] * np.ones((1, size)), r[:, None] * np.ones((1, size)); TH = ((u - .5) * 2 * math.pi)[None, :] * np.ones((size, 1))
    ft = .085
    # Mallow.ts bodyGeo: its reversed smoothstep only darkens the outermost rim of the top face.
    k = ss(H - ft * .9, H - .004, Y) * (RR > R - ft * .2)
    if toasted: k = np.maximum(k, ss(H - .2, H - .02, Y) * .75 + (Y > .07) * .45)  # same reversed-smoothstep quirk
    C = body[None, None, :] + (top - body)[None, None, :] * (k * (1 if toasted else .85))[..., None]
    f = {**NEUTRAL, **EXPRESSIONS[cfg['face']], 'blush': cfg.get('blush', 0)}
    px, py = TH * .3, Y - .35
    front = (np.abs(px) < .2) & (py < .14) & (py > -.16) & (np.abs(TH) < math.pi / 2)
    aa = .75 * max(2 * math.pi * .3 / size, arc[-1] / size) + 1e-6
    ink, tongue, blush = (np.where(front, m, 0) for m in face_masks(px, py, f, aa))
    C = C + (np.array([1, .56, .62]) - C) * (blush * .55)[..., None]
    C = C + (np.array([.86, .36, .42]) - C) * tongue[..., None]
    C = C + (srgb('#0d0a0b') - C) * ink[..., None]
    return np.concatenate([np.clip(C, 0, 1), np.ones((size, size, 1))], axis=2)

# ------------------------------------------------------------------ materials
def material(name, color=None, image=None, rough=.72, sheen=0.):
    m = bpy.data.materials.new(name); m.use_nodes = True; m['afterglow_pbr'] = True
    p = m.node_tree.nodes['Principled BSDF']
    p.inputs['Roughness'].default_value = rough; p.inputs['Metallic'].default_value = 0
    p.inputs['Specular IOR Level'].default_value = .35
    if sheen:
        p.inputs['Sheen Weight'].default_value = sheen; p.inputs['Sheen Roughness'].default_value = .55; p.inputs['Sheen Tint'].default_value = (1, 1, 1, 1)
    if image is not None:
        t = m.node_tree.nodes.new('ShaderNodeTexImage'); t.image = image; m.node_tree.links.new(t.outputs['Color'], p.inputs['Base Color'])
    else:
        c = lin(srgb(color)); p.inputs['Base Color'].default_value = (*c, 1)
    return m

def build(cid, cfg):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    pts = profile(); pts_abs = pts + [0, BODY_Y]
    Vb, Fb, UVb, arc = lathe(pts_abs)
    img = bpy.data.images.new(f'marshmallow-{cid}-body', 2048, 2048, alpha=False)
    img.pixels.foreach_set(body_texture(cfg, pts, arc).astype(np.float32).ravel()); img.file_format = 'PNG'; img.pack()
    body_c = TINTS[cfg['tint']][0]
    mats = [material('Marshmallow', image=img, sheen=1.), material('Marshmallow limbs', body_c, sheen=.5)]
    def mat(name, color, rough):
        for i, m in enumerate(mats):
            if m.name == name: return i
        mats.append(material(name, color, rough=rough)); return len(mats) - 1
    parts = [Part(Vb, Fb, 0, body_weights, UVb)]
    wrist_r = ARM_R * .94
    for side, s in (('Left', 1), ('Right', -1)):
        n = np.array([s, 0, 0.]); S = np.array([s * S_X, S_Y, 0]); wrist = S + n * WRIST_D
        V, F = noodle(S - n * ARM_R * 1.8, S + n * .126, wrist - n * .1, wrist, ARM_R * 1.04, ARM_R * .94, .75)
        parts.append(Part(V, F, 1, arm_weights(side, s)))
        # mitten: palm down, thumb forward (Mixamo T-pose hand convention)
        c = wrist + n * MIT_WRIST; V, F = ellipsoid(c, [np.array([0, 0, MIT_W]), np.array([0, MIT_T, 0]), n * MIT_L])
        tdir = np.array([s * .55, 0, .83]); tdir /= np.linalg.norm(tdir); tc = wrist + n * (MIT_WRIST - .012) + np.array([0, 0, .05])
        Vt, Ft = ellipsoid(tc, [np.array([0, .021, 0]), np.cross(tdir, [0, 1, 0]) * .021, tdir * .036], 20, 12)
        V, F = merge([(V, F), (Vt, Ft)]); parts.append(Part(V, F, 1, lambda V, side=side: {side + 'Hand': np.ones(len(V))}))
        if cfg.get('wristbands'):
            V, F = cuff(wrist - n * .022, n, wrist_r + .0045, .036); parts.append(Part(V, F, mat('Wristband', cfg['wristbands'], .95), arm_weights(side, s)))
        hip = np.array([s * HIP_X, HIP_Y, 0]); dn = np.array([s * .12, -1, 0]); dn /= np.linalg.norm(dn); ankle = np.array([s * HIP_X, ANKLE, 0])
        V, F = noodle(hip - dn * LEG_R * 1.8, hip + dn * .07, ankle + [0, .05, 0], ankle, LEG_R * 1.06, LEG_R * .94, .45, 30, 22)
        parts.append(Part(V, F, 1, leg_weights(side)))
        sole = ankle - [0, ANKLE, 0]
        if cfg.get('shoes'):
            up = mat('Sneaker', cfg['shoes'], .6); so = mat('Sneaker sole', cfg.get('sole', '#f4f2ec'), .8)
            V, F = ellipsoid(sole + [0, .035, .022], [np.array([.07, 0, 0]), np.array([0, 0, .1]), np.array([0, .05, 0])]); parts.append(Part(V, F, up, foot_weights(side)))
            V, F = merge([elliptic_cylinder(sole + [0, .011, .022], .072, .022, .105), box(sole + [0, .078, .045], (.05, .006, .05), -.5)])
            parts.append(Part(V, F, so, foot_weights(side)))
        else:
            V, F = ellipsoid(sole + [0, .04, .018], [np.array([.068, 0, 0]), np.array([0, 0, .09]), np.array([0, .05, 0])]); parts.append(Part(V, F, 1, foot_weights(side)))
    if cfg.get('headband'):
        hb = mat('Headband', cfg['headband'], .9); y = BODY_Y + H - .1
        V, F = merge([ring_band(y - .035, y + .035, R * 1.035, R * 1.035), torus((0, y - .035, 0), (0, 1, 0), R * 1.035, .008), torus((0, y + .035, 0), (0, 1, 0), R * 1.035, .008)])
        parts.append(Part(V, F, hb, body_weights))
    if cfg.get('shorts'):
        sh = mat('Shorts', cfg['shorts'], .85); y = BODY_Y + .062
        V, F = ring_band(y - .05, y + .05, R * .99, R * 1.03, cap=True); parts.append(Part(V, F, sh, body_weights))
        # the waistband sits just outside the shorts' rim, so it never half-buries into a dashed seam
        V, F = torus((0, y + .05, 0), (0, 1, 0), R * 1.03 + .006, .01, nv=16); parts.append(Part(V, F, mat('Shorts band', '#f5f3ee', .8), body_weights))

    # armature
    arm_data = bpy.data.armatures.new(f'{cid} skeleton'); rig = bpy.data.objects.new(f'Marshmallow {cid}', arm_data)
    bpy.context.scene.collection.objects.link(rig); bpy.context.view_layer.objects.active = rig; rig.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT'); bones = {}
    for name, (head, tail, _) in skeleton().items():
        e = arm_data.edit_bones.new(name); e.head, e.tail = B(head), B(tail); e.roll = 0; bones[name] = e
    for name, (_, _, parent) in skeleton().items():
        if parent: bones[name].parent = bones[parent]; bones[name].use_connect = False
    bpy.ops.object.mode_set(mode='OBJECT')

    # one skinned mesh
    V = np.concatenate([p.V for p in parts]); F, FM, UVL, off = [], [], [], 0
    for p in parts:
        for i, face in enumerate(p.F):
            F.append(tuple(k + off for k in face)); FM.append(p.mat); UVL.append(p.UV[i] if p.UV else [(0, 0)] * len(face))
        off += len(p.V)
    me = bpy.data.meshes.new(f'marshmallow-{cid}'); me.from_pydata([tuple(B(v)) for v in V], [], F); me.update()
    for m in mats: me.materials.append(m)
    me.polygons.foreach_set('material_index', FM); me.polygons.foreach_set('use_smooth', [True] * len(F))
    uv = me.uv_layers.new(name='UVMap'); uv.data.foreach_set('uv', np.array([c for face in UVL for c in face], np.float32).ravel())
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()  # after UVs: flips carry them
    ob = bpy.data.objects.new(f'marshmallow-{cid}', me); bpy.context.scene.collection.objects.link(ob); ob.parent = rig
    mod = ob.modifiers.new('Armature', 'ARMATURE'); mod.object = rig
    groups = {name: ob.vertex_groups.new(name=name) for name in skeleton()}
    off = 0
    for p in parts:
        W = p.weights(p.V); total = sum(W.values()); total = np.where(total > 1e-9, total, 1)
        for name, w in W.items():
            w = w / total
            for i in np.nonzero(w > 1e-4)[0]: groups[name].add([int(off + i)], float(w[i]), 'REPLACE')
        off += len(p.V)

    OUT.mkdir(parents=True, exist_ok=True); out = OUT / f'marshmallow-{cid}.glb'
    bpy.ops.object.select_all(action='DESELECT'); rig.select_set(True); ob.select_set(True); bpy.context.view_layer.objects.active = rig
    bpy.ops.export_scene.gltf(filepath=str(out), export_format='GLB', use_selection=True, export_animations=False, export_extras=True,
                              export_yup=True, export_skins=True, export_def_bones=False, export_image_format='AUTO')
    print(f'MARSHMALLOW {cid}: {len(V)} vertices, {len(F)} faces, {len(arm_data.bones)} bones -> {out}')

only = sys.argv[sys.argv.index('--') + 1].split(',') if '--' in sys.argv else list(CAST)
for cid in only: build(cid, CAST[cid])
