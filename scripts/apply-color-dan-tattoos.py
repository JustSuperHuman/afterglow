"""Mr. Color v3: wrap the tattoos onto the Dan-structured skin (copy of assets/characters/mr-color/scripts/tattoo_apply.py).

Same artwork and placement list as the original; the tattoos are laid onto the v3 surface in the original arms-down
rest (where they were designed), and the rebuilt skin carries them when the arms move.

    python scripts/apply-color-dan-tattoos.py --mesh artifacts/mr-color-dan-rebuild/dense_mesh_v3.npz \n        --bones assets/characters/mr-color/hybrid/bones_rest.json --out assets/characters/mr-color/hybrid/tex_v3

Original notes:
Wrap the tattoos onto the model's skin.

    python tattoo_apply.py [--only name,name]   ->  hybrid/tex/<Tile>_tattoo.png (multiply layers, white = bare skin)

Every texel knows where it sits on the sculpt, so a tattoo is placed in 3D and lands in whatever UV tiles it covers:
  * limb   - wrapped around an arm or leg: distance along the bone and distance around it, measured on the skin;
  * planar - laid onto a broad area (back, chest) from straight in front of it;
  * cap    - laid over a rounded part from its centre outward, like a sticker pressed down from the middle.
The rose is the one lifted from the photo (tattoo_extract.py); the others are artwork in tattoo/art/: the pineapple is a
redraw of refs/tattoo_pineapple.png, the rest is red-and-black lettering (tattoo/art/make_lettering_spec.py). The material multiplies the layers onto the skin colour; `Body["tattoo"]` fades them.
"""

from pathlib import Path as _WorkspacePath
import sys as _workspace_sys
_workspace_root = _WorkspacePath(__file__).resolve().parents[1] / 'assets/characters'
_workspace_sys.path.insert(0, str(_workspace_root / "shared"))
from workspace_paths import legacy_path as _workspace_path

import cv2, json, sys, time, os
import numpy as np

ROOT = _workspace_path('F:/X-Followers/mrcolor-tripo'); H = ROOT + '/hybrid'
args = sys.argv[1:]
ONLY = args[args.index('--only') + 1].split(',') if '--only' in args else None
MESH = args[args.index('--mesh') + 1]; BONES = args[args.index('--bones') + 1]; OUTDIR = args[args.index('--out') + 1]
N = 4096
UP = np.array([0.0, 0.0, 1.0]); FWD = np.array([0.0, -1.0, 0.0])
TATTOOS = [
    # the photo's rose: inside of the left forearm, rose toward the elbow
    dict(name='rose', kind='rose', shift=0.008, ink=1.2),
    # right bicep: crown toward the shoulder, centred on the front of the arm, turned a little outward
    dict(name='pineapple', kind='limb', art='pineapple_1.png', joints=('CC_Base_R_Upperarm', 'CC_Base_R_Forearm'), tile=('Arm',), side=-1,
         centre=0.60, size=0.200, top='right', facing=(-0.50, -0.86, 0.0)),
    # ---- lettering, red and black only
    # across the shoulder blades
    dict(name='just gains', kind='planar', art='justgains_0.png', at=(0.0, 0.0, 1.410), facing=(0.0, 1.0, 0.12), size=0.300, tile=('Body', 'Arm')),
    # right forearm, thumb side (faces forward when the arm hangs), read from the elbow down to the wrist
    dict(name='one more rep', kind='limb', art='onemorerep_0.png', joints=('CC_Base_R_Forearm', 'CC_Base_R_Hand'), tile=('Arm',), side=-1,
         centre=0.50, size=0.185, top='down', forearm=True, turn=90.0, bold=1),
    # left shoulder
    dict(name='no days off', kind='limb', art='nodaysoff_1.png', joints=('CC_Base_L_Upperarm', 'CC_Base_L_Forearm'), tile=('Arm',), side=1,
         centre=0.22, size=0.135, top='up', facing=(0.93, -0.36, 0.0)),
    # outside of the left calf, read from the knee down
    dict(name='discipline', kind='limb', art='discipline_0.png', joints=('CC_Base_L_Calf', 'CC_Base_L_Foot'), tile=('Leg',), side=1,
         centre=0.40, size=0.215, top='down', facing=(0.90, 0.30, 0.0)),
    # under the right collarbone, rising with it toward the shoulder. v3: 3 cm toward the sternum and a little smaller,
    # so it stays on chest skin; Dan's layout carries the skin next to the shoulder with the arm.
    dict(name='earned, not given.', kind='planar', art='earned_0.png', at=(-0.120, 0.02, 1.395), facing=(-0.30, -1.0, 0.25), size=0.125, roll=11.0, tile=('Body', 'Arm'), bold=1),
]
t0 = time.time()
d = np.load(MESH, allow_pickle=True)
V = d['verts_final'].astype(np.float64); VN = d['normals'].astype(np.float64); tv = d['tri_verts']; tl = d['tri_loops']; tm = d['tri_mat']; uv = d['loop_uv'].astype(np.float64)
MAT = [str(x) for x in d['mat_names']]
bp = BONES
BONE = {k: np.array(v) for k, v in json.load(open(bp)).items()}
cen = V[tv].mean(1)
layers = {}


def texels(tile, tri_mask):
    """texels of a tile covered by the chosen triangles -> rows, cols, 3D point, normal"""
    mi = next(i for i, n in enumerate(MAT) if ('Skin_' + tile) in n)
    sel = np.nonzero((tm == mi) & tri_mask)[0]
    tuv = uv[tl[sel]]; tuv -= np.floor(tuv.mean(1, keepdims=True))
    px = np.stack([tuv[..., 0] * N, (1 - tuv[..., 1]) * N], -1)
    idmap = np.full((N, N), -1, np.int32)
    for k, tri in enumerate(px):
        cv2.fillConvexPoly(idmap, np.round(tri - 0.5).astype(np.int32), int(k))
    ys, xs = np.nonzero(idmap >= 0); k = idmap[ys, xs]
    a, b, c = px[k, 0], px[k, 1], px[k, 2]; p = np.stack([xs + 0.5, ys + 0.5], 1)
    v0, v1, v2 = b - a, c - a, p - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]; den[np.abs(den) < 1e-12] = 1e-12
    w1 = np.clip((v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den, -0.2, 1.2); w2 = np.clip((v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den, -0.2, 1.2)
    w0 = 1 - w1 - w2
    T = tv[sel][k]
    P = V[T[:, 0]] * w0[:, None] + V[T[:, 1]] * w1[:, None] + V[T[:, 2]] * w2[:, None]
    Nn = VN[T[:, 0]] * w0[:, None] + VN[T[:, 1]] * w1[:, None] + VN[T[:, 2]] * w2[:, None]
    return ys, xs, P, Nn / (np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-12)


def sample(decal, col, row):
    npad = (-len(col)) % 4096                                             # remap wants maps under 32k wide
    cm = np.concatenate([col, np.full(npad, -10.0)]).astype(np.float32).reshape(-1, 4096); rm = np.concatenate([row, np.full(npad, -10.0)]).astype(np.float32).reshape(-1, 4096)
    return cv2.remap(decal, cm, rm, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(1, 1, 1)).reshape(-1, 3)[:len(col)]


def put(tile, ys, xs, val):
    if tile not in layers: layers[tile] = (np.ones((N, N, 3), np.float32), np.zeros((N, N), bool))
    lay, cov = layers[tile]
    lay[ys, xs] *= val; cov[ys, xs] = True


def artwork(name, bold=0):
    """generated flash on white paper -> healed ink: paper becomes bare skin, blacks let a little skin through"""
    im = cv2.imread(f'{ROOT}/tattoo/art/{name}').astype(np.float32) / 255
    paper = np.median(np.concatenate([im[:12].reshape(-1, 3), im[-12:].reshape(-1, 3), im[:, :12].reshape(-1, 3), im[:, -12:].reshape(-1, 3)]), axis=0)
    lay = np.clip(im / paper, 0, 1)
    ink = 1 - lay.min(2)
    a = np.clip((ink - 0.035) / 0.07, 0, 1); a = (a * a * (3 - 2 * a))[..., None]
    grey = lay.mean(2, keepdims=True)
    lay = grey + (lay - grey) * 0.92                                       # healed colour is a little less saturated than fresh flash
    lay = 1 - a * 0.90 * (1 - lay)
    ys, xs = np.nonzero(a[..., 0] > 0.5)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    lay = lay[y0:y1, x0:x1]
    if bold: lay = cv2.erode(lay, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * bold + 1, 2 * bold + 1)))      # hairlines a needle could not hold are thickened
    lay = cv2.GaussianBlur(lay, (0, 0), 0.7)
    return np.ascontiguousarray(cv2.copyMakeBorder(lay, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(1, 1, 1)))


def limb_frame(j0, j1):
    a, b = BONE[j0], BONE[j1]; u = b - a; L = float(np.linalg.norm(u)); return a, u / L, L


def perp(v, u):
    v = np.asarray(v, float) - u * (np.asarray(v, float) @ u); return v / np.linalg.norm(v)


def limb_coords(P, a, u, L, ref0, ref1=None):
    """t along the bone, distance from it, and the angle around it from the reference direction (which may turn from ref0 to ref1)"""
    t = (P - a) @ u / L
    q = P - a - np.outer(t * L, u); r = np.linalg.norm(q, axis=1)
    side = np.cross(u, ref0)
    phi = np.arctan2(q @ side, q @ ref0)
    twist = 0.0 if ref1 is None else float(np.arctan2(ref1 @ side, ref1 @ ref0))
    delta = phi - np.clip(t, 0, 1) * twist
    return t, r, (delta + np.pi) % (2 * np.pi) - np.pi, twist


def forearm_refs(c):
    """inner side of the forearm: the elbow crease looks forward, the palm side at the wrist; the skin turns between them"""
    a, u, L = limb_frame(f'CC_Base_{c}_Forearm', f'CC_Base_{c}_Hand')
    w, mid, idx, pk = (BONE[f'CC_Base_{c}_{n}'] for n in ('Hand', 'Mid1', 'Index1', 'Pinky1'))
    palm = np.cross(mid - w, idx - pk) * (1 if c == 'L' else -1)
    thumb = perp(idx - pk, u)
    return a, u, L, perp(FWD, u), perp(palm, u), float(np.sign(np.cross(perp(palm, u), thumb) @ u))


for T in TATTOOS:
    if ONLY and T['name'] not in ONLY: continue
    if T['kind'] == 'rose':
        meta = json.load(open(ROOT + '/tattoo/meta.json'))
        decal = cv2.imread(ROOT + '/tattoo/decal.png', cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535 * meta['gain']
        if True: a, u, L, f_e, palm, sgn = forearm_refs('L')
        else:                                                              # joints saved by the base build, in the pose of the arrays
            E, Wr, mid, idx, pinky = d['tattoo_frame'][:5]; u = Wr - E; L = float(np.linalg.norm(u)); u /= L; a = E
            f_e = perp(FWD, u); palm = perp(np.cross(mid - Wr, idx - pinky), u); sgn = float(np.sign(np.cross(palm, perp(idx - pinky, u)) @ u))
        tt = (cen - a) @ u / L
        mask = (cen[:, 0] > 0) & (tt > -0.05) & (tt < 1.08) & (np.linalg.norm(cen - a - np.outer(tt * L, u), axis=1) < 0.09)
        ys, xs, P, Nn = texels('Arm', mask)
        t, r, delta, twist = limb_coords(P, a, u, L, f_e, palm)
        ppm = (meta['x_wrist'] - meta['x_elbow']) / L
        col = meta['x_elbow'] + (t * L - T['shift']) * ppm - meta['x0']
        row = meta['centre_row'] - sgn * delta * r * ppm                    # thumb side is the top of the photo
        val = np.clip(sample(decal, col, row), 0.02, 1.2) ** T['ink']
        val[np.abs(delta) > 2.6] = 1.0
        put('Arm', ys, xs, np.minimum(val, 1.15))
        ink = val.min(1) < 0.9
        print('rose: forearm %.1f cm, skin turns %.0f deg, %d inked texels, t %.2f..%.2f' % (L * 100, np.degrees(twist), ink.sum(), t[ink].min(), t[ink].max()), flush=True)
        continue
    decal = artwork(T['art'], T.get('bold', 0)); dh, dw = decal.shape[:2]
    if T['kind'] == 'limb':
        a, u, L = limb_frame(*T['joints'])
        if T.get('forearm'):
            c = 'L' if T['side'] > 0 else 'R'
            _, _, _, f_e, palm, sgn = forearm_refs(c)
            ref0, ref1, turn = f_e, palm, sgn * np.radians(T.get('turn', 0.0))       # + turn = toward the thumb side
        else:
            ref0, ref1, turn = perp(T['facing'], u), None, 0.0
        tt = (cen - a) @ u / L
        mask = (np.sign(cen[:, 0]) == T['side']) & (tt > -0.15) & (tt < 1.15) & (np.linalg.norm(cen - a - np.outer(tt * L, u), axis=1) < 0.16)
        long_px = dh if T['top'] == 'up' else dw
        ppm = long_px / T['size']
        for tile in T['tile']:
            ys, xs, P, Nn = texels(tile, mask)
            t, r, delta, twist = limb_coords(P, a, u, L, ref0, ref1)
            delta = (delta - turn + np.pi) % (2 * np.pi) - np.pi
            along = (t - T['centre']) * L                                    # metres toward the far joint
            if T['top'] == 'up': col = dw / 2 - delta * r * ppm; row = dh / 2 + along * ppm
            elif T['top'] == 'right': col = dw / 2 - along * ppm; row = dh / 2 - delta * r * ppm   # the art's right-hand side points to the near joint
            else: col = dw / 2 + along * ppm; row = dh / 2 + delta * r * ppm                       # 'down': it reads from the near joint to the far one
            val = sample(decal, col, row); val[np.abs(delta) > 2.4] = 1.0
            put(tile, ys, xs, val)
            ink = val.min(1) < 0.9
            print('%s: %s tile, %d inked texels, t %.2f..%.2f, around %.0f..%.0f deg, %.1f cm long' % (
                T['name'], tile, ink.sum(), t[ink].min(), t[ink].max(), np.degrees(delta[ink].min()), np.degrees(delta[ink].max()), T['size'] * 100), flush=True)
    elif T['kind'] == 'planar':
        # a broad, fairly flat area (back, chest): the art is laid on from straight in front of it
        C = np.array(T['at'], float); f = np.array(T['facing'], float); f /= np.linalg.norm(f)
        e_up = perp(UP, f); e_right = np.cross(e_up, f)
        a_ = np.radians(T.get('roll', 0.0)); e_right, e_up = e_right * np.cos(a_) + e_up * np.sin(a_), e_up * np.cos(a_) - e_right * np.sin(a_)
        ppm = dw / T['size']
        mask = (np.linalg.norm((cen - C) - np.outer((cen - C) @ f, f), axis=1) < T['size'] * 0.9) & ((cen - C) @ f > -0.02) & ((cen - C) @ f < 0.30)
        for tile in T['tile']:
            ys, xs, P, Nn = texels(tile, mask)
            w = P - C
            col = dw / 2 + (w @ e_right) * ppm; row = dh / 2 - (w @ e_up) * ppm
            val = sample(decal, col, row)
            val[(Nn @ f < 0.15) | (w @ f < 0.0)] = 1.0                   # only the skin that faces us, and not through to the far side
            put(tile, ys, xs, val)
            ink = val.min(1) < 0.9
            print('%s: %s tile, %d inked texels, %.1f cm wide, x %.2f..%.2f, z %.2f..%.2f' % (
                T['name'], tile, ink.sum(), T['size'] * 100, P[ink, 0].min(), P[ink, 0].max(), P[ink, 2].min(), P[ink, 2].max()), flush=True)
    else:
        c0 = BONE[T['centre_bone']]; dn_ = BONE[T['toward']] - c0; dn_ /= np.linalg.norm(dn_)
        C = c0 + dn_ * T['along']
        f = np.array(T['facing'], float); f /= np.linalg.norm(f)
        e_up = perp(UP, f); e_right = np.cross(e_up, f)
        mask = np.linalg.norm(cen - C, axis=1) < 0.20
        ppm = max(dh, dw) / T['size']
        Rs = []
        for tile in T['tile']:
            ys, xs, P, Nn = texels(tile, mask)
            w = P - C; rr = np.linalg.norm(w, axis=1); v = w / rr[:, None]
            Rs.append(rr[(v @ f > 0.9) & (Nn @ f > 0.5)])
        R = float(np.median(np.concatenate(Rs)))                             # how far the skin sits from the centre, facing us
        for tile in T['tile']:
            ys, xs, P, Nn = texels(tile, mask)
            w = P - C; rr = np.linalg.norm(w, axis=1); v = w / rr[:, None]
            th = np.arccos(np.clip(v @ f, -1, 1))
            vt = v - np.outer(v @ f, f); vt /= np.linalg.norm(vt, axis=1, keepdims=True) + 1e-12
            col = dw / 2 + R * th * (vt @ e_right) * ppm; row = dh / 2 - R * th * (vt @ e_up) * ppm
            val = sample(decal, col, row)
            val[(th > np.radians(100)) | (Nn @ f < -0.25) | (rr > R * 1.6)] = 1.0     # not through to the far side or onto the chest
            put(tile, ys, xs, val)
            ink = val.min(1) < 0.9
            print('%s: %s tile, %d inked texels, skin %.1f cm from the centre, out to %.0f deg' % (T['name'], tile, ink.sum(), R * 100, np.degrees(th[ink].max()) if ink.any() else 0), flush=True)

if ONLY:
    print('--only: layers not written'); sys.exit(0)
for tile in ('Arm', 'Body', 'Leg'):
    if tile not in layers: layers[tile] = (np.ones((N, N, 3), np.float32), np.ones((N, N), bool))
for tile, (lay, cov) in layers.items():
    for _ in range(6):                                                       # carry the ink a few texels past the UV island edges
        er = cv2.erode(lay, np.ones((3, 3), np.uint8)); lay[~cov] = er[~cov]
    cv2.imwrite(f'{OUTDIR}/{tile}_tattoo.png', np.clip(lay * 255, 0, 255).astype(np.uint8))
    print('wrote', f'{tile}_tattoo.png', flush=True)
print('TATTOO_APPLY_DONE  [%.0fs]' % (time.time() - t0))
