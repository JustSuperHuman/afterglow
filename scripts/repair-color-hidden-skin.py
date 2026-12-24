"""Skin and garment maps for the Color dancers: what the arms-down sculpt left wrong in the paint.

    python scripts/repair-color-hidden-skin.py --character mr-color|ms-color [--work artifacts/color-shoulders] [--out DIR]

Both dancers were painted on a sculpt that stands still with its arms hanging. Posed, the paint shows what that left:
- skin the sculpt hid (armpit, inner arm, flank under the arm) is a guess with the contact shadow baked in. It is
  repainted: the tone of the visible skin around it, carried across the mesh surface, with the texture of that skin
  mirrored into it; its normal map is the reference body's, which has no crease drawn where the arm used to press;
- contact shadows baked where one part of the body stood against another (inner thighs, under the glutes, the groin,
  arm against flank) and the patches painted on the knees read as stains once the body moves. Their tone is evened to
  the skin around them; pores, mottling and hair stay as painted;
- garments painted into the skin maps (her top, both pairs of shorts) have ragged outlines, flecks, and skin stained
  by the cloth beside them. Each outline is redrawn as one smooth curve on the body's surface (see GARMENTS);
- two tiles painted at different times (Mr. Color's Body is from his later model, his Arm from the earlier one) differ
  in tone and in how strongly the skin is mottled where they meet. They are brought together along the seam;
- tattoo ink (Mr. Color) on repainted skin is kept whole where the artwork runs on into it, and a fragment that lies
  mostly on skin the sculpt hid is taken out whole;
- Mr. Color's thighs were painted, and their normal map drawn, with every muscle as separate cords, which the rebuild
  takes out of the surface (color_physique.py). The paint's stripes between the scale of a pore and that of a muscle
  are taken down with them, and the normal map keeps only its finest detail there.
Everything that must agree across a seam between two UV tiles is worked out per vertex of the mesh (color_maps.py).
Reads <work>/<character>/rebuild.npz, visibility.npy and the source maps; writes <work>/<character>/tex/<file>, named
as the source map is, which the export uses in place of the source map of that name.
"""
import argparse, sys
from pathlib import Path
import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import color_skin as cskin
import color_recon as recon
import color_maps as cm
import color_physique as phys

ROOT = Path(__file__).resolve().parents[1]
MR = ROOT / 'assets/characters/mr-color/hybrid/tex'; MR_LATER = Path('F:/Color-Models/mr-color/hybrid/tex'); MS = Path('F:/Color-Models/ms-color/b/hybrid/tex')
TILES = {0: 'Head', 1: 'Body', 2: 'Arm', 3: 'Leg'}                           # material slot -> UV tile (CC4 lays each one unit further along U)
MAPS = {
    # Mr. Color's torso surface comes from his October 12-15 model (see rebuild-color-shoulders.py), so the Body tile
    # uses that model's maps, which were repainted for those lats; the other tiles stay with the sculpt the arms come
    # from (his Leg maps carry `_feet` in their names). His Head tile has no garment and agrees with Body: left alone.
    # dark: the brightest channel below which a texel is cloth, not skin. His shorts' waistband is painted as a band
    # of dark red-brown between the skin and the black (it read as a smudge on the skin); it is cloth, and his skin
    # is nowhere near as dark. Her skin is, so only her garments' black counts.
    'mr-color': dict(tiles=(1, 2, 3), cloth=('Body', 'Leg'), dark=.36,
                     base={'Body': MR_LATER / 'Body_base.png', 'Arm': MR / 'Arm_base.png', 'Leg': MR / 'Leg_base_feet.png'},
                     tattoo={'Body': MR / 'Body_tattoo.png', 'Arm': MR / 'Arm_tattoo.png', 'Leg': MR / 'Leg_tattoo.png'},
                     nrm={'Body': MR_LATER / 'Body_nrm.png', 'Arm': MR / 'Arm_nrm.png', 'Leg': MR / 'Leg_nrm_feet.png'},
                     rough={'Body': MR / 'Body_rough.png', 'Leg': MR / 'Leg_rough_feet.png'}),
    'ms-color': dict(tiles=(0, 1, 2, 3), cloth=('Head', 'Body', 'Arm', 'Leg'), dark=.17, specks=True,
                     base={t: MS / f'{t}_base.png' for t in TILES.values()}, tattoo={},
                     nrm={t: MS / f'{t}_nrm.png' for t in ('Body', 'Arm')}, rough={t: MS / f'{t}_rough.png' for t in TILES.values()}),
}
# Garments painted into the skin maps. Ms. Color's top and shorts are paint on a bare body: no relief follows their
# hems, so an outline is only what the brush left, and it was brushed on the arms-down sculpt: scalloped along the
# armholes, a guess under the arm, flecks of skin in the cloth and of cloth on the skin. Mr. Color's shorts are
# sculpted, but painted with a frayed rim and a red-brown smudge on the skin beside it. A garment runs over several
# tiles (her top: Body, the shoulder end of Arm, the collar end of Head). Each outline is redrawn as one smooth curve
# on the body's surface, the same on both sides, and cloth, skin and roughness are repainted to it.
#   pick    which patch of cloth on the body: the highest or the lowest
#   smooth  metres: the outline may not wander at a smaller scale than this
#   guess   times `smooth` where the sculpt hid the skin (the hem under the arm)
#   edge    metres over which cloth gives way to skin
#   stitch  how much darker the line just inside the hem is drawn
#   stain   metres of skin beside the old cloth whose tone the cloth spoiled
#   cloth   'flat': one colour, prints kept (her garments); 'source': the paint as it is, less `rim` texels of its
#           frayed edge (his shorts, which have seams and folds painted on them)
GARMENTS = {
    'ms-color': [dict(name='top', pick='highest', smooth=.012, guess=2.5, edge=.0007, stitch=.14, stain=.004, cloth='flat', rim=8),
                 dict(name='shorts', pick='lowest', smooth=.010, guess=1.0, edge=.0007, stitch=.14, stain=.004, cloth='flat', rim=8)],
    'mr-color': [dict(name='shorts', pick='lowest', smooth=.008, guess=1.0, edge=.0009, stitch=0.0, stain=.018, cloth='source', rim=10)],
}
PRINT = 60000                                                                 # texels: bright islands in cloth smaller than this are prints or flecks, not skin
# How far the tone is evened (0..1): `contact` where another part of the body stood against the skin in the sculpt,
# `knee` round the knee joint (front and back).
EVEN = {'mr-color': dict(contact=.9, knee=.5), 'ms-color': dict(contact=.9, knee=.8)}
CORD_PAINT = .7; CORD_RELIEF = .85                                           # how far the legs' painted stripes and normal-map cords are taken down (0..1)
SEAM_REACH = .05                                                              # metres over which two tiles are brought together at a seam
PARTS = (('head', ('Head', 'Facial', 'Jaw', 'Eye', 'Teeth', 'Tongue', 'Neck')), ('foot', ('Foot', 'Toe')),
         ('hand', ('Hand', 'Thumb', 'Index', 'Mid', 'Ring', 'Pinky')), ('arm', ('Upperarm', 'Forearm', 'Elbow', 'Clavicle')), ('leg', ('Thigh', 'Calf', 'Knee')))


def body_parts(names, idx, w, side):
    """For every vertex: which part of the body moves it most (0 torso, then PARTS, arms and legs per side)."""
    n = len(idx); score = np.zeros((n, len(PARTS) + 1))
    for j, name in enumerate(names):
        hit = (idx == j); wj = (w * hit).sum(1)
        if not wj.any(): continue
        k = next((i + 1 for i, (_, keys) in enumerate(PARTS) if any(key in name for key in keys)), 0)
        score[:, k] += wj
    part = score.argmax(1); part = np.where(part >= 4, part * 2 + (side < 0), part)   # arms and legs: one part a side
    return part


def contact(P, F, part, casts, reach=.07):
    """How closely another part of the body stands in front of each vertex of the sculpt (1 touching .. 0 beyond
    `reach` metres): where its shadow was painted into the skin. Only the parts in `casts` count (torso, arms and
    legs; a hand hanging beside the thigh left no shadow worth the paint under it)."""
    N = cskin.vertex_normals(P, F); tree = cKDTree(P); out = np.zeros(len(P))
    for d in (.006, .012, .02, .03, .045, .06, reach):
        gap, hit = tree.query(P + N * d)
        other = (part[hit] != part) & casts[hit] & (gap < .6 * d)             # something of another part is nearer to that point than this vertex is
        out = np.maximum(out, other * (1 - cm.smoothstep((d - .025) / (reach - .025))))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--character', required=True, choices=list(MAPS)); ap.add_argument('--work', type=Path, default=ROOT / 'artifacts/color-shoulders')
    ap.add_argument('--cloth', type=float, help='brightest channel below which a texel is cloth, not skin (default: `dark` of the character)')
    ap.add_argument('--out', type=Path, help='write the maps here instead of <work>/<character>/tex')
    ap.add_argument('--skip', default='', help='comma list of passes to leave out: seams, even, garments, ink (to compare)')
    ap.add_argument('--fields', type=Path, help='also save the per-vertex fields here (.npz), to look at them on the mesh')
    a = ap.parse_args(); skip = set(a.skip.split(','))
    # (every array of the rebuild is read at once: it may be rewritten while this runs)
    work = a.work / a.character; z = dict(np.load(work / 'rebuild.npz', allow_pickle=True)); out_dir = a.out or work / 'tex'; out_dir.mkdir(parents=True, exist_ok=True)
    maps = MAPS[a.character]; ref = a.work / 'reference-skin'; slots = maps['tiles']; even = EVEN[a.character]; dark = a.cloth or maps['dark']
    garments = [] if 'garments' in skip else GARMENTS.get(a.character, [])
    P = z['bind'].astype(float); n = len(P); F = z['tris']; trust = z['trust']; domain = z['domain']
    tl, tp = cskin.tri_loops(z['loop_start'], z['loop_total']); tri_mat = z['poly_mat'][tp]; luv = z['loop_uv'].astype(np.float64)
    luv[:, 0] -= np.floor(luv[:, 0])
    edges = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); edges.sort(1); edges = np.unique(edges, axis=0)
    lap = recon.Laplacian(n, edges); L, area = recon.cot_laplacian(P, F)
    base = {TILES[s]: cm.read(maps['base'][TILES[s]], cv2.IMREAD_COLOR).astype(np.float32) / 255 for s in slots}
    source = {t: img.copy() for t, img in base.items()} if maps.get('specks') else base   # (her Leg map has a purple dab on the left kneecap)
    for t, img in base.items():
        if maps.get('specks') and cm.remove_specks(img): print('  %s: stray dabs of colour taken out of the skin' % t)

    # ---- skin the sculpt hid: all of it where hidden, fading with visibility, nothing far from the shoulders
    near = domain.astype(float)
    for _ in range(6): near = np.maximum(near, (lap.A @ near > 0).astype(float))
    hidden = (1 - trust) * near; hidden[z['fill']] = 1
    for _ in range(3): hidden = np.maximum(hidden, .5 * hidden + .5 * (lap.Avg @ hidden))
    patch = cm.feather(lap, np.clip(hidden, 0, 1))                             # how far each vertex's skin is repainted

    # ---- what the paint says at each vertex, tile by tile: skin tone, share of cloth, strength of fine detail
    old = {}; printed = {}; tone = {}; energy = {}; share = {}; cloth_share = np.zeros(n); cloth_wide = np.zeros(n); corners = np.zeros(n)
    for s in slots:
        t = TILES[s]; img = base[t]; size = img.shape[0]; sel = np.where(tri_mat == s)[0]; loops = tl[sel].ravel(); verts = F[sel].ravel()
        x = np.clip((luv[loops, 0] * size).astype(int), 0, size - 1); y = np.clip(((1 - luv[loops, 1]) * size).astype(int), 0, size - 1)
        isle = cm.island(size, luv[tl[sel]])
        old[t], printed[t] = cm.cloth_texels(img, dark, PRINT) if t in maps['cloth'] and garments else (np.zeros(isle.shape, bool), np.zeros(isle.shape, bool))
        skin = isle & ~cm.grow(old[t], 9)                                      # (the nine texels beside cloth are stained by it)
        soft, part_skin = cm.normblur(img, skin, 10); room = np.maximum(cv2.GaussianBlur(isle.astype(np.float32), (0, 0), 10), 1e-4)
        wide_tone, _ = cm.normblur(img, skin, 32)
        fine = np.log((img + .004) / (wide_tone + .004)).mean(2); strength = np.sqrt(np.maximum(cm.normblur(fine * fine, skin, 24)[0], 0))
        count = np.bincount(verts, minlength=n); here = count > 0; per = lambda field: np.bincount(verts, weights=field[y, x], minlength=n) / np.maximum(count, 1)
        tone[s] = np.stack([per(soft[..., k]) for k in range(3)], 1); energy[s] = per(strength); share[s] = np.where(here, per(part_skin / room), 0)
        inked = (old[t] & isle).astype(np.float32)
        for sigma, total in ((8, cloth_share), (20, cloth_wide)):             # averaged inside the island: the gutter is neither
            total += np.bincount(verts, weights=(cv2.GaussianBlur(inked, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(isle.astype(np.float32), (0, 0), sigma), 1e-3))[y, x], minlength=n)
        corners += count
    seen = corners > 0; cloth_share[seen] /= corners[seen]; cloth_wide[seen] /= corners[seen]
    inks = [base[t][old[t] & (base[t].max(2) < .17)][::97] for t in old if old[t].any()]
    black = np.median(np.concatenate(inks), axis=0) if inks else np.zeros(3)   # the cloth's colour

    # ---- garments: one outline each, on the surface
    outlines = [cm.garment_outline(g, P, F, lap, L, area, cloth_share, cloth_wide, seen, np.clip(hidden, 0, 1)) for g in garments]
    zone = np.zeros(n, bool); cut = np.zeros(n, bool); stained = np.zeros(n, bool)
    for o in outlines: zone |= o['zone']; cut |= o['cut']; stained |= o['stained']
    cloth = cut | (~zone & (cloth_share > .5))                                # no skin tone here, and none may cross

    # ---- where the tone is evened: another part of the body stood against the skin, or it is the knee
    names = [str(b) for b in z['bone_names']]; part = body_parts(names, z['idx'], z['w'], z['side'])
    limb = (part == 0) | (part >= 8)                                         # torso, arms and legs: not the head, hands or feet
    ao = np.load(work / 'visibility.npy')[:, 0]
    against = contact(z['clean'].astype(float), F, part, limb) * cm.smoothstep((.9 - ao) / .3) * limb
    for _ in range(4): against = .5 * against + .5 * (lap.Avg @ against)
    against = cm.smoothstep(against / .6)
    joint = {str(b): h for b, h in zip(z['bone_names'], z['bone_head'])}; round_knee = np.zeros(n)
    for c in 'LR':                                                            # the knee, front and back: the leg within a hand's breadth of the joint
        round_knee = np.maximum(round_knee, (1 - cm.smoothstep((np.linalg.norm(P - joint[f'CC_Base_{c}_Calf'], axis=1) - .07) / .07)) * (part >= 10))
    for _ in range(4): round_knee = .5 * round_knee + .5 * (lap.Avg @ round_knee)
    if 'even' in skip: against *= 0; round_knee *= 0
    evened = np.maximum(even['contact'] * against, even['knee'] * round_knee) * ~cloth   # by how much the tone is evened
    # ---- cords: where the rebuild took corded relief out of the surface, the paint and the normal map follow
    fairing = (phys.PROPORTIONS.get(a.character) or {}).get('fair'); corded = np.zeros(n)
    if fairing and 'cords' not in skip:
        hold = lambda keys: (z['w'] * np.array([any(k in nm for k in keys) for nm in names])[z['idx']]).sum(1)
        corded = phys.cords(hold, lap, fairing, seat=False) * ~cloth
    distrust = np.clip(np.maximum.reduce([patch, against, round_knee, stained.astype(float)]), 0, 1)   # where the paint's own tone is not the one to keep

    # ---- two tiles that differ where they meet are brought together along the seam
    sound = {s: (share[s] > .9) & (distrust < .25) & ~zone & ~cloth for s in slots}
    if 'seams' in skip: gain = {s: np.zeros((n, 3)) for s in slots}; power = {s: np.ones(n) for s in slots}
    else: gain, power = cm.seam_match(F, tri_mat, list(slots), tone, energy, sound, lap, L, area, SEAM_REACH)

    # ---- the tone every vertex should have: its own where the paint is sound, its neighbours' where it is not
    # (screened diffusion on the surface, the skin's own graph: cloth is cut out of it)
    col = np.zeros((n, 3)); weight = np.zeros(n)
    for s in slots: col += share[s][:, None] * tone[s] * np.exp(gain[s]); weight += share[s]
    has = weight > .05; col[has] /= weight[has, None]
    ri = np.where(seen & ~cloth)[0]; conf = (1 - distrust[ri]) ** 3 * cm.smoothstep((weight[ri] - .3) / .5)   # (no say where there is hardly any skin in the paint)
    Ar = lap.A[ri][:, ri]; deg = np.asarray(Ar.sum(1)).ravel(); hold = (conf * 2.0 + 1e-6) * np.maximum(deg, 1)
    solve = spla.factorized((sp.diags(deg) - Ar + sp.diags(hold)).tocsc())
    target = col.copy(); target[ri] = np.stack([solve(hold * col[ri, k]) for k in range(3)], 1)
    print(a.character, 'skin repainted on %d vertices, tone evened on %d (contact %d, knees %d), beside garments on %d' % (
        int((patch > .5).sum()), int((evened > .3).sum()), int((against > .5).sum()), int((round_knee > .5).sum()), int((stained & ~cloth).sum())))
    if a.fields: np.savez_compressed(a.fields, patch=patch, evened=evened, against=against, knee=round_knee, stained=stained, zone=zone, cloth=cloth, target=target, col=col,
                                     **{f'gain{s}': gain[s] for s in slots}, **{f'power{s}': power[s] for s in slots})

    # ---- each tile
    levels = {}                                                                # roughness of skin and of cloth, from the first tile that shows both
    for s in slots:
        t = TILES[s]; img = base[t]; size = img.shape[0]; sel = np.where(tri_mat == s)[0]
        chart = cm.Chart(size, luv[tl[sel]], F[sel]); isle = chart.cover
        banded = chart.faces(zone[F[sel]].all(1))                              # texels of the bands round the garments' outlines
        cover = np.zeros(isle.shape, np.float32); drawn = []                   # the garments' new cover (0..1), from their outlines
        for g, o in zip(garments, outlines):
            band = chart.faces(o['zone'][F[sel]].all(1))
            if band.any(): depth = chart.draw(o['inside']); drawn.append((g, band, depth)); cover = np.maximum(cover, np.clip(.5 + depth / g['edge'], 0, 1) * band)
        skin = isle & ~cm.grow(old[t], 9); spoiled = cm.grow(old[t], 9) & banded & (cover < 1)   # cloth-stained texels that will show as skin: no paint to keep
        want = chart.draw(target); wide_tone, room = cm.normblur(img, skin, 32)
        wide_tone = np.where(room[..., None] > .05, wide_tone, want)
        stress = chart.draw(power[s]); detail = np.clip((img + .004) / (wide_tone + .004), .25, 4.0) ** stress[..., None]
        lift = np.exp(chart.draw(gain[s])); out = wide_tone * lift * detail     # the source, brought to its neighbour tiles
        # tone evened: the paint's own low frequencies exchanged for the target's (finer beside a garment, where the
        # stain is narrow), by as much as the vertex fields ask
        beside = chart.draw(stained.astype(float)); mend = chart.draw(patch); by = np.maximum.reduce([chart.draw(evened), beside, mend])
        local = wide_tone
        if beside.max() > .01:
            close, room12 = cm.normblur(img, skin, 12); close = np.where(room12[..., None] > .05, close, want); local = wide_tone + beside[..., None] * (close - wide_tone)
        out *= np.clip((want + .004) / (local * lift + .004), .4, 2.5) ** by[..., None]
        # cords: the paint's stripes between the scale of a pore and that of a muscle are taken down (legs only)
        tame = chart.draw(corded) * skin if t == 'Leg' and corded.max() > .01 else np.zeros(isle.shape, np.float32)
        if tame.max() > .01:
            px = size / 4096; pore, _ = cm.normblur(out, skin, 3 * px); broad, room40 = cm.normblur(out, skin, 40 * px)
            stripes = np.where(room40[..., None] > .05, (pore + .004) / (broad + .004), 1.0)
            out = out * np.clip(stripes, .5, 2.0) ** (-CORD_PAINT * tame[..., None])
        # repainted: the target tone with the texture of the sound skin beside it mirrored in
        mend = np.maximum(mend, spoiled) * isle
        if mend.max() > .01:
            clean = skin & (mend < .05); texture, _ = cm.mirror_fill(detail, clean, mend > .01)
            texture, _ = cm.swatch_fill(texture, detail, clean & (by < .05), mend > .01)
            out = out * (1 - mend[..., None]) + want * texture * mend[..., None]
        # (cloth away from its outline keeps its paint, and so does every texel none of the above asked to change)
        asked = (by > 1e-3) | (mend > 1e-3) | (np.abs(lift - 1).max(2) > 1e-3) | (np.abs(stress - 1) > 1e-3) | (tame > 1e-3)
        out = np.where((isle & asked & (banded | ~old[t]))[..., None], np.clip(out, 0, 1), img)
        kept = None; band_all = np.zeros(isle.shape, bool)
        for g, band, depth in drawn:
            out, alpha, kept_g = cm.paint_garment(g, img, old[t], printed[t], out, depth, band, black)
            moved = int((band & ((alpha[..., 0] > .5) != old[t])).sum()); band_all |= band
            kept = kept_g[..., 0] if kept is None else np.where(band, kept_g[..., 0], kept)
            print('  %s: %s repainted over %.2f%% of the tile; %d texels changed between cloth and skin' % (t, g['name'], 100 * float(band.mean()), moved))
        changed = isle & (np.abs(out - source[t]).max(2) > 1 / 255)
        cm.save(out_dir / maps['base'][t].name, np.clip(cm.pad(out, isle) * 255 + .5, 0, 255).astype(np.uint8))
        print('  %s: %.2f%% of the tile repainted, %.2f%% changed in all' % (maps['base'][t].name, 100 * float((mend > .5).mean()), 100 * float(changed.mean())))
        if band_all.any() and t in maps['rough']:                             # roughness follows the new outline
            rough = cm.read(maps['rough'][t], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255; assert rough.shape == isle.shape, t
            for key, where, anywhere in (('skin', band_all & ~spoiled & (cover < .01), isle & ~cm.grow(old[t], 9)), ('cloth', band_all & old[t] & (kept > .99) & (cover > .99) & ~printed[t], cm.shrink(old[t], 9))):
                if key not in levels: levels[key] = float(np.median(rough[where] if where.sum() > 100 else rough[anywhere]))
            redo = (rough * ~spoiled + levels['skin'] * spoiled) * (1 - cover) + (rough * kept + levels['cloth'] * (1 - kept)) * cover
            cm.save(out_dir / maps['rough'][t].name, np.clip(cm.pad(np.where(band_all, redo, rough), isle) * 255 + .5, 0, 255).astype(np.uint8))
        if t in maps['tattoo'] and 'ink' not in skip:
            ink, dropped, pieces = cm.keep_ink(cm.read(maps['tattoo'][t], cv2.IMREAD_COLOR).astype(np.float32) / 255, mend)
            if dropped or t in maps['nrm']: cm.save(out_dir / maps['tattoo'][t].name, np.clip(ink * 255 + .5, 0, 255).astype(np.uint8))
            print('  %s: %d of %d pieces of ink lay mostly on repainted skin and were taken out' % (maps['tattoo'][t].name, dropped, pieces))
        if t in maps['nrm'] and ((ref / f'{t}_nrm.png').is_file() or tame.max() > .01):
            # Normal map. The sculpt's carries the relief of the standing pose: a crease where the arm pressed, and
            # nothing but a guess on the skin it hid. On repainted skin it becomes the reference body's finest detail
            # (pores) on a level surface, and where another part of the body stood against the skin it keeps only its
            # own finest detail: the mesh gives the form there, not a relief drawn for one pose.
            nm = cm.read(maps['nrm'][t], cv2.IMREAD_COLOR).astype(np.float32) / 255
            rn = cm.read(ref / f'{t}_nrm.png', cv2.IMREAD_COLOR).astype(np.float32) / 255 if (ref / f'{t}_nrm.png').is_file() else nm   # (the legs have no repainted skin to take the reference's)
            rn = cv2.resize(rn, (nm.shape[1], nm.shape[0]), interpolation=cv2.INTER_CUBIC); fit = lambda w: (cv2.resize(w, (nm.shape[1], nm.shape[0])) if w.shape != nm.shape[:2] else w)[..., None]
            level = np.array([1, .5, .5], np.float32); pores = lambda img: level + img - cv2.GaussianBlur(img, (0, 0), 12 * img.shape[0] / 4096)
            bump = chart.draw(patch) * (1 - cover) * isle; calm = np.maximum(.8 * chart.draw(against), CORD_RELIEF * tame) * (1 - cover) * isle * (1 - bump)
            v = (nm * (1 - fit(bump) - fit(calm)) + pores(rn) * fit(bump) + pores(nm) * fit(calm)) * 2 - 1; v /= np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-6)
            cm.save(out_dir / maps['nrm'][t].name, np.clip((v * .5 + .5) * 255 + .5, 0, 255).astype(np.uint8))
        del chart
    print('  saved', out_dir)


if __name__ == '__main__':
    main()
