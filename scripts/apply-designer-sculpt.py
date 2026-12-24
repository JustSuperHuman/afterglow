"""Lay a designer's sculpt of an exported Color dancer back onto the dance GLB, keeping everything else in the file.

    blender -b --factory-startup --disable-autoexec <designer.blend> --python scripts/dump-designer-sculpt.py -- <dancer.glb> <dump.npz>
    python scripts/apply-designer-sculpt.py <dump.npz> <dancer.glb> <out.glb>

The designer works in Blender on the exported GLB, imported as it is. Their file comes back with the body's rest
surface reshaped and every shape key gone (a glTF import gives shape keys, and sculpting needs them off). The rig,
weights, UVs and textures are untouched (check that with the dump's own report before trusting this). Only the
body's positions are taken from their file:

- A shape key that was switched on when the keys were removed is baked into what comes back. It is found by fitting
  each key to the change over the vertices that key moves: a fit of exactly 1 with nothing left over is a baked key
  and is taken off again. (On 2026-11-14 both dancers came back with BendRightKnee155 baked in at full strength.)
- What remains is the sculpt. It is added to the file's rest positions; correctives, facial shapes, their normal
  offsets, skin weights, the dual-quaternion mask and the extras stay as exported.
- Vertex normals turn by however much the sculpt turned the surface (computed across UV and tile seams), so the
  file's authored shading is kept where nothing moved.
- The raised-arm correctives (ArmPose<Side>Up<deg>) were solved on the old surface. With the sculpt under them, Mr.
  Color's overhead press grew a lump behind the armpit as his arms rose past shoulder height (2026-11-15): partly the
  sculpt stacking on the keys round the deltoid, mostly the designer's fuller chest and lat at the side of the armpit,
  which a raised arm no longer covers. So each raised key takes the sculpt back out, by half at 35 degrees and in full
  from 60 (`--raised-fade 35=0.5,60=1,80=1`), over that side's half of the body, eased across 8 cm at the midline
  (`--raised-mask side`; `--raised-mask keys` limits it to the skin the raised keys reshape, which left the lump).
  Arms down, level or reaching forward keep the designer's surface; arms overhead return to the approved v4 shoulder.
  `--raised-fade none` leaves the keys as exported.
"""
import json, re, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import color_glb  # noqa: E402

dump, source, out = sys.argv[1:4]
fade_arg = sys.argv[sys.argv.index('--raised-fade') + 1] if '--raised-fade' in sys.argv else '35=0.5,60=1,80=1'
raised_mask = sys.argv[sys.argv.index('--raised-mask') + 1] if '--raised-mask' in sys.argv else 'side'
raised_fade = {} if fade_arg == 'none' else {int(k): float(v) for k, v in (part.split('=') for part in fade_arg.split(','))}
z = np.load(dump)
base, sculpted, keys, names = z['base'].astype(np.float64), z['des'].astype(np.float64), z['keys'].astype(np.float64), list(z['key_names'])
faces = z['faces']
change = sculpted - base
size = float(np.ptp(base, 0).max())

baked = []
for name, key in zip(names, keys):
    moved = np.linalg.norm(key, axis=1) > 1e-4 * size
    if not moved.any(): continue
    fit = float(np.einsum('ij,ij->', change[moved], key[moved]) / np.einsum('ij,ij->', key[moved], key[moved]))
    left = np.linalg.norm(change[moved] - key[moved], axis=1)
    if abs(fit - 1) < 0.01 and float(np.median(left)) < 1e-5 * size:
        change -= key; baked.append(str(name))
print('baked shape keys taken off:', baked or 'none')
moved = np.linalg.norm(change, axis=1)
print(f'sculpt: {int((moved > 1e-3 * size / 2).sum())} vertices moved more than {1e-3 * size / 2:.3f} units, largest {moved.max():.3f} (body height {size:.1f})')

glb = color_glb.Glb(source)
body = next(m for m in glb.gltf['meshes'] if len(m['primitives']) >= 5 and 'Body' in m['name'])
prims = body['primitives']
P = np.concatenate([glb.accessor(p['attributes']['POSITION']) for p in prims]).astype(np.float64)
N = np.concatenate([glb.accessor(p['attributes']['NORMAL']) for p in prims]).astype(np.float64)
assert len(P) == len(base), f'the file has {len(P)} body vertices, the designer file {len(base)}'
to_file = lambda v: np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)        # Blender Z up -> glTF Y up
# The import's space is the file's scaled by the armature (a hundredth) and shifted; find both and require an exact match.
scale = float(np.linalg.lstsq(to_file(base - base.mean(0)).reshape(-1, 1), (P - P.mean(0)).reshape(-1), rcond=None)[0][0])
shift = (P - to_file(base) * scale).mean(0)
miss = float(np.abs(to_file(base) * scale + shift - P).max())
assert miss < 1e-5 * size * abs(scale), f'designer vertices do not line up with the file ({miss}): not an import of this GLB'
newP = P + to_file(change) * scale

# Normals: weld across seams by position, compute area-weighted normals before and after, add the difference.
_, weld = np.unique(np.round(P / (1e-6 * size * abs(scale))).astype(np.int64), axis=0, return_inverse=True)
weld = weld.ravel(); F = weld[faces]


def normals(points):
    W = np.zeros((weld.max() + 1, 3)); np.add.at(W, weld, points); W /= np.bincount(weld, minlength=len(W))[:, None]
    n = np.cross(W[F[:, 1]] - W[F[:, 0]], W[F[:, 2]] - W[F[:, 0]]); out = np.zeros_like(W)
    for k in range(3): np.add.at(out, F[:, k], n)
    return (out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-20))[weld]


turn = normals(newP) - normals(P)
turn[np.linalg.norm(turn, axis=1) < 1e-4] = 0
newN = N + turn; newN /= np.maximum(np.linalg.norm(newN, axis=1, keepdims=True), 1e-20)
print(f'normals turned on {int((np.linalg.norm(turn, axis=1) > 0).sum())} vertices')

# Take the sculpt back out of the raised-arm keys where they reshape the skin (see the docstring).
names_ = body.get('extras', {}).get('targetNames', [])
faded = {}
if raised_fade:
    edges = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    nw = weld.max() + 1; deg = np.bincount(edges.ravel(), minlength=nw).astype(np.float64)
    def ease(values):                                       # a few rounds of neighbour averaging on the welded surface
        v = values.copy()
        for _ in range(4):
            acc = np.zeros(nw); np.add.at(acc, edges[:, 0], v[edges[:, 1]]); np.add.at(acc, edges[:, 1], v[edges[:, 0]])
            v = 0.5 * v + 0.5 * acc / np.maximum(deg, 1)
        return v
    unit = np.ptp(P[:, 1]) / 1810                            # file units per millimetre (the dancer stands 1.81 m)
    sculpt_file = newP - P
    targets = lambda k: np.concatenate([glb.accessor(p['targets'][k]['POSITION']) for p in prims]).astype(np.float64)
    for side in ('Left', 'Right'):
        keys_ = {int(m.group(1)): k for k, n in enumerate(names_) for m in [re.fullmatch(rf'ArmPose{side}Up(\d+)', n)] if m}
        if not keys_: continue
        reach = np.max([np.linalg.norm(targets(k), axis=1) for k in keys_.values()], 0) / unit
        w = np.zeros(nw); np.maximum.at(w, weld, np.clip((reach - 1) / 5, 0, 1)); w = np.clip(ease(w), 0, 1)[weld]
        if raised_mask == 'side':                           # all of this side's half of the body, eased across 8 cm at the midline
            w = np.clip(0.5 + (1 if side == 'Left' else -1) * (P[:, 0] - np.median(P[:, 0])) / (80 * unit), 0, 1)
        for degrees, k in keys_.items():
            share = raised_fade.get(degrees, 0.0)
            if share: faded[k] = (share * w)[:, None]
    print('raised keys taking the sculpt out:', {names_[k]: round(float(v.max()), 2) for k, v in faded.items()})

start = 0
for p in prims:
    acc = glb.gltf['accessors'][p['attributes']['POSITION']]; n = acc['count']
    pos = newP[start:start + n].astype(np.float32); nrm = newN[start:start + n].astype(np.float32); start += n
    glb.gltf['accessors'].append({'bufferView': glb.add_view(pos.tobytes()), 'componentType': 5126, 'count': n, 'type': 'VEC3',
                                  'min': pos.min(0).tolist(), 'max': pos.max(0).tolist()})
    p['attributes']['POSITION'] = len(glb.gltf['accessors']) - 1
    glb.gltf['accessors'].append({'bufferView': glb.add_view(nrm.tobytes()), 'componentType': 5126, 'count': n, 'type': 'VEC3'})
    p['attributes']['NORMAL'] = len(glb.gltf['accessors']) - 1
    for k, share in faded.items():
        rows = slice(start - n, start)
        t = p['targets'][k]
        pos_t = glb.accessor(t['POSITION']).astype(np.float64) - sculpt_file[rows] * share[rows]
        keep = np.where(np.linalg.norm(pos_t, axis=1) > 1e-7)[0]
        t['POSITION'] = glb.add_sparse(n, keep, pos_t[keep])
        glb.gltf['accessors'][t['POSITION']].update({'min': np.minimum(pos_t.min(0), 0).tolist(), 'max': np.maximum(pos_t.max(0), 0).tolist()})
        if 'NORMAL' in t:
            nrm_t = glb.accessor(t['NORMAL']).astype(np.float64) + (N[rows] - newN[rows]) * share[rows]
            keep = np.where(np.linalg.norm(nrm_t, axis=1) > 1e-5)[0]
            t['NORMAL'] = glb.add_sparse(n, keep, nrm_t[keep])
extras = glb.gltf['asset'].setdefault('extras', {})
extras['afterglow_designer_sculpt'] = {'from': Path(dump).name, 'baked_keys_removed': baked, 'vertices_moved': int((moved > 1e-4 * size).sum()), 'raised_keys_fade': fade_arg, 'raised_keys_mask': raised_mask}
size_out = glb.save(out)
print(f'wrote {out} ({size_out / 1e6:.1f} MB)')
