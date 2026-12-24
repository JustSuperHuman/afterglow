"""Bring a designer's head-to-body weld back onto the dance GLB, keeping everything else in the file.

    blender -b --factory-startup --disable-autoexec <designer.blend> --python scripts/dump-designer-weld.py -- <dancer.glb> <dump.npz>
    python scripts/apply-designer-weld.py <dump.npz> <dancer.glb> <out.glb>

On 2026-11-16 Ms. Color came back with her Head joined into Body: seam duplicates merged, the head cut flat under the
jaw, the top of the body's neck and the head's skirt deleted, and a band of new faces (material "MsColor neck
transition", which uses the body's head-tile maps) bridging them. Elsewhere the file is the 2026-11-14 sculpt we already
carry, still with BendRightKnee155 baked into the right leg, so nothing outside the neck is taken from it.

- A file vertex is kept when the designer has a vertex at the same place. Unmatched vertices near the neck were deleted
  and their triangles go; unmatched vertices anywhere else must be explained by a baked shape key (checked) and stay.
- Near the neck the designer's faces are the truth: a file triangle the designer no longer has goes, a designer face the
  file lacks is added (head-material faces to the head mesh, everything else to the body primitive of its tile).
- Kept vertices carry their file attributes unchanged. New vertices take position, UV and normal from the designer; every
  other per-vertex value (skin weights in the file's own joint convention with CC4 twist joints, _DQS, vertex colours,
  corrective and facial offsets and their normal offsets) is interpolated harmonically across the band from the kept
  vertices around it. Body values are zero on the head side and facial values zero on the body side, so the band fades
  correctives out toward the head ring, and a vertex shared with head faces is linear-skinned (the head carries no _DQS).
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import color_glb  # noqa: E402

dump, source, out = sys.argv[1:4]
z = dict(np.load(dump))
co = z['co'].astype(np.float64); nd = len(co)
glb = color_glb.Glb(source); G = glb.gltf
meshes = G['meshes']
body = max((m for m in meshes if 'Body' in m['name']), key=lambda m: len(m['primitives']))
head = next(m for m in meshes if m['name'].startswith('Head'))
cat = lambda m, a: np.concatenate([glb.accessor(p['attributes'][a]) for p in m['primitives']])
counts = {id(m): [G['accessors'][p['attributes']['POSITION']]['count'] for p in m['primitives']] for m in (body, head)}

# Designer space <-> file space (exact affine, from the imported copy of this very file).
Pb, Ph = cat(body, 'POSITION').astype(np.float64), cat(head, 'POSITION').astype(np.float64)
assert len(Pb) == len(z['body']) and len(Ph) == len(z['head']), 'the dump was made from a different GLB'
X = np.vstack([z['body'], z['head']]); A = np.c_[X, np.ones(len(X))]
M = np.linalg.lstsq(A, np.vstack([Pb, Ph]), rcond=None)[0]
assert np.abs(A @ M - np.vstack([Pb, Ph])).max() < 1e-5, 'imported positions do not map onto the file'
L = M[:3]; to_file = lambda p: np.c_[p, np.ones(len(p))] @ M

tree = cKDTree(co); tol = 1e-4
db, ib = tree.query(z['body']); dh, ih = tree.query(z['head'])
kept_b, kept_h = db < tol, dh < tol
# A shape key baked into the designer's file (BendRightKnee155 in 2026-11) moves body vertices away from the neck:
# match those through the key, so they count as kept and keep the file's own (unbaked) positions.
names = body.get('extras', {}).get('targetNames', [])
target = lambda m, k, a='POSITION': np.concatenate([glb.accessor(p['targets'][k][a]) for p in m['primitives']]).astype(np.float64)
neckish = lambda p: (p[:, 2] > 135) & (np.abs(p[:, 0]) < 25)
explained = []
far = ~kept_b & ~neckish(z['body'])
if far.any():
    Linv = np.linalg.inv(L)
    for k, n in enumerate(names):
        d = target(body, k) @ Linv                      # offset in designer space
        if (np.linalg.norm(d[far], axis=1) > 1e-6).mean() < 0.9: continue
        q, qi = tree.query(z['body'] + d)
        hit = far & (q < tol * 10)
        if hit.sum() > 0.99 * far.sum():
            explained.append(n); kept_b |= hit; db[hit], ib[hit] = q[hit], qi[hit]; break
    left = int((~kept_b & ~neckish(z['body'])).sum())
    assert explained and left == 0, f'{int(far.sum())} body vertices away from the neck differ ({left} unexplained by any shape key)'
src = np.full(nd, -1)                                   # designer vertex -> 0 body / 1 head, -1 new
src[ib[kept_b]] = 0; src[ih[kept_h]] = 1
glb_of = {0: np.full(nd, -1), 1: np.full(nd, -1)}       # designer vertex -> one file vertex (body or head index)
glb_of[0][ib[kept_b]] = np.where(kept_b)[0]; glb_of[1][ih[kept_h]] = np.where(kept_h)[0]
new = src < 0
print(f'designer {nd} vertices: {int((src == 0).sum())} body, {int((src == 1).sum())} head, {int(new.sum())} new; baked key matched through: {explained or "-"} ({int(far.sum())} vertices)')
assert neckish(co[new]).all(), 'new designer vertices away from the neck'

# The neck zone: within 2 cm of a new vertex or an unmatched file vertex.
unit = 1.0                                              # designer units are centimetres
seeds = np.vstack([co[new], z['head'][~kept_h], z['body'][~kept_b]])
zone_tree = cKDTree(seeds)
in_zone = lambda p: zone_tree.query(p, distance_upper_bound=2 * unit)[0] < np.inf
zone_b, zone_h, zone_d = in_zone(z['body']), in_zone(z['head']), in_zone(co)
removed_b, removed_h = ~kept_b, ~kept_h
print(f'removed: {int(removed_b.sum())} body and {int(removed_h.sum())} head vertices')

# Designer faces (quads split) and edges.
ls, lt, loopv, pmat = z['ls'], z['lt'], z['loopv'], z['pmat']
tris, tri_corner, tri_mat = [], [], []
for k in (3, 4):
    f = np.where(lt == k)[0]
    corners = ls[f, None] + np.arange(k)[None]
    for a, b, c in ([(0, 1, 2)] if k == 3 else [(0, 1, 2), (0, 2, 3)]):
        cc = corners[:, [a, b, c]]; tris.append(loopv[cc]); tri_corner.append(cc); tri_mat.append(pmat[f])
assert set(np.unique(lt)) <= {3, 4}, 'only triangles and quads are handled'
T, TC, TM = np.vstack(tris), np.vstack(tri_corner), np.concatenate(tri_mat)
mats = [str(m) for m in z['mats']]
head_mat = mats.index('Dance MsColor head')
key = lambda t: np.sort(t, axis=1)

# File triangles near the neck, as designer-vertex keys; and what each primitive keeps.
def prim_tris(p):
    i = glb.accessor(p['indices'])[:, 0].astype(np.int64); return i.reshape(-1, 3)
drop, existing = {}, set()
for which, mesh, kept, removed, zone in ((0, body, kept_b, removed_b, zone_b), (1, head, kept_h, removed_h, zone_h)):
    start = 0
    for pi, p in enumerate(mesh['primitives']):
        t = prim_tris(p) + start; n = counts[id(mesh)][pi]
        gone = removed[t].any(1)
        near = zone[t].all(1) & ~gone
        dk = key(np.where(kept[t], (ib if which == 0 else ih)[t], -1)[near])
        drop[(which, pi)] = (gone, near, dk, start)
        existing.update(map(tuple, dk))
        start += n
designer_keys = set(map(tuple, key(T)))
for (which, pi), (gone, near, dk, start) in drop.items():
    missing = np.array([tuple(k) not in designer_keys for k in dk], bool)
    g = gone.copy(); g[np.where(near)[0][missing]] = True
    drop[(which, pi)] = g
    print(f'{"body" if which == 0 else "head"} primitive {pi}: {int(gone.sum())} triangles on deleted vertices, {int(missing.sum())} more the designer removed')
add = np.array([any(new[t]) or tuple(sorted(t)) not in existing for t in T]) & zone_d[T].all(1)
print(f'designer triangles to add: {int(add.sum())} ({dict(zip(*[[mats[i] for i in u] for u in [np.unique(TM[add])]], np.bincount(TM[add])[np.unique(TM[add])].tolist()))})')

# Harmonic fill over the designer mesh: kept vertices fixed, new vertices solved.
edges = np.unique(np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1), axis=0)
used_by_head = np.zeros(nd, bool); used_by_head[T[add & (TM == head_mat)].ravel()] = True
used_by_body = np.zeros(nd, bool); used_by_body[T[add & (TM != head_mat)].ravel()] = True
free = np.where(new)[0]; slot = np.full(nd, -1); slot[free] = np.arange(len(free))
Wadj = sparse.coo_matrix((np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(nd, nd)).tocsr()
deg = np.asarray(Wadj.sum(1)).ravel()


def harmonic(fixed_mask, fixed_values):
    """Values on every designer vertex: fixed where given, harmonic on the remaining new vertices."""
    unknown = new & ~fixed_mask; u = np.where(unknown)[0]; s = np.full(nd, -1); s[u] = np.arange(len(u))
    vals = np.zeros((nd, fixed_values.shape[1])); vals[fixed_mask] = fixed_values[fixed_mask]
    sub = Wadj[u]; lap = sparse.diags(deg[u]) - sub[:, u]
    rhs = sub[:, ~unknown] @ vals[~unknown]
    vals[u] = splu(lap.tocsc()).solve(rhs) if len(u) else 0
    return vals


def per_designer(which, values):
    """File values (one row per file vertex of body or head) placed on the designer vertices kept from that mesh."""
    out_ = np.zeros((nd,) + values.shape[1:]); m = src == which; out_[m] = values[glb_of[which][m]]; return out_


# Skin weights in the file's joint convention.
nj = len(G['skins'][0]['joints'])
def dense_weights(mesh):
    J, W = cat(mesh, 'JOINTS_0').astype(int), cat(mesh, 'WEIGHTS_0').astype(np.float64)
    D = np.zeros((len(J), nj)); [np.add.at(D, (np.arange(len(J)), J[:, c]), W[:, c]) for c in range(4)]; return D
Wd = per_designer(0, dense_weights(body)) + per_designer(1, dense_weights(head))
Wd = harmonic(~new, Wd)
order = np.argsort(-Wd, axis=1)[:, :4]; top = np.take_along_axis(Wd, order, 1); top[top < 1e-3] = 0; top /= top.sum(1, keepdims=True)
joints_new, weights_new = order.astype(np.uint8), top.astype(np.float32)

dqs = harmonic(~new | used_by_head, per_designer(0, cat(body, '_DQS').astype(np.float64)))[:, 0]
# Vertex colours exist on the body only (the head has none, so it cannot pin them): nearest kept body vertex.
nearest_body = np.where(src == 0)[0][cKDTree(co[src == 0]).query(co)[1]]
colors = {a: per_designer(0, cat(body, a).astype(np.float64))[nearest_body] for a in ('COLOR_0', 'COLOR_1') if a in body['primitives'][0]['attributes']}
body_fixed = (~new) | used_by_head                      # head side and head-shared vertices carry no body offsets
head_fixed = (~new) | used_by_body
body_t = [(harmonic(body_fixed, per_designer(0, target(body, k))), harmonic(body_fixed, per_designer(0, target(body, k, 'NORMAL'))) if 'NORMAL' in body['primitives'][0]['targets'][k] else None) for k in range(len(body['primitives'][0].get('targets', [])))]
head_t = [(harmonic(head_fixed, per_designer(1, target(head, k))), harmonic(head_fixed, per_designer(1, target(head, k, 'NORMAL'))) if 'NORMAL' in head['primitives'][0]['targets'][k] else None) for k in range(len(head['primitives'][0].get('targets', [])))]

# Positions, normals, UVs of the new corners.
pos_d = to_file(co)
pos_d[src == 0] = Pb[glb_of[0][src == 0]]; pos_d[src == 1] = Ph[glb_of[1][src == 1]]
nrm_c = z['cnormal'].astype(np.float64) @ L; nrm_c /= np.linalg.norm(nrm_c, axis=1, keepdims=True)
Nb, Nh = cat(body, 'NORMAL').astype(np.float64), cat(head, 'NORMAL').astype(np.float64)
corner_v = loopv
kept_c = src[corner_v] >= 0
file_n = np.where((src[corner_v] == 0)[:, None], Nb[np.maximum(glb_of[0][corner_v], 0)], Nh[np.maximum(glb_of[1][corner_v], 0)])
agree = np.einsum('ij,ij->i', file_n[kept_c], nrm_c[kept_c])
print(f'designer corner normals against the file on kept vertices: median cos {np.median(agree):.4f}, 1st percentile {np.percentile(agree, 1):.4f}')
uv_c = np.c_[z['uv'][:, 0], 1 - z['uv'][:, 1]].astype(np.float32)

# Where each added face goes.
prim_index = {}
for i, m in enumerate(mats):
    if i == head_mat: prim_index[i] = (head, 0); continue
    tile = 'Dance MrColor Head' if m == 'MsColor neck transition' else m
    pi = next((j for j, p in enumerate(body['primitives']) if G['materials'][p['material']]['name'] == tile), None)
    if pi is not None: prim_index[i] = (body, pi)
missing_mats = sorted({mats[i] for i in np.unique(TM[add])} - {mats[i] for i in prim_index})
assert not missing_mats, f'no primitive for {missing_mats}'


def write(values, kind=5126, normalized=False, minmax=False):
    a = np.ascontiguousarray(values); acc = {'bufferView': glb.add_view(a.tobytes()), 'componentType': kind, 'count': len(a), 'type': {1: 'SCALAR', 2: 'VEC2', 3: 'VEC3', 4: 'VEC4'}[a.shape[1]]}
    if normalized: acc['normalized'] = True
    if minmax: acc.update({'min': a.min(0).tolist(), 'max': a.max(0).tolist()})
    G['accessors'].append(acc); return len(G['accessors']) - 1


# Everything read from the file is taken now, before any primitive grows.
snap = {}
for mesh in (body, head):
    t0 = mesh['primitives'][0].get('targets', [])
    snap[id(mesh)] = {'attrs': {a: cat(mesh, a) for a in mesh['primitives'][0]['attributes']},
                      'targets': [{a: target(mesh, k, a).astype(np.float32) for a in t0[k]} for k in range(len(t0))]}
added_total = 0
for mesh in (body, head):
    which = 0 if mesh is body else 1
    targets_d = body_t if which == 0 else head_t
    start = 0
    for pi, p in enumerate(mesh['primitives']):
        n = counts[id(mesh)][pi]
        mine = add & np.array([prim_index.get(m) == (mesh, pi) for m in range(len(mats))])[TM]
        tri = prim_tris(p)[~drop[(which, pi)]]
        if not mine.any() and not drop[(which, pi)].any(): start += n; continue
        cc = TC[mine]                                       # designer corners of the added triangles
        # one new file vertex per (designer vertex, uv)
        ident = np.c_[corner_v[cc.ravel()], np.round(uv_c[cc.ravel()] * 1e6)]
        _, first, inv = np.unique(ident, axis=0, return_index=True, return_inverse=True)
        corners = cc.ravel()[first]; v = corner_v[corners]; k = len(v)
        def own(values_file, values_designer):            # a kept vertex copies its file row; a new one takes the fill
            out_ = values_designer[v].copy(); m = src[v] == which; out_[m] = values_file[glb_of[which][v[m]]]; return out_
        attrs = p['attributes']; new_attrs = {}
        old = lambda a: glb.accessor(attrs[a])
        mesh_P, mesh_N = (Pb, Nb) if which == 0 else (Ph, Nh)
        pos = pos_d[v]; nrm = np.where((src[v] == which)[:, None], mesh_N[np.maximum(glb_of[which][v], 0)], nrm_c[corners])
        new_attrs['POSITION'] = write(np.vstack([old('POSITION'), pos.astype(np.float32)]), minmax=True)
        new_attrs['NORMAL'] = write(np.vstack([old('NORMAL'), nrm.astype(np.float32)]))
        new_attrs['TEXCOORD_0'] = write(np.vstack([old('TEXCOORD_0'), uv_c[corners]]))
        S = snap[id(mesh)]['attrs']; Jf, Wf = S['JOINTS_0'], S['WEIGHTS_0']
        new_attrs['JOINTS_0'] = write(np.vstack([old('JOINTS_0'), own(Jf, joints_new).astype(np.uint8)]), 5121)
        new_attrs['WEIGHTS_0'] = write(np.vstack([old('WEIGHTS_0'), own(Wf, weights_new).astype(np.float32)]))
        if '_DQS' in attrs:
            new_attrs['_DQS'] = write(np.vstack([old('_DQS'), own(S['_DQS'], dqs[:, None]).astype(np.float32)]))
        for a, filled in colors.items():
            if a not in attrs: continue
            acc = G['accessors'][attrs[a]]; dt = color_glb.COMP[acc['componentType']]
            new_attrs[a] = write(np.vstack([old(a), np.clip(np.round(own(S[a].astype(np.float64), filled)), 0, np.iinfo(dt).max).astype(dt)]), acc['componentType'], acc.get('normalized', False))
        extra = set(attrs) - set(new_attrs)
        assert not extra, f'unhandled attributes {extra}'
        p['attributes'] = new_attrs
        for ti, (t, (tp, tn)) in enumerate(zip(p.get('targets', []), targets_d)):
            for a, filled in (('POSITION', tp), ('NORMAL', tn)):
                if a not in t: continue
                full = np.vstack([glb.accessor(t[a]).astype(np.float64), own(snap[id(mesh)]['targets'][ti][a].astype(np.float64), filled)])
                keep = np.where(np.linalg.norm(full, axis=1) > (1e-7 if a == 'POSITION' else 1e-5))[0]
                t[a] = glb.add_sparse(len(full), keep, full[keep])
                if a == 'POSITION': G['accessors'][t[a]].update({'min': np.minimum(full.min(0), 0).tolist(), 'max': np.maximum(full.max(0), 0).tolist()})
        idx = np.vstack([tri, n + inv.reshape(-1, 3)]).astype(np.uint32)
        p['indices'] = write(idx.reshape(-1, 1), 5125)
        G['accessors'][p['indices']]['type'] = 'SCALAR'
        added_total += k
        print(f'{mesh["name"]} primitive {pi} ({G["materials"][p["material"]]["name"]}): {len(idx)} triangles, {k} vertices added')
        start += n

extras = G['asset'].setdefault('extras', {})
extras['afterglow_designer_weld'] = {'from': Path(dump).name, 'removed_body_vertices': int(removed_b.sum()), 'removed_head_vertices': int(removed_h.sum()),
                                     'new_designer_vertices': int(new.sum()), 'file_vertices_added': int(added_total), 'baked_key_ignored': explained}
size_out = glb.save(out)
print(f'wrote {out} ({size_out / 1e6:.1f} MB)')
