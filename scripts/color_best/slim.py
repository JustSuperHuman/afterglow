"""Make a small copy of a model that looks the same.

    .cache/mocap/venv/Scripts/python.exe scripts/color_best/slim.py <who> <from tag> <to tag>

Pictures: high-quality JPEG with full colour resolution (PNG where the material uses transparency); what no triangle shows is flattened first.
Shapes: entries too small to see are left out, the rest become 16-bit positions (0.03 mm) and 8-bit normals that share one index list.
The full-quality file stays the master: scripts that edit the models should start from it, not from this one.
"""
import hashlib, json, re, subprocess, sys, tempfile, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / 'scripts'))
from color_glb import Glb, COMP
V = ROOT / 'artifacts/color-best/versions'; CACHE = ROOT / 'artifacts/color-best/encoded'; CACHE.mkdir(exist_ok=True)
POS, NOR = 2.5e-5, .006                                              # metres; length of the normal's offset
QUALITY = {'color': 94, 'normal': 95, 'rough': 90}


def textures(g):
    """image -> (kind, materials that show it)"""
    out = {}; T = g.gltf['textures']
    for i, m in enumerate(g.gltf['materials']):
        pbr = m.get('pbrMetallicRoughness', {})
        for kind, ref in (('color', pbr.get('baseColorTexture')), ('rough', pbr.get('metallicRoughnessTexture')), ('normal', m.get('normalTexture')), ('color', m.get('emissiveTexture')), ('rough', m.get('occlusionTexture'))):
            if ref: out.setdefault(T[ref['index']]['source'], [kind, []])[1].append((i, ref.get('texCoord', 0)))
    return out


def shown(g, uses, h, w):
    """Mask of the texels some triangle shows, with a margin for the smaller mip levels."""
    k = max(1, max(h, w) // 1024); m = np.zeros((h // k, w // k), np.uint8)
    for mesh in g.gltf['meshes']:
        for p in mesh['primitives']:
            for mat, tc in uses:
                if p.get('material') != mat: continue
                uv = g.accessor(p['attributes'][f'TEXCOORD_{tc}']).astype(float); f = g.accessor(p['indices']).reshape(-1, 3); t = uv[f]; t = t - np.floor(t.min(1, keepdims=True) + 1e-6)      # pictures repeat outside 0..1
                if (t.max(1) - t.min(1)).max() > 1.001: return None
                for dx in (0, -1):
                    for dy in (0, -1):
                        q = t + [dx, dy]; q = q[(q.max(1) > 0).all(1) & (q.min(1) < 1).all(1)] if dx or dy else q
                        for tri in np.rint(q * [m.shape[1], m.shape[0]] * 16).astype(np.int32): cv2.fillConvexPoly(m, tri, 255, shift=4)
    return cv2.dilate(m, np.ones((25, 25), np.uint8)), k


def cut_holes(g, log):
    """A material that is see-through in a few spots only (eye openings): cut the spots out of the mesh, so its picture needs no transparency."""
    G = g.gltf
    for i, m in enumerate(G['materials']):
        ref = m.get('pbrMetallicRoughness', {}).get('baseColorTexture')
        if m.get('alphaMode') != 'MASK' or not ref: continue
        a = cv2.imdecode(np.frombuffer(g.view_bytes(G['images'][G['textures'][ref['index']]['source']]['bufferView']), 'u1'), cv2.IMREAD_UNCHANGED)
        if a.ndim < 3 or a.shape[2] < 4 or (a[..., 3] < 255).mean() > .02: continue
        al = a[..., 3].astype('f'); h, w = al.shape; edge = m.get('alphaCutoff', .5) * 255; bary = np.array([(x / 6, y / 6, 1 - x / 6 - y / 6) for x in range(7) for y in range(7 - x)])
        def at(uv): q = (uv * [w, h] - .5).astype('f').reshape(-1, 1, 2); return cv2.remap(al, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
        for mesh in G['meshes']:
            for p in mesh['primitives']:
                if p.get('material') != i: continue
                A = {k: g.accessor(v).astype(float) for k, v in p['attributes'].items()}; T = [{k: g.accessor(v).astype(float) for k, v in t.items()} for t in p.get('targets', [])]; uv = A[f"TEXCOORD_{ref.get('texCoord', 0)}"]; f = g.accessor(p['indices']).reshape(-1, 3).astype(np.int64)
                s = np.stack([np.concatenate([at(np.einsum('k,nkc->nc', b, uv[f[j:j + 16000]])) for j in range(0, len(f), 16000)]) for b in bary], 1)
                hid = (s < edge).all(1); part = (s < edge).any(1) & ~hid; base = len(uv); B = []; F = []; have = {}            # B: (triangle, weights) of each new point
                for t in np.flatnonzero(part):
                    n = 4; q = {(x, y): np.array([x, y, n - x - y]) / n for x in range(n + 1) for y in range(n + 1 - x)}
                    small = [((x, y), (x + 1, y), (x, y + 1)) for x in range(n) for y in range(n - x)] + [((x + 1, y), (x + 1, y + 1), (x, y + 1)) for x in range(n - 1) for y in range(n - 1 - x)]
                    v = dict(zip(q, at(np.array([b @ uv[f[t]] for b in q.values()])) - edge))
                    for tri in small:
                        poly = []
                        for u, o in zip(tri, tri[1:] + tri[:1]):
                            if v[u] >= 0: poly.append(q[u])
                            if (v[u] >= 0) != (v[o] >= 0): r = v[u] / (v[u] - v[o]); poly.append(q[u] * (1 - r) + q[o] * r)
                        ids = []
                        for b in poly:
                            key = (t, *b.round(5))
                            if key not in have: have[key] = len(B); B.append((t, b))
                            ids.append(base + have[key])
                        F += [(ids[0], ids[j], ids[j + 1]) for j in range(1, len(poly) - 1)]
                tri = f[[t for t, _ in B]]; W = np.array([b for _, b in B]); mix = lambda X: np.r_[X, np.einsum('nk,nkc->nc', W, X[tri])]
                J, S = A['JOINTS_0'], A['WEIGHTS_0']; nj, nw = np.zeros((len(B), 4)), np.zeros((len(B), 4))
                for r in range(len(B)):
                    e = {}
                    for c, b in zip(tri[r], W[r]):
                        for j, x in zip(J[c], S[c]): e[j] = e.get(j, 0) + x * b
                    e = sorted(e.items(), key=lambda x: -x[1])[:4]; nj[r, :len(e)] = [x[0] for x in e]; nw[r, :len(e)] = [x[1] for x in e]; nw[r] /= nw[r].sum()
                new = {k: mix(X) for k, X in A.items() if k not in ('JOINTS_0', 'WEIGHTS_0')}; new['JOINTS_0'], new['WEIGHTS_0'] = np.r_[J, nj], np.r_[S, nw]
                for k in ('NORMAL', 'TANGENT'):
                    if k in new: new[k][base:, :3] /= np.linalg.norm(new[k][base:, :3], axis=1, keepdims=True)
                    if k == 'TANGENT' and k in new: new[k][base:, 3] = np.sign(new[k][base:, 3])
                def put(X, like, ctype=None):
                    o = G['accessors'][like]; ctype = ctype or o['componentType']; q = {'bufferView': g.add_view(X.astype(COMP[ctype]).tobytes()), 'componentType': ctype, 'count': len(X), 'type': o['type']}
                    if o.get('normalized'): q['normalized'] = True
                    if 'min' in o: q['min'], q['max'] = X.astype('f').min(0).tolist(), X.astype('f').max(0).tolist()
                    G['accessors'].append(q); return len(G['accessors']) - 1
                for k in A: p['attributes'][k] = put(new[k], p['attributes'][k])
                for t, X in zip(p.get('targets', []), T):
                    for k in X: t[k] = put(mix(X[k]), t[k], 5126)
                f = np.r_[f[~hid & ~part], np.array(F, np.int64)]; p['indices'] = put(f.reshape(-1, 1), p['indices'], 5125)
                log.append(f"  {m['name']}: openings cut into the mesh ({int(hid.sum())} hidden triangles gone, {int(part.sum())} trimmed)")
        m['alphaMode'] = 'OPAQUE'; m.pop('alphaCutoff', None)


def flatten(im, mask, k):
    """Spread the edge colours over what is never shown."""
    h, w = im.shape[:2]; small = cv2.resize(im, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_AREA).astype('f'); on = (mask > 0).astype('f'); acc = small * on[..., None]; wt = on.copy(); fill = np.zeros_like(small); done = np.zeros_like(on); s = 6
    while s < 900:
        a = cv2.GaussianBlur(acc, (0, 0), s) if s < 40 else cv2.resize(cv2.GaussianBlur(cv2.resize(acc, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA), (0, 0), s / 8), acc.shape[1::-1])
        b = cv2.GaussianBlur(wt, (0, 0), s) if s < 40 else cv2.resize(cv2.GaussianBlur(cv2.resize(wt, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA), (0, 0), s / 8), wt.shape[1::-1])
        new = (b > 1e-3) & (done == 0); fill[new] = (a / np.maximum(b, 1e-6)[..., None])[new]; done[new] = 1; s *= 2.5
    if (done == 0).any(): fill[done == 0] = small[on > 0].mean(0)
    soft = cv2.resize(cv2.GaussianBlur(cv2.erode(mask, np.ones((5, 5), np.uint8)).astype('f') / 255, (0, 0), 1.5), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    return np.clip(im * soft + cv2.resize(fill, (w, h), interpolation=cv2.INTER_LINEAR) * (1 - soft), 0, 255).astype(np.uint8)


def pictures(g, log):
    use = textures(g); tmp = Path(tempfile.mkdtemp(prefix='slim-')); masks = {}
    def prepare(i):
        im = g.gltf['images'][i]; data = g.view_bytes(im['bufferView'])
        if im.get('mimeType') == 'image/jpeg' or i not in use: return None
        kind, mats = use[i]; a = cv2.imdecode(np.frombuffer(data, 'u1'), cv2.IMREAD_UNCHANGED); clear = a.ndim == 3 and a.shape[2] == 4 and kind == 'color' and any(g.gltf['materials'][m].get('alphaMode', 'OPAQUE') != 'OPAQUE' for m, _ in mats) and a[..., 3].min() < 255
        if a.ndim == 2: a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        alpha = a[..., 3] if clear else None; a = a[..., :3].copy(); key = (tuple(sorted(mats)), a.shape[:2])
        if key not in masks: masks[key] = shown(g, mats, *a.shape[:2])
        seen = masks[key]; part = 1.
        if seen is not None:
            part = float((seen[0] > 0).mean())
            if part < .97: a = flatten(a, *seen)
        if clear:                                                    # colour under what is fully clear is never seen, but for the filtering at its edge
            if (alpha > 127).any(): a[cv2.dilate(alpha, np.ones((9, 9), np.uint8)) == 0] = np.median(a[alpha > 127][::7], 0).astype('u1')
            a = np.dstack([a, alpha])
        if 'Nails' in g.gltf['materials'][mats[0][0]]['name'] and kind == 'color' and max(a.shape[:2]) > 2048: a = cv2.resize(a, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)      # as large as the nails' other pictures
        job = {'in': str(tmp / f'{i}.bmp' if not clear else tmp / f'{i}.png'), 'out': str(tmp / f'{i}.{"out.png" if clear else "jpg"}'), 'q': QUALITY[kind], 'png': bool(clear), 'size': a.shape[1] * a.shape[0]}
        name = hashlib.sha1(a.tobytes() + repr((a.shape, job['q'], job['png'])).encode()).hexdigest()[:20]; job['out'] = str(CACHE / f'{name}.{"png" if clear else "jpg"}')
        if Path(job['out']).exists(): job['have'] = True
        elif clear: cv2.imwrite(job['in'], a, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        else: job['raw'] = [a.shape[1], a.shape[0]]; cv2.cvtColor(a, cv2.COLOR_BGR2RGB).tofile(job['in'])
        return i, job, a, None if seen is None else cv2.resize(seen[0], a.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0, kind, len(data), part
    def judge(r):
        i, job, a, seen, kind, was, part = r; data = Path(job['out']).read_bytes(); b = cv2.imdecode(np.frombuffer(data, 'u1'), cv2.IMREAD_UNCHANGED)[..., :a.shape[2]]; k = 3; m = np.ones(a[::k, ::k].shape[:2], bool) if seen is None else seen[::k, ::k]; x, y = a[::k, ::k][m].astype('f'), b[::k, ::k][m].astype('f')
        if kind == 'normal':
            n = lambda q: (lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6))(q / 127.5 - 1); ang = np.degrees(np.arccos(np.clip((n(x) * n(y)).sum(-1), -1, 1))); note = f'angle off mean {ang.mean():.2f} p99 {np.percentile(ang, 99):.2f} deg'
        else: note = f'PSNR {10 * np.log10(255 ** 2 / max(((x - y) ** 2).mean(), 1e-6)):.1f} dB, p99 {np.percentile(abs(x - y), 99):.0f}/255'
        return i, job, data, was, f"  {kind:6s} {a.shape[1]}x{a.shape[0]} {was / 1e6:5.1f} -> {min(len(data), was) / 1e6:4.1f} MB  shown {part:4.0%}  {note}  {','.join(g.gltf['materials'][x]['name'] for x, _ in use[i][1])}"
    with ThreadPoolExecutor(3) as pool:
        ready = [r for r in pool.map(prepare, range(len(g.gltf['images']))) if r]
        subprocess.run(['node', str(Path(__file__).with_name('encode.mjs')), json.dumps(sorted((r[1] for r in ready if 'have' not in r[1]), key=lambda q: -q['size']))], check=True, cwd=ROOT)
        for i, job, data, was, note in pool.map(judge, ready):
            if len(data) < was: im = g.gltf['images'][i]; im['bufferView'] = g.add_view(data); im['mimeType'] = 'image/png' if job['png'] else 'image/jpeg'
            log.append(note)
    for q in tmp.iterdir(): q.unlink()
    tmp.rmdir()


def shapes(g, log):
    G = g.gltf; total = [0, 0]; worst = 0; wide = []
    for mesh in G['meshes']:
        for p in mesh['primitives']:
            if not p.get('targets'): continue
            n = G['accessors'][p['attributes']['POSITION']]['count']; none = None
            def index(rows): c = 5123 if n <= 65535 or rows.max() < 65535 else 5125; return c, g.add_view(rows.astype(COMP[c]).tobytes())
            def sparse(rows, at, X, normal):
                ctype, full, d = (5120, 127, '<i1') if normal else (5122, 32767, '<i2')
                if normal and (np.linalg.norm(X - np.clip(X, -1, 1), axis=1) > .25).sum() > 5:                      # folds that turn far: these need the whole range of numbers
                    G['accessors'].append({'componentType': 5126, 'count': n, 'type': 'VEC3', 'sparse': {'count': len(rows), 'indices': {'bufferView': at[1], 'componentType': at[0]}, 'values': {'bufferView': g.add_view(X.astype('<f4').tobytes())}}}); wide.append(len(rows)); return len(G['accessors']) - 1
                G['accessors'].append({'componentType': ctype, 'normalized': True, 'count': n, 'type': 'VEC3', 'sparse': {'count': len(rows), 'indices': {'bufferView': at[1], 'componentType': at[0]}, 'values': {'bufferView': g.add_view((q := np.rint(np.clip(X, -1, 1) * full).astype(d)).tobytes())}}, **({} if normal else {'min': np.minimum(q.min(0), 0).tolist(), 'max': np.maximum(q.max(0), 0).tolist()})}); return len(G['accessors']) - 1
            for t in p['targets']:
                P = g.accessor(t['POSITION']).astype(float); N = g.accessor(t['NORMAL']).astype(float) if 'NORMAL' in t else np.zeros_like(P); has = 'NORMAL' in t
                a = np.linalg.norm(P, axis=1) > POS; b = np.linalg.norm(N, axis=1) > NOR; worst = max(worst, abs(P).max()); rows = np.flatnonzero(a | b); total[0] += len(P); total[1] += len(rows)
                if not len(rows):                                    # nothing here: every such shape of the part shares one empty list
                    if none is None: z = np.zeros(1, int); at = index(z); none = sparse(z, at, np.zeros((1, 3)), False), sparse(z, at, np.zeros((1, 3)), True)
                    t['POSITION'] = none[0]
                    if has: t['NORMAL'] = none[1]
                    continue
                at = index(rows); t['POSITION'] = sparse(rows, at, P[rows], False)
                if has: t['NORMAL'] = sparse(rows, at, N[rows], True)
    assert worst < 1, worst
    for key in ('extensionsUsed', 'extensionsRequired'): G[key] = sorted(set(G.get(key, [])) | {'KHR_mesh_quantization'})
    log.append(f'  shapes: {total[1] / 1e6:.2f} M entries kept, furthest {worst * 1000:.0f} mm, {len(wide)} shapes ({sum(wide) / 1e6:.2f} M) with full-range normals')


def attributes(g, log):
    """Weights and tangents in 16 bits; index lists in 16 bits where they fit. Same values to the eye and to the solver."""
    G = g.gltf
    def pack(i, dtype, ctype, scale, pad=False):
        x = g.accessor(i).astype(float); q = np.rint(np.clip(x, -1, 1) * scale).astype(dtype)
        if pad: q = np.c_[q, np.zeros(len(q), dtype)]
        A = G['accessors'][i]; v = g.add_view(q.tobytes())
        if pad: G['bufferViews'][v]['byteStride'] = q.shape[1] * q.itemsize
        G['accessors'].append({'bufferView': v, 'componentType': ctype, 'normalized': True, 'count': A['count'], 'type': A['type']}); return len(G['accessors']) - 1
    for mesh in G['meshes']:
        for p in mesh['primitives']:
            a = p['attributes']; A = G['accessors']
            if 'WEIGHTS_0' in a and A[a['WEIGHTS_0']]['componentType'] == 5126:
                w = g.accessor(a['WEIGHTS_0']).astype(float); w /= np.maximum(w.sum(1, keepdims=True), 1e-9); q = np.rint(w * 65535).astype(np.int64); q[np.arange(len(q)), q.argmax(1)] += 65535 - q.sum(1)
                G['accessors'].append({'bufferView': g.add_view(q.astype('<u2').tobytes()), 'componentType': 5123, 'normalized': True, 'count': len(q), 'type': 'VEC4'}); a['WEIGHTS_0'] = len(A) - 1
            if 'TANGENT' in a and A[a['TANGENT']]['componentType'] == 5126: a['TANGENT'] = pack(a['TANGENT'], '<i2', 5122, 32767)
            if 'indices' in p and A[p['indices']]['componentType'] == 5125:
                f = g.accessor(p['indices'])
                if f.max() < 65535: A.append({'bufferView': g.add_view(f.astype('<u2').tobytes()), 'componentType': 5123, 'count': len(f), 'type': 'SCALAR'}); p['indices'] = len(A) - 1


def tidy(g, log):
    """Vertex data nobody reads, and digits past what a 32-bit number holds."""
    G = g.gltf; used = {0}; gone = 0
    for m in G['materials']: used |= {int(x) for x in re.findall(r'"texCoord": ?(\d)', json.dumps(m))}
    for mesh in G['meshes']:
        for p in mesh['primitives']:
            for k in list(p['attributes']):
                if k == 'COLOR_1' or k.startswith('TEXCOORD_') and int(k[9:]) not in used: del p['attributes'][k]; gone += 1
    def short(x):
        if isinstance(x, float): return float(f'{x:.7g}')
        if isinstance(x, list): return [short(v) for v in x]
        if isinstance(x, str) and len(x) > 1000 and x[0] in '{[':
            try: return json.dumps(short(json.loads(x)), separators=(',', ':'))
            except ValueError: return x
        if isinstance(x, dict): return {k: short(v) for k, v in x.items()}
        return x
    was = len(json.dumps(G))
    for part in [G, *G['nodes'], *G['meshes'], *G.get('scenes', [])]:
        if 'extras' in part: part['extras'] = short(part['extras'])
    log.append(f'  settings {was / 1e6:.1f} -> {len(json.dumps(G)) / 1e6:.1f} MB, {gone} unread vertex lists gone')


if __name__ == '__main__':
    who, src, dst = sys.argv[1:4]; t = time.time(); path = V / src / f'{who}.glb'; g = Glb(path); log = []; cut_holes(g, log); pictures(g, log); shapes(g, log); attributes(g, log); tidy(g, log)
    out = V / dst / f'{who}.glb'; out.parent.mkdir(exist_ok=True, parents=True)
    if out.exists(): out.unlink()
    size = g.save(out); print(f'{who} {src} {path.stat().st_size / 1e6:.1f} MB -> {dst} {size / 1e6:.1f} MB in {time.time() - t:.0f} s'); print('\n'.join(log))
