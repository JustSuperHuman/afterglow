"""Rewrite parts of a GLB: exact normals for the Color dancers' corrective shapes.

A corrective's offsets are solved through skin maps that differ from vertex to vertex, so the normals Blender's
exporter derives from a shape key are noise where the corrective matters most (armpit, elbow and knee folds), and are
written densely for every vertex of every shape. `replace_target_normals` puts the offsets computed with the shapes
(color_skin.normal_offset) in their place as sparse accessors, and `Glb.save` leaves out what nothing refers to any
more. Pure numpy, so the export can call it inside Blender.
"""
import json, struct
import numpy as np

COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NUM = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}


class Glb:
    def __init__(self, path):
        with open(path, 'rb') as f:
            magic, version, _ = struct.unpack('<4sII', f.read(12)); assert magic == b'glTF' and version == 2, 'not a glTF 2 binary'
            n, kind = struct.unpack('<II', f.read(8)); assert kind == 0x4E4F534A; self.gltf = json.loads(f.read(n))
            n, kind = struct.unpack('<II', f.read(8)); assert kind == 0x004E4942; self.blob = f.read(n)
        assert len(self.gltf['buffers']) == 1 and 'uri' not in self.gltf['buffers'][0], 'expected one embedded buffer'
        unsupported = {'KHR_draco_mesh_compression', 'EXT_meshopt_compression'} & set(self.gltf.get('extensionsUsed', []))
        assert not unsupported, f'compressed buffers are not handled: {unsupported}'
        self.added = {}                                             # bufferView index -> bytes, for views made here

    def view_bytes(self, index):
        if index in self.added: return self.added[index]
        bv = self.gltf['bufferViews'][index]; off = bv.get('byteOffset', 0); return self.blob[off:off + bv['byteLength']]

    def _read(self, view, dtype, width, count, offset=0):
        bv = self.gltf['bufferViews'][view]; data = self.view_bytes(view); size = np.dtype(dtype).itemsize * width; stride = bv.get('byteStride') or size
        if stride != size:
            raw = np.frombuffer(data, np.uint8, count=stride * (count - 1) + size, offset=offset)
            return raw[(np.arange(count)[:, None] * stride + np.arange(size)[None]).ravel()].view(dtype).reshape(count, width).copy()
        return np.frombuffer(data, dtype, count=count * width, offset=offset).reshape(count, width).copy()

    def accessor(self, index):
        acc = self.gltf['accessors'][index]; width = NUM[acc['type']]; dtype = COMP[acc['componentType']]
        out = self._read(acc['bufferView'], dtype, width, acc['count'], acc.get('byteOffset', 0)) if 'bufferView' in acc else np.zeros((acc['count'], width), dtype)
        if 'sparse' in acc:
            sp = acc['sparse']; rows = self._read(sp['indices']['bufferView'], COMP[sp['indices']['componentType']], 1, sp['count'], sp['indices'].get('byteOffset', 0))[:, 0]
            out[rows] = self._read(sp['values']['bufferView'], dtype, width, sp['count'], sp['values'].get('byteOffset', 0))
        return out

    def add_view(self, data):
        self.gltf['bufferViews'].append({'buffer': 0, 'byteLength': len(data)}); index = len(self.gltf['bufferViews']) - 1; self.added[index] = bytes(data); return index

    def add_sparse(self, count, rows, values):
        """A float VEC3 accessor of `count` zeros with `values` at `rows`; returns its index."""
        rows = np.asarray(rows); values = np.asarray(values, np.float32).reshape(-1, 3)
        if not len(rows): rows = np.zeros(1, np.int64); values = np.zeros((1, 3), np.float32)        # a sparse accessor needs one entry
        kind = 5123 if count <= 65535 else 5125
        self.gltf['accessors'].append({'componentType': 5126, 'count': int(count), 'type': 'VEC3', 'sparse': {
            'count': int(len(rows)), 'indices': {'bufferView': self.add_view(rows.astype(COMP[kind]).tobytes()), 'componentType': kind},
            'values': {'bufferView': self.add_view(values.tobytes())}}})
        return len(self.gltf['accessors']) - 1

    def save(self, path):
        """Write the file with only the accessors and buffer views something still refers to."""
        g = self.gltf; used = set()
        def each_reference(fn):                                     # fn(holder, key) for every place an accessor index is kept
            for mesh in g.get('meshes', []):
                for prim in mesh['primitives']:
                    for key in prim['attributes']: fn(prim['attributes'], key)
                    if 'indices' in prim: fn(prim, 'indices')
                    for target in prim.get('targets', []):
                        for key in target: fn(target, key)
            for skin in g.get('skins', []):
                if 'inverseBindMatrices' in skin: fn(skin, 'inverseBindMatrices')
            for animation in g.get('animations', []):
                for sampler in animation['samplers']: fn(sampler, 'input'); fn(sampler, 'output')
        each_reference(lambda holder, key: used.add(holder[key]))
        order = sorted(used); renumber = {old: new for new, old in enumerate(order)}
        each_reference(lambda holder, key: holder.__setitem__(key, renumber[holder[key]]))
        g['accessors'] = [g['accessors'][i] for i in order]
        views = set()
        for acc in g['accessors']:
            if 'bufferView' in acc: views.add(acc['bufferView'])
            if 'sparse' in acc: views.add(acc['sparse']['indices']['bufferView']); views.add(acc['sparse']['values']['bufferView'])
        for image in g.get('images', []):
            if 'bufferView' in image: views.add(image['bufferView'])
        order = sorted(views); renumber = {old: new for new, old in enumerate(order)}; chunks = []; size = 0; kept = []
        for old in order:
            data = self.view_bytes(old); bv = dict(g['bufferViews'][old]); bv['byteOffset'] = size; bv['byteLength'] = len(data); bv['buffer'] = 0; kept.append(bv)
            pad = (-len(data)) % 4; chunks.append(data); chunks.append(b'\0' * pad); size += len(data) + pad
        for acc in g['accessors']:
            if 'bufferView' in acc: acc['bufferView'] = renumber[acc['bufferView']]
            if 'sparse' in acc:
                for part in ('indices', 'values'): acc['sparse'][part]['bufferView'] = renumber[acc['sparse'][part]['bufferView']]
        for image in g.get('images', []):
            if 'bufferView' in image: image['bufferView'] = renumber[image['bufferView']]
        g['bufferViews'] = kept; g['buffers'][0]['byteLength'] = size
        text = json.dumps(g, separators=(',', ':')).encode(); text += b' ' * ((-len(text)) % 4)
        with open(path, 'wb') as f:
            f.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(text) + 8 + size)); f.write(struct.pack('<II', len(text), 0x4E4F534A)); f.write(text)
            f.write(struct.pack('<II', size, 0x004E4942))
            for chunk in chunks: f.write(chunk)
        self.blob = b''.join(chunks); self.added = {}
        return 12 + 8 + len(text) + 8 + size


def nearest(points):
    """lookup(queries) -> (index of the nearest of `points`, distance), with whatever k-d tree is at hand."""
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(points); return lambda q: tree.query(q)[::-1]
    except ImportError:
        from mathutils import kdtree, Vector                       # inside Blender
        tree = kdtree.KDTree(len(points)); [tree.insert(Vector(p), i) for i, p in enumerate(points)]; tree.balance()
        def lookup(q):
            found = [tree.find(Vector(p)) for p in q]; return np.array([f[1] for f in found]), np.array([f[2] for f in found])
        return lookup


def replace_target_normals(glb, mesh, positions, offsets, tolerance=1e-4):
    """Give morph targets of the mesh named `mesh` the normal offsets in `offsets` ({target name: (n,3)}),
    which are per vertex of `positions` (n,3), both in the file's own space. The file splits vertices along UV seams;
    each of its vertices takes the offset of the vertex it was split from. Returns (targets rewritten, values kept)."""
    lookup = nearest(np.asarray(positions, np.float64)); done = set(); kept = 0
    for m in glb.gltf['meshes']:
        if m['name'] != mesh: continue
        names = m.get('extras', {}).get('targetNames', [])
        for prim in m['primitives']:
            at = glb.accessor(prim['attributes']['POSITION']).astype(np.float64); index, distance = lookup(at)
            assert float(np.max(distance)) < tolerance, f'{m["name"]}: a vertex lies {float(np.max(distance)) * 1e3:.3f} mm from every vertex it could have been split from'
            for k, name in enumerate(names):
                if name not in offsets: continue
                rows = offsets[name][index].astype(np.float32); keep = np.where(np.linalg.norm(rows, axis=1) > 1e-5)[0]
                prim['targets'][k]['NORMAL'] = glb.add_sparse(len(at), keep, rows[keep]); done.add(name); kept += len(keep)
    return len(done), kept
