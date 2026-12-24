"""Inspect a Color dancer GLB: Body primitives, skin attributes and corrective morph targets.

    python scripts/inspect-color-glb.py assets/public/models/mr-color.glb
"""
import json, struct, sys
import numpy as np

path = sys.argv[1]
with open(path, 'rb') as f:
    magic, version, length = struct.unpack('<III', f.read(12))
    clen, ctype = struct.unpack('<II', f.read(8)); gltf = json.loads(f.read(clen))
    blen, btype = struct.unpack('<II', f.read(8)); blob = f.read(blen)
COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NUM = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def accessor(i):
    a = gltf['accessors'][i]; n = NUM[a['type']]; dt = COMP[a['componentType']]
    if 'bufferView' in a:
        bv = gltf['bufferViews'][a['bufferView']]; off = bv.get('byteOffset', 0) + a.get('byteOffset', 0); stride = bv.get('byteStride')
        if stride and stride != np.dtype(dt).itemsize * n:
            raw = np.frombuffer(blob, np.uint8, count=stride * a['count'], offset=off).reshape(a['count'], stride)[:, :np.dtype(dt).itemsize * n]
            out = np.frombuffer(raw.tobytes(), dt).reshape(a['count'], n).copy()
        else: out = np.frombuffer(blob, dt, count=a['count'] * n, offset=off).reshape(a['count'], n).copy()
    else: out = np.zeros((a['count'], n), dt)
    if 'sparse' in a:
        s = a['sparse']; iv = gltf['bufferViews'][s['indices']['bufferView']]; vv = gltf['bufferViews'][s['values']['bufferView']]
        idx = np.frombuffer(blob, COMP[s['indices']['componentType']], count=s['count'], offset=iv.get('byteOffset', 0) + s['indices'].get('byteOffset', 0))
        out[idx] = np.frombuffer(blob, dt, count=s['count'] * n, offset=vv.get('byteOffset', 0) + s['values'].get('byteOffset', 0)).reshape(s['count'], n)
    return out


print(path, 'meshes', [m['name'] for m in gltf['meshes']])
for node in gltf['nodes']:
    if node.get('extras') and any(k.startswith('afterglow') for k in node['extras']): print('node', node.get('name'), {k: (v if len(str(v)) < 160 else str(v)[:160]) for k, v in node['extras'].items() if k.startswith('afterglow')})
body = next(m for m in gltf['meshes'] if 'Body' in m['name'])
names = body.get('extras', {}).get('targetNames', [])
print('targets', names)
skin = gltf['skins'][0]; joints = [gltf['nodes'][j]['name'] for j in skin['joints']]
for pi, prim in enumerate(body['primitives']):
    P = accessor(prim['attributes']['POSITION']); at = prim['attributes']
    line = f"prim {pi} material {gltf['materials'][prim['material']]['name']} verts {len(P)} attrs {sorted(at)}"
    if '_DQS' in at: d = accessor(at['_DQS']); line += f" dqs max {d.max():.3f}"
    W = accessor(at['WEIGHTS_0']).astype(np.float64); J = accessor(at['JOINTS_0'])
    if W.dtype != np.float64 or W.max() > 1.5: W = W / W.sum(1, keepdims=True)
    line += f" weight sum {W.sum(1).min():.3f}..{W.sum(1).max():.3f}"
    print(line)
    for ti, t in enumerate(prim.get('targets', [])):
        if ti < len(names) and names[ti].startswith('ArmPose'):
            D = accessor(t['POSITION']); size = np.linalg.norm(D, axis=1); big = np.argsort(-size)[:3]
            sparse = 'sparse' in gltf['accessors'][t['POSITION']]
            print(f"   {names[ti]}: moved {(size > 1e-4).sum()} max {1e3 * size.max():.1f} mm p99.9 {1e3 * np.quantile(size, .999):.1f} mm sparse={sparse} at {np.round(P[big], 3).tolist()}")
