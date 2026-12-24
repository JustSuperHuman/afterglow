"""Replay a pose dumped from the stage (dump-color-pose-web.mjs) on the exported GLB with plain linear skinning, in the
chest's frame, and render it in clay. Shows what the runtime's joints do to the shipped mesh, outside the renderer.

    python scripts/replay-color-pose.py <character> <time> [--glb path] [--views back,front]
"""
import argparse, json, os, struct, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLENDER = os.environ.get('BLENDER_PATH') or str(ROOT / '.cache/blender/blender-5.2.3-windows-x64/blender.exe')
ap = argparse.ArgumentParser(); ap.add_argument('character'); ap.add_argument('time'); ap.add_argument('--glb'); ap.add_argument('--views', default='back,front,Rback,Lback')
a = ap.parse_args()
path = a.glb or ROOT / 'assets/public/models' / f'{a.character}.glb'
with open(path, 'rb') as f:
    f.read(12); clen, _ = struct.unpack('<II', f.read(8)); gltf = json.loads(f.read(clen)); blen, _ = struct.unpack('<II', f.read(8)); blob = f.read(blen)
COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}; NUM = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def accessor(i):
    acc = gltf['accessors'][i]; n = NUM[acc['type']]; dt = COMP[acc['componentType']]; bv = gltf['bufferViews'][acc['bufferView']]
    return np.frombuffer(blob, dt, count=acc['count'] * n, offset=bv.get('byteOffset', 0) + acc.get('byteOffset', 0)).reshape(acc['count'], n).copy()


body = next(m for m in gltf['meshes'] if 'Body' in m['name'])
node = next(n for n in gltf['nodes'] if n.get('mesh') == gltf['meshes'].index(body)); skin = gltf['skins'][node['skin']]
joints = [gltf['nodes'][j]['name'] for j in skin['joints']]
pose = json.load(open(ROOT / 'artifacts/color-shoulders' / a.character / 'web' / f'pose-{a.time}.json'))
G = np.stack([np.array(pose['joints'][n]).reshape(4, 4).T for n in joints])       # three stores column-major
chest = np.linalg.inv(G[joints.index('Spine2')])
V = []; F = []; base = 0
for prim in body['primitives']:
    at = prim['attributes']; P = accessor(at['POSITION']).astype(np.float64); J = accessor(at['JOINTS_0']); W = accessor(at['WEIGHTS_0']).astype(np.float64)
    W /= W.sum(1, keepdims=True); M = (W[:, :, None, None] * G[J]).sum(1)
    posed = np.einsum('nij,nj->ni', M[:, :3, :3], P) + M[:, :3, 3]
    posed = posed @ chest[:3, :3].T + chest[:3, 3]                              # back into the chest's bind frame
    V.append(np.stack([posed[:, 0], -posed[:, 2], posed[:, 1]], 1)); F.append(accessor(prim['indices']).reshape(-1, 3).astype(np.int64) + base); base += len(P)
V = np.concatenate(V); F = np.concatenate(F)
out = ROOT / 'artifacts/color-shoulders' / a.character / 'review'; out.mkdir(parents=True, exist_ok=True)
np.savez(out / 'replay.npz', v=V, f=F)
sz = float(np.quantile(V[:, 2], .93))
views = {'back': dict(az=180, el=5, dist=1.7, target=[0, 0, sz - .12]), 'front': dict(az=0, el=5, dist=1.7, target=[0, 0, sz - .12]),
         'Rback': dict(az=195, el=3, dist=1.0, target=[-.19, 0, sz - .09]), 'Lback': dict(az=165, el=3, dist=1.0, target=[.19, 0, sz - .09]),
         'Rfront': dict(az=-15, el=3, dist=1.0, target=[-.19, 0, sz - .09]), 'Lfront': dict(az=15, el=3, dist=1.0, target=[.19, 0, sz - .09])}
job = dict(res=[900, 900], items=[dict(npz=str(out / 'replay.npz'), v='v', f='f', color=None, out=str(out / f'replay-{a.time}'), views=[dict(name=v, lens=70, **views[v]) for v in a.views.split(',')])])
(out / 'replay.json').write_text(json.dumps(job))
r = subprocess.run([BLENDER, '-b', '--factory-startup', '--python-exit-code', '1', '--python', str(ROOT / 'scripts/render-color-clay.py'), '--', str(out / 'replay.json')], capture_output=True, text=True)
os.remove(out / 'replay.npz')
print('REPLAY', out / f'replay-{a.time}-*.png' if 'RENDER DONE' in r.stdout else r.stdout[-2000:] + r.stderr[-2000:])
