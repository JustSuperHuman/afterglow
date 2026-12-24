"""Put the solved anatomy (sculpt.py) into a full-quality model.

    .cache/mocap/venv/Scripts/python.exe scripts/color_best/anatomize.py <who> <from tag> <to tag>
"""
import sys
from build import *
who, tag, out = sys.argv[1:4]
z = np.load(ROOT / f'artifacts/color-anatomy/{who}-{tag}-sculpt.npz'); m = studio.Model(who, tag); assert len(z['base']) == len(m.p)
keys = {k: z[k].astype(float) for k in z.files if k != 'base'}; install(m.g, m, z['base'].astype(float), keys)
for mesh in m.g.gltf['meshes']:
    for pr in mesh['primitives']:
        for k, i in list(pr['attributes'].items()) + [(k, i) for t in pr.get('targets', []) for k, i in t.items()]: assert np.isfinite(m.g.accessor(i).astype(float)).all(), (mesh['name'], k)
path = B / 'versions' / out / f'{who}.glb'; path.parent.mkdir(exist_ok=True, parents=True)
if path.exists(): path.unlink()                                      # never write through a hard link
print(who, tag, '->', out, m.g.save(path) >> 20, 'MB')
