"""Check an exported Color dancer against its shoulder rebuild: bind positions, skin weights, dual-quaternion share.

    python scripts/verify-color-glb-skin.py mr-color [--glb assets/public/models/mr-color.glb] [--work artifacts/color-shoulders]

The export re-rests the forearms, hands and legs, so only vertices the arm chain below the elbow and the legs do not
own are compared.
"""
import argparse, json, struct, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument('character'); ap.add_argument('--glb'); ap.add_argument('--work', type=Path, default=ROOT / 'artifacts/color-shoulders')
a = ap.parse_args()
path = a.glb or ROOT / 'assets/public/models' / f'{a.character}.glb'
with open(path, 'rb') as f:
    f.read(12); clen, _ = struct.unpack('<II', f.read(8)); gltf = json.loads(f.read(clen)); blen, _ = struct.unpack('<II', f.read(8)); blob = f.read(blen)
COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}; NUM = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def accessor(i):
    acc = gltf['accessors'][i]; n = NUM[acc['type']]; dt = COMP[acc['componentType']]; bv = gltf['bufferViews'][acc['bufferView']]
    off = bv.get('byteOffset', 0) + acc.get('byteOffset', 0); stride = bv.get('byteStride'); size = np.dtype(dt).itemsize * n
    if stride and stride != size:
        raw = np.frombuffer(blob, np.uint8, count=stride * (acc['count'] - 1) + size, offset=off)
        return np.stack([np.frombuffer(raw[k * stride:k * stride + size].tobytes(), dt) for k in range(acc['count'])])
    return np.frombuffer(blob, dt, count=acc['count'] * n, offset=off).reshape(acc['count'], n).copy()


body = next(m for m in gltf['meshes'] if 'Body' in m['name'])
node = next(n for n in gltf['nodes'] if n.get('mesh') == gltf['meshes'].index(body)); skin = gltf['skins'][node['skin']]
joints = [gltf['nodes'][j]['name'] for j in skin['joints']]
P = []; J = []; W = []; DQ = []
for prim in body['primitives']:
    at = prim['attributes']; P.append(accessor(at['POSITION'])); J.append(accessor(at['JOINTS_0'])); w = accessor(at['WEIGHTS_0']).astype(np.float64)
    W.append(w / w.sum(1, keepdims=True)); DQ.append(accessor(at['_DQS'])[:, 0] if '_DQS' in at else np.zeros(len(P[-1])))
P = np.concatenate(P).astype(np.float64); J = np.concatenate(J); W = np.concatenate(W); DQ = np.concatenate(DQ)
P = np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)                                # glTF Y-up -> Blender Z-up
rb = np.load(a.work / a.character / 'rebuild.npz', allow_pickle=True); names = [str(n) for n in rb['bone_names']]
rename = {'CC_Base_Hip': 'Hips', 'CC_Base_Waist': 'Spine', 'CC_Base_Spine01': 'Spine1', 'CC_Base_Spine02': 'Spine2', 'CC_Base_NeckTwist01': 'Neck', 'CC_Base_Head': 'Head'}
for side, c in (('Left', 'L'), ('Right', 'R')):
    for old, new in (('Clavicle', 'Shoulder'), ('Upperarm', 'Arm'), ('Forearm', 'ForeArm'), ('Hand', 'Hand'), ('Thigh', 'UpLeg'), ('Calf', 'Leg'), ('Foot', 'Foot'), ('ToeBase', 'ToeBase')):
        rename[f'CC_Base_{c}_{old}'] = side + new
col = {n: i for i, n in enumerate(joints)}
ref = np.zeros((len(rb['bind']), len(joints)))
for k in range(rb['idx'].shape[1]):
    for j in np.unique(rb['idx'][:, k]):
        nm = rename.get(names[j], names[j]); rows = rb['idx'][:, k] == j
        if nm in col: ref[rows, col[nm]] += rb['w'][rows, k]
got = np.zeros((len(P), len(joints)))
for k in range(4): np.add.at(got, (np.arange(len(P)), J[:, k]), W[:, k])
dist, hit = cKDTree(rb['bind']).query(P)
ok = dist < 2e-4
print(f'{a.character}: {len(P)} GLB vertices, {int(ok.sum())} lie on the rebuilt bind (the rest were re-rested by the export)')
ok = ok & rb['domain'][hit]                                                 # the rebuilt shoulders are what this checks
# the export re-rests the forearm, so skin the elbow carries has moved and cannot be matched by position
elbow = got[:, [i for i, n in enumerate(joints) if any(k in n for k in ('ForeArm', 'Forearm', 'Elbow', 'Hand'))]].sum(1)
ok = ok & (elbow < .01)
dw = np.abs(got[ok] - ref[hit[ok]]).max(1)
print('  skin weights on the rebuilt shoulders: worst difference %.4f, vertices off by more than 0.01: %d' % (dw.max(), int((dw > .01).sum())))
ddq = np.abs(DQ[ok] - rb['dq'][hit[ok]])
print('  dual-quaternion share: worst difference %.4f' % ddq.max())
dom = rb['domain'][hit]
far = (~ok) & dom
print('  rebuilt-shoulder vertices not on the bind: %d' % int(far.sum()))
if (dw > .05).any():
    bad = np.where(ok)[0][dw > .01][:5]
    for i in bad:
        print('   at', np.round(P[i], 3), 'glb', {joints[j]: round(float(got[i, j]), 3) for j in np.nonzero(got[i])[0]}, 'rebuild', {joints[j]: round(float(ref[hit[i], j]), 3) for j in np.nonzero(ref[hit[i]])[0]})
    sys.exit(1)
# where the export moved skin that no re-rested joint owns
keep = ['Spine2', 'Spine1', 'Spine', 'Neck', 'LeftShoulder', 'RightShoulder', 'CC_Base_L_UpperarmTwist01', 'CC_Base_R_UpperarmTwist01', 'CC_Base_L_RibsTwist', 'CC_Base_R_RibsTwist', 'CC_Base_L_Breast', 'CC_Base_R_Breast']
own = got[:, [col[n] for n in keep if n in col]].sum(1) > .999
moved = own & (dist > 1e-3)
print('  torso and shoulder skin displaced by more than 1 mm: %d vertices, worst %.1f mm' % (int(moved.sum()), 1e3 * dist[own].max() if own.any() else 0))
if moved.any():
    c = P[moved]; print('   around', np.round(c.mean(0), 3), 'x %.3f..%.3f y %.3f..%.3f z %.3f..%.3f' % (c[:, 0].min(), c[:, 0].max(), c[:, 1].min(), c[:, 1].max(), c[:, 2].min(), c[:, 2].max()))
    top = np.argsort(-got[moved].sum(0))[:6]; print('   weights there:', {joints[j]: round(float(got[moved][:, j].mean()), 2) for j in top})
    sys.exit(1)
