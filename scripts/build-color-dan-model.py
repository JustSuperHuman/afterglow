"""Mr. Color v3, step 4 (Blender 5.2): write the Dan-structured source model.

Reads the fitted surface from scripts/fit-color-dan-torso.py and the transferred maps from
scripts/transfer-color-dan-textures.py, and writes a new .blend next to the original (which is never modified):

- DanRig rests in Dan's authored A pose (upper arms 29 degrees below horizontal, as CC4's weights expect).
- Body's 14k cage takes Dan's layout on the torso, shoulders and upper arms; every facial shape key keeps its delta.
- The Multires is rebuilt from scratch (level 3) and reshaped onto the fitted sculpt.
- Skin weights across the armpit (shoulder girdle bones only) are smoothed on the cage so the turn from torso to arm
  spreads over a few centimetres instead of one edge loop.
- 'dqs_mask' covers the shoulder girdle; a second Armature modifier blends dual-quaternion skinning in there, which
  is what the dance runtime does too.
- Body and Arm materials read the transferred maps in hybrid/tex_v3.

    blender -b --factory-startup --python-exit-code 1 -P scripts/build-color-dan-model.py -- [--source acc|base]
"""
import bpy, sys, json, argparse, hashlib, numpy as np
from pathlib import Path
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'artifacts/mr-color-dan-rebuild'
MODEL = ROOT / 'assets/characters/mr-color/model'
TEX3 = ROOT / 'assets/characters/mr-color/hybrid/tex_v3'
ap = argparse.ArgumentParser(); ap.add_argument('--source', choices=['acc', 'base'], default='acc')
args = ap.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
src = MODEL / ('mrcolor_v2_acc.blend' if args.source == 'acc' else 'mrcolor_v2.blend')
dst = MODEL / ('mrcolor_v3_acc.blend' if args.source == 'acc' else 'mrcolor_v3.blend')
z = np.load(WORK / 'stage1.npz'); c2 = np.load(WORK / 'stage2_cast.npz'); s2 = np.load(WORK / 'stage2.npz')
arm_pose = json.load(open(WORK / 'arm_pose.json'))
bpy.ops.wm.open_mainfile(filepath=str(src), load_ui=False, use_scripts=False)
scene = bpy.context.scene
arm = bpy.data.objects['DanRig']; body = bpy.data.objects['Body']; me = body.data
arm.animation_data_clear(); arm.data.pose_position = 'POSE'
for pb in arm.pose.bones: pb.matrix_basis = Matrix.Identity(4)
bpy.context.view_layer.update()
report = {'source': str(src), 'sourceSha256': hashlib.file_digest(src.open('rb'), 'sha256').hexdigest()}

# ---------------------------------------------------------------- the cage this build was fitted to
Mb = np.array(body.matrix_world); Mbi = np.linalg.inv(Mb)
kb = me.shape_keys.key_blocks
nc = len(me.vertices)
basis_local = np.empty(nc * 3); kb[0].data.foreach_get('co', basis_local); basis_local = basis_local.reshape(-1, 3)
basis_world = basis_local @ Mb[:3, :3].T + Mb[:3, 3]
fit_err = np.linalg.norm(basis_world - z['C_rest'], axis=1).max()
assert fit_err < 1e-5, f'{src.name} Body differs from the fitted cage by {fit_err * 1e3:.3f} mm'

# ---------------------------------------------------------------- rig: Dan's A pose becomes the rest
Ra = np.array(arm.matrix_world.to_3x3()); Ra /= np.linalg.norm(Ra, axis=0, keepdims=True)
for c in 'LR':
    pb = arm.pose.bones[f'CC_Base_{c}_Upperarm']
    Rl = Ra.T @ np.array(arm_pose[c]) @ Ra; piv = Vector(pb.head)
    pb.matrix = Matrix.Translation(piv) @ Matrix(Rl.tolist()).to_4x4() @ Matrix.Translation(-piv) @ pb.matrix
    bpy.context.view_layer.update()
for o in bpy.context.view_layer.objects: o.select_set(False)
arm.select_set(True); bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode='POSE'); bpy.ops.pose.armature_apply(selected=False); bpy.ops.object.mode_set(mode='OBJECT')
arm.data['afterglow_rest'] = 'dan-a-pose'

# ---------------------------------------------------------------- cage: Dan's layout; facial keys keep their deltas
new_local = (c2['Cb'] - Mb[:3, 3]) @ Mbi[:3, :3].T
delta = new_local - basis_local
for k in kb:
    co = np.empty(nc * 3); k.data.foreach_get('co', co)
    k.data.foreach_set('co', (co.reshape(-1, 3) + delta).ravel())
me.vertices.foreach_set('co', new_local.ravel()); me.update()

# ---------------------------------------------------------------- skin weights: the smoothed armpit weights the fit used
names = [g.name for g in body.vertex_groups]
dnames = [str(n) for n in c2['dnames']]; Ws = c2['Ws']
W = np.zeros((nc, len(dnames)))
gi = {g.index: g.name for g in body.vertex_groups}
col = {n: i for i, n in enumerate(dnames)}
for v in me.vertices:
    for g in v.groups:
        if gi[g.group] in col: W[v.index, col[gi[g.group]]] = g.weight
Wn = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
changed = 0
for i, n in enumerate(dnames):
    g = body.vertex_groups[n]
    diff = np.nonzero(np.abs(Ws[:, i] - Wn[:, i]) > 1e-6)[0]
    for v in diff:
        if Ws[v, i] > 1e-5: g.add([int(v)], float(Ws[v, i]), 'REPLACE')
        else: g.remove([int(v)])
    changed += len(diff)
report['weightsSmoothed'] = {'entries': changed}
# dual-quaternion region (shoulder girdle, not elbows / hands / head)
dq = c2['dq_c']
if 'dqs_mask' in body.vertex_groups: body.vertex_groups.remove(body.vertex_groups['dqs_mask'])
gdq = body.vertex_groups.new(name='dqs_mask')
for v in np.nonzero(dq > 1e-4)[0]: gdq.add([int(v)], float(dq[v]), 'REPLACE')
report['dqsMaskVertices'] = int((dq > 0.01).sum())
lbs = next(m for m in body.modifiers if m.type == 'ARMATURE')
lbs.use_deform_preserve_volume = False
dqm = body.modifiers.new('Armature DQS', 'ARMATURE')
dqm.object = arm; dqm.use_deform_preserve_volume = True; dqm.vertex_group = 'dqs_mask'; dqm.use_multi_modifier = True
for o in bpy.context.view_layer.objects: o.select_set(False)
body.select_set(True); bpy.context.view_layer.objects.active = body
bpy.ops.object.modifier_move_to_index(modifier=dqm.name, index=list(body.modifiers).index(lbs) + 1)

# ---------------------------------------------------------------- Multires: rebuild and reshape onto the fitted sculpt
values = {k.name: k.value for k in kb}
for k in kb: k.value = 0.0
psys = [m for m in body.modifiers if m.type == 'PARTICLE_SYSTEM']
for m in psys: m.show_viewport = False
mr = next(m for m in body.modifiers if m.type == 'MULTIRES')
mr.levels = 0; mr.sculpt_levels = 0
bpy.ops.object.multires_higher_levels_delete(modifier=mr.name)
for _ in range(3): bpy.ops.object.multires_subdivide(modifier=mr.name, mode='CATMULL_CLARK')
mr.levels = 3; mr.sculpt_levels = 3; mr.render_levels = 3
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
dense = bpy.data.meshes.new_from_object(body.evaluated_get(dg))
TA = s2['TA'].astype(np.float64)
assert len(dense.vertices) == len(TA), (len(dense.vertices), len(TA))
dense.vertices.foreach_set('co', ((TA - Mb[:3, 3]) @ Mbi[:3, :3].T).ravel()); dense.update()
tgt = bpy.data.objects.new('ReshapeTarget', dense); scene.collection.objects.link(tgt); tgt.matrix_world = body.matrix_world.copy()
for o in bpy.context.view_layer.objects: o.select_set(False)
tgt.select_set(True); body.select_set(True); bpy.context.view_layer.objects.active = body
assert 'FINISHED' in bpy.ops.object.multires_reshape(modifier=mr.name)
bpy.data.objects.remove(tgt); bpy.data.meshes.remove(dense)
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
chk = bpy.data.meshes.new_from_object(body.evaluated_get(dg))
P = np.empty(len(chk.vertices) * 3); chk.vertices.foreach_get('co', P); P = P.reshape(-1, 3) @ Mb[:3, :3].T + Mb[:3, 3]
bpy.data.meshes.remove(chk)
err = np.linalg.norm(P - TA, axis=1)
report['reshapeErrorMm'] = {'mean': float(err.mean() * 1e3), 'p99': float(np.quantile(err, .99) * 1e3), 'max': float(err.max() * 1e3)}
cage_now = np.empty(nc * 3); me.vertices.foreach_get('co', cage_now)
report['cageMovedByReshapeMm'] = float(np.linalg.norm(cage_now.reshape(-1, 3) - new_local, axis=1).max() * 1e3 * Mb[0, 0] * 100 / 100)
print('RESHAPE', json.dumps(report['reshapeErrorMm']), flush=True)
for k in kb: k.value = values[k.name]
for m in psys: m.show_viewport = True
mr.levels = 1

# ---------------------------------------------------------------- materials: transferred maps
swapped = 0
for mat in me.materials:
    if not mat or not mat.node_tree or mat.name not in ('MrColor Body', 'MrColor Arm'): continue
    for n in mat.node_tree.nodes:
        if n.type == 'TEX_IMAGE' and n.image:
            f = TEX3 / Path(bpy.path.abspath(n.image.filepath)).name
            if f.exists():
                img = bpy.data.images.load(str(f), check_existing=True)
                img.colorspace_settings.name = n.image.colorspace_settings.name
                img.filepath = bpy.path.relpath(str(f), start=str(dst.parent))
                n.image = img; swapped += 1
report['mapsSwapped'] = swapped
assert swapped >= 28, f'only {swapped} transferred maps were found in {TEX3}'
body['afterglow_body'] = 'dan-structure-v3'
for blk in (bpy.data.meshes, bpy.data.images):
    for d in list(blk):
        if d.users == 0: blk.remove(d)
bpy.ops.wm.save_as_mainfile(filepath=str(dst), compress=True, relative_remap=True)
report['output'] = str(dst); report['outputSha256'] = hashlib.file_digest(dst.open('rb'), 'sha256').hexdigest()
(WORK / f'build-{args.source}.json').write_text(json.dumps(report, indent=1))
print('BUILD DONE', json.dumps(report), flush=True)
