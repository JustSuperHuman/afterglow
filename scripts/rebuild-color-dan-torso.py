"""Mr. Color v3, step 1 (Blender 5.2): Dan's torso and shoulder layout under Mr. Color's sculpt.

Mr. Color's Body is Dan's CC4 mesh (same 14,164-vertex topology and UVs) driven by Dan's own skin weights, but its
cage was pulled onto the Tripo sculpt with the arms hanging at 72 degrees. That put arm-weighted vertices on the lats
and a fused web under each arm, which no amount of weight or corrective work could make deform well.

This step returns the arms to Dan's authored A pose (29 degrees), maps Dan's cage onto Mr. Color's longer arms, blends
it with Mr. Color's own layout outside the torso, subdivides it exactly like the Multires, lowers it back into the
arms-down rest with Dan's weights and casts every vertex onto Mr. Color's sculpt there. The offsets are solved in
scripts/fit-color-dan-torso.py.

    blender -b --factory-startup --python-exit-code 1 -P scripts/rebuild-color-dan-torso.py

Writes artifacts/mr-color-dan-rebuild/stage1.npz, arm_pose.json and stage2_cast.npz. Source files are read only.
"""
import bpy, numpy as np, math, json, sys, time
from pathlib import Path
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
SRC = str(ROOT / 'assets/characters/mr-color/model/mrcolor_v2_acc.blend')
DAN = str(ROOT / 'assets/characters/shared/dan-ref/Dan.blend')
OUT = str(ROOT / 'artifacts/mr-color-dan-rebuild')
Path(OUT).mkdir(parents=True, exist_ok=True)



def clean_subdivider(body):
    """Return f(C_world) -> dense world positions, subdividing exactly like Body's Multires but with no displacement."""
    me = body.data.copy(); me.name = 'cage-subdiv'
    ob = bpy.data.objects.new('cage-subdiv', me); bpy.context.scene.collection.objects.link(ob)
    ob.matrix_world = body.matrix_world
    if me.shape_keys: ob.shape_key_clear()
    src = next(m for m in body.modifiers if m.type == 'MULTIRES')
    m = ob.modifiers.new('m', 'MULTIRES')
    for o in bpy.context.view_layer.objects: o.select_set(False)
    ob.select_set(True); bpy.context.view_layer.objects.active = ob
    bpy.ops.object.multires_subdivide(modifier='m', mode='CATMULL_CLARK')
    bpy.ops.object.multires_higher_levels_delete(modifier='m')         # drop inherited displacement
    m.levels = 0
    bpy.ops.object.multires_higher_levels_delete(modifier='m')
    for _ in range(3): bpy.ops.object.multires_subdivide(modifier='m', mode='CATMULL_CLARK')
    m.levels = 3
    m.quality = src.quality; m.uv_smooth = src.uv_smooth; m.boundary_smooth = src.boundary_smooth
    M = np.array(ob.matrix_world); Mi = np.linalg.inv(M)

    def run(C):
        me.vertices.foreach_set('co', ((C - M[:3, 3]) @ Mi[:3, :3].T).ravel()); me.update()
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get(); ev = ob.evaluated_get(dg); dm = ev.to_mesh()
        P = np.empty(len(dm.vertices) * 3); dm.vertices.foreach_get('co', P)
        ev.to_mesh_clear()
        return P.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    return run, ob


# ======================================================================== stage 1
bpy.ops.wm.open_mainfile(filepath=SRC, load_ui=False, use_scripts=False)
scene = bpy.context.scene
arm = bpy.data.objects['DanRig']; body = bpy.data.objects['Body']
arm.animation_data_clear(); arm.data.pose_position = 'POSE'
for pb in arm.pose.bones: pb.matrix_basis = Matrix.Identity(4)
for m in body.modifiers:
    if m.type == 'PARTICLE_SYSTEM': m.show_viewport = m.show_render = False
mr = next(m for m in body.modifiers if m.type == 'MULTIRES'); mr.levels = 3
for k in body.data.shape_keys.key_blocks: k.value = 0.0
# --- Dan
with bpy.data.libraries.load(DAN, link=False) as (src, dst):
    dst.objects = ['Body', 'Armature']
dan = next(o for o in dst.objects if o.type == 'MESH'); darm = next(o for o in dst.objects if o.type == 'ARMATURE')
for o in (dan, darm): scene.collection.objects.link(o)
dan.name = 'DanBody'; darm.name = 'DanArm'
bpy.context.view_layer.update()
Ma = np.array(arm.matrix_world); Md = np.array(darm.matrix_world)
X = Ma @ np.linalg.inv(Md)                     # Dan world -> Mr. Color world


def wco(o, kb=None):
    n = len(o.data.vertices); c = np.empty(n * 3); (kb.data if kb else o.data.vertices).foreach_get('co', c)
    M = np.array(o.matrix_world); return c.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


D = wco(dan, dan.data.shape_keys.key_blocks['Basis']) @ X[:3, :3].T + X[:3, 3]


def bone_w(a, name, M=None):
    b = a.data.bones[name]; Mw = a.matrix_world @ b.matrix_local
    R = np.array(Mw.to_3x3()); R /= np.linalg.norm(R, axis=0, keepdims=True)
    h = np.array(a.matrix_world @ b.head_local); t = np.array(a.matrix_world @ b.tail_local)
    if M is not None:
        h = M[:3, :3] @ h + M[:3, 3]; t = M[:3, :3] @ t + M[:3, 3]
        R = (M[:3, :3] / np.cbrt(np.linalg.det(M[:3, :3]))) @ R
    return h, R, t


rep = {}
Ra = np.array(arm.matrix_world.to_3x3()); Ra /= np.linalg.norm(Ra, axis=0, keepdims=True)
for c in 'LR':
    n = f'CC_Base_{c}_Upperarm'
    hd, Rd, _ = bone_w(darm, n, X); hm, Rm, _ = bone_w(arm, n)
    Rw = Rd @ Rm.T
    pb = arm.pose.bones[n]
    Rl = Ra.T @ Rw @ Ra
    piv = Vector(pb.head)
    pb.matrix = Matrix.Translation(piv) @ Matrix(Rl.tolist()).to_4x4() @ Matrix.Translation(-piv) @ pb.matrix
    bpy.context.view_layer.update()
    ang = math.degrees(math.acos(max(-1, min(1, (np.trace(Rw) - 1) / 2))))
    rep['armRotationDeg_' + c] = ang; rep['shoulderOffsetMm_' + c] = float(1e3 * np.linalg.norm(hd - hm))
print('ARM ROT', rep, flush=True)


def posed_w(name):
    pb = arm.pose.bones[name]; Mw = arm.matrix_world @ pb.matrix
    R = np.array(Mw.to_3x3()); R /= np.linalg.norm(R, axis=0, keepdims=True)
    return np.array(arm.matrix_world @ pb.head), R, np.array(arm.matrix_world @ pb.tail)


names = [g.name for g in body.vertex_groups]
nv = len(body.data.vertices)
W = np.zeros((nv, len(names)), np.float32)
for v in body.data.vertices:
    for g in v.groups: W[v.index, g.group] = g.weight
W /= np.maximum(W.sum(1, keepdims=True), 1e-9)


def seg_map(c, seg):
    if seg == 'upper': a_, b_ = f'CC_Base_{c}_Upperarm', f'CC_Base_{c}_Forearm'
    else: a_, b_ = f'CC_Base_{c}_Forearm', f'CC_Base_{c}_Hand'
    hd, Rd, _ = bone_w(darm, a_, X); ed = bone_w(darm, b_, X)[0]
    hm, Rm, _ = posed_w(a_); em = posed_w(b_)[0]
    s = np.linalg.norm(em - hm) / np.linalg.norm(ed - hd)
    R = Rm @ Rd.T
    ax = (em - hm) / np.linalg.norm(em - hm)
    S = np.eye(3) + (s - 1) * np.outer(ax, ax)
    A = S @ R
    return (lambda P: (P - hd) @ A.T + hm), s


maps = {}
for c in 'LR':
    up, su = seg_map(c, 'upper'); fo, sf = seg_map(c, 'fore')
    rep[f'upperStretch_{c}'] = su; rep[f'foreStretch_{c}'] = sf
    for n in names:
        if not n.startswith(f'CC_Base_{c}_'): continue
        if any(k in n for k in ('Upperarm', 'ElbowShare')): maps[n] = up
        elif any(k in n for k in ('Forearm', 'Hand', 'Thumb', 'Index', 'Mid', 'Ring', 'Pinky')): maps[n] = fo
Dm = np.zeros_like(D)
for j, n in enumerate(names):
    w = W[:, j]
    if not w.any(): continue
    Dm += w[:, None] * (maps[n](D) if n in maps else D)

Mb = np.array(body.matrix_world)


def to_w(me):
    n = len(me.vertices); a = np.empty(n * 3); me.vertices.foreach_get('co', a)
    return a.reshape(-1, 3) @ Mb[:3, :3].T + Mb[:3, 3]


def cage_now():
    mr.show_viewport = False; bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get(); ev = body.evaluated_get(dg); me = ev.to_mesh(); c = to_w(me)
    ev.to_mesh_clear(); mr.show_viewport = True; bpy.context.view_layer.update()
    return c


def dense_now():
    dg = bpy.context.evaluated_depsgraph_get()
    return bpy.data.meshes.new_from_object(body.evaluated_get(dg))


C_posed = cage_now(); dense_posed = dense_now()
for pb in arm.pose.bones: pb.matrix_basis = Matrix.Identity(4)
bpy.context.view_layer.update()
C_rest = cage_now(); dense_rest = dense_now()
Pr = to_w(dense_rest); Pp = to_w(dense_posed)
me = dense_rest
me.calc_loop_triangles(); nt = len(me.loop_triangles)
tv = np.empty(nt * 3, np.int32); me.loop_triangles.foreach_get('vertices', tv)
tl = np.empty(nt * 3, np.int32); me.loop_triangles.foreach_get('loops', tl)
tp = np.empty(nt, np.int32); me.loop_triangles.foreach_get('polygon_index', tp)
pm = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('material_index', pm)
uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[0].data.foreach_get('uv', uv)
lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', lv)
parts = {}
for at in me.attributes:
    if at.name.startswith('part_') or at.name == 'tripo_w':
        a = np.empty(len(me.vertices), np.float32); at.data.foreach_get('value', a); parts[at.name] = a
ded = np.empty(len(me.edges) * 2, np.int32); me.edges.foreach_get('vertices', ded)
DW = np.zeros((len(me.vertices), len(names)), np.float32)
for v in me.vertices:
    for g in v.groups: DW[v.index, g.group] = g.weight
print('DENSE', len(me.vertices), 'weighted rows', int((DW.sum(1) > 0).sum()), flush=True)
ced = np.empty(len(body.data.edges) * 2, np.int32); body.data.edges.foreach_get('vertices', ced)
cpm = np.empty(len(body.data.polygons), np.int32); body.data.polygons.foreach_get('material_index', cpm)
cpl = np.array([len(p.vertices) for p in body.data.polygons], np.int32)
cpv = np.array([i for p in body.data.polygons for i in p.vertices], np.int32)
bones = {}
for b in arm.data.bones:
    h, R, t = bone_w(arm, b.name); bones[b.name] = np.concatenate([h, t, R.ravel()])
arm_pose = {}
for c in 'LR':
    n = f'CC_Base_{c}_Upperarm'
    hd, Rd, _ = bone_w(darm, n, X); hm, Rm, _ = bone_w(arm, n)
    arm_pose[c] = (Rd @ Rm.T).tolist()
for c in 'LR':
    for n in (f'CC_Base_{c}_Upperarm', f'CC_Base_{c}_Forearm', f'CC_Base_{c}_Hand'):
        h, R, t = bone_w(darm, n, X); bones['DAN:' + n] = np.concatenate([h, t, R.ravel()])
np.savez_compressed(OUT + '/stage1.npz', D=D, Dm=Dm, C_rest=C_rest, C_posed=C_posed, W=W, names=np.array(names),
                    ced=ced.reshape(-1, 2), cpm=cpm, cpl=cpl, cpv=cpv, Pr=Pr.astype(np.float32), Pp=Pp.astype(np.float32),
                    tv=tv.reshape(-1, 3), tl=tl.reshape(-1, 3), tp=tp, pm=pm, uv=uv.reshape(-1, 2), lv=lv, ded=ded.reshape(-1, 2),
                    DW=DW, bone_keys=np.array(list(bones)), bone_vals=np.array(list(bones.values())), **parts)
json.dump(arm_pose, open(OUT + '/arm_pose.json', 'w'))
gwt = lambda keys: W[:, [j for j, n in enumerate(names) if any(k in n for k in keys)]].sum(1)
ua = gwt(('Upperarm',)); tor = gwt(('Spine01', 'Spine02', 'Ribs', 'Breast', 'Clavicle'))
for lab, m in (('upperarm', ua > 0.6), ('torso', tor > 0.6)):
    d1 = np.linalg.norm(C_posed - Dm, axis=1)[m]
    rep[f'cage_{lab}_vs_danmapped_mm'] = [float(1e3 * np.median(d1)), float(1e3 * np.quantile(d1, .95))]
json.dump(rep, open(OUT + '/stage1.json', 'w'), indent=1, default=float)
print('STAGE1', json.dumps(rep, default=float), flush=True)


# ======================================================================== stage 2: cast

z = np.load(OUT + '/stage1.npz')
names = list(z['names']); DW = z['DW']
Pr = z['Pr'].astype(np.float64); tv = z['tv']
bk = list(z['bone_keys']); bv = z['bone_vals']; bone = {k: bv[i] for i, k in enumerate(bk)}
arm_pose = json.load(open(OUT + '/arm_pose.json'))
bpy.ops.wm.open_mainfile(filepath=SRC, load_ui=False, use_scripts=False)
body = bpy.data.objects['Body']
sub, _ = clean_subdivider(body)
chk = sub(z['C_rest']); d = np.linalg.norm(chk - Pr, axis=1)
tw = z['tripo_w']
print('ORDER median %.2f mm p99 %.1f mm max %.1f mm | non-sculpt median %.3f mm' % (1e3 * np.median(d), 1e3 * np.quantile(d, .99), 1e3 * d.max(), 1e3 * np.median(d[tw < 0.01])), flush=True)
assert np.median(d[tw < 0.01]) < 0.5e-3 and d.max() < 0.12
# --- cage region: torso, shoulders, upper arms (Dan's layout); fades at the elbow, collar and waist
W = z['W']; Dm = z['Dm']; Cp = z['C_posed']; ced = z['ced']; cpm = z['cpm']; cpl = z['cpl']; cpv = z['cpv']
nc = len(Dm)
cg = lambda pred: W[:, [j for j, n in enumerate(names) if pred(n)]].sum(1)
c_torso = cg(lambda n: any(k in n for k in ('Waist', 'Spine01', 'Spine02', 'Ribs', 'Breast', 'Clavicle')))
c_up = {c: cg(lambda n, c=c: n.startswith(f'CC_Base_{c}_') and ('Upperarm' in n or 'Elbow' in n)) for c in 'LR'}
c_fore = {c: cg(lambda n, c=c: n.startswith(f'CC_Base_{c}_') and any(k in n for k in ('Forearm', 'Hand', 'Thumb', 'Index', 'Mid', 'Ring', 'Pinky'))) for c in 'LR'}
c_n1 = cg(lambda n: n == 'CC_Base_NeckTwist01')
c_n2 = cg(lambda n: n in ('CC_Base_NeckTwist02', 'CC_Base_Head', 'CC_Base_FacialBone', 'CC_Base_JawRoot', 'CC_Base_UpperJaw'))
c_hip = cg(lambda n: n in ('CC_Base_Hip', 'CC_Base_Pelvis') or 'Thigh' in n)
rc = np.clip(c_torso + c_up['L'] + c_up['R'] + 0.6 * c_n1, 0, 1) * (1 - np.clip(1.5 * c_hip, 0, 1)) * (1 - np.clip(2 * c_n2, 0, 1))
shc = {c: bone[f'CC_Base_{c}_Upperarm'][:3] for c in 'LR'}
for c in 'LR':
    h = shc[c]; e = (bone[f'CC_Base_{c}_Forearm'][:3] - h) @ np.array(arm_pose[c]).T + h
    u = (e - h) / np.linalg.norm(e - h); L = np.linalg.norm(e - h)
    t = (Dm - h) @ u / L; f = np.clip((t - 0.55) / 0.30, 0, 1); f = f * f * (3 - 2 * f)
    rc -= np.clip(c_up[c] + c_fore[c], 0, 1) * f * rc
hard0 = np.zeros(nc, bool)
st = np.r_[0, np.cumsum(cpl)[:-1]]
for k, (s0, l) in enumerate(zip(st, cpl)):
    if cpm[k] == 0 or cpm[k] >= 3: hard0[cpv[s0:s0 + l]] = True
rc[hard0] = 0
cdeg = np.maximum(np.bincount(ced.ravel(), minlength=nc), 1).astype(float)
def csmooth(x, it):
    for _ in range(it):
        acc = np.bincount(ced[:, 0], weights=x[ced[:, 1]], minlength=nc) + np.bincount(ced[:, 1], weights=x[ced[:, 0]], minlength=nc)
        x = x + 0.5 * (acc / cdeg - x)
    return x
headv = np.zeros(nc, bool)
for k, (s0, l) in enumerate(zip(st, cpl)):
    if cpm[k] == 0: headv[cpv[s0:s0 + l]] = True
from mathutils.kdtree import KDTree
kd = KDTree(int(headv.sum()))
for j, i in enumerate(np.nonzero(headv)[0]): kd.insert(Cp[i], j)
kd.balance()
dh = np.array([kd.find(Cp[i])[2] for i in range(nc)])
fade = np.clip((dh - 0.005) / 0.07, 0, 1); fade = fade * fade * (3 - 2 * fade)
rc = rc * fade
rc = np.clip(csmooth(np.clip(rc, 0, 1), 3), 0, 1); rc[hard0] = 0
rc = rc * rc * (3 - 2 * rc)
Cb = rc[:, None] * Dm + (1 - rc[:, None]) * Cp
SA = sub(Cb)
r_d = sub(np.stack([rc, np.zeros(nc), np.zeros(nc)], 1))[:, 0]
nv = len(SA)
# ---------------------------------------------------------------- final skin weights (cage), as the runtime will use them
# Only deform bones count. Across the armpit (skin shared by torso and upper-arm bones) the weights are smoothed on the
# cage, so the turn from torso to arm spreads over a few centimetres instead of one edge loop.
rig = bpy.data.objects['DanRig']
deform = [j for j, n in enumerate(names) if n in rig.data.bones]
dnames = [names[j] for j in deform]
Wd = W[:, deform] / np.maximum(W[:, deform].sum(1, keepdims=True), 1e-9)
gc = lambda M, keys: M[:, [i for i, n in enumerate(dnames) if any(k in n for k in keys)]].sum(1)
mixed = np.clip(np.minimum(gc(Wd, ('Upperarm',)), gc(Wd, ('Spine02', 'Ribs', 'Breast', 'Clavicle', 'Spine01'))) * 3, 0, 1)
zone = np.clip(csmooth(mixed, 3) * 1.5, 0, 1); zone[hard0] = 0
cols = [i for i, n in enumerate(dnames) if any(k in n for k in ('Upperarm', 'Clavicle', 'Spine01', 'Spine02', 'Ribs', 'Breast', 'Waist', 'NeckTwist01'))]
Ws = Wd.copy()
sm = np.stack([csmooth(Wd[:, i], 3) for i in cols], 1)
Ws[:, cols] = Wd[:, cols] + zone[:, None] * (np.clip(sm, 0, 1) - Wd[:, cols])
Ws /= np.maximum(Ws.sum(1, keepdims=True), 1e-9)
# The upper arm itself stays rigid: on skin that already belongs mostly to the arm, the remaining torso and clavicle
# share fades out from 15% to 38% of the way to the elbow. Smooth weights where torso meets arm spread the turn
# (less stretch); a rigid arm keeps its round cross section in every pose.
for c in 'LR':
    h = bone[f'CC_Base_{c}_Upperarm'][:3]; e = (bone[f'CC_Base_{c}_Forearm'][:3] - h) @ np.array(arm_pose[c]).T + h
    u = (e - h) / np.linalg.norm(e - h); t = (Cb - h) @ u / np.linalg.norm(e - h)
    armc = [i for i, n in enumerate(dnames) if n.startswith(f'CC_Base_{c}_') and any(k in n for k in ('Upperarm', 'Forearm', 'Elbow', 'Hand'))]
    tor = [i for i, n in enumerate(dnames) if any(k in n for k in ('Spine', 'Clavicle', 'Ribs', 'Breast', 'Neck', 'Waist'))]
    share = Ws[:, armc].sum(1)
    f = np.clip((t - 0.15) / 0.23, 0, 1); f = f * f * (3 - 2 * f) * (share > 0.5)
    moved = Ws[:, tor].sum(1) * f
    Ws[:, tor] *= (1 - f)[:, None]
    Ws[:, armc] += moved[:, None] * Ws[:, armc] / np.maximum(share, 1e-9)[:, None]
# dual-quaternion region: shoulder girdle, not elbows / hands / head
dq_c = np.clip(gc(Ws, ('Clavicle', 'Upperarm', 'Spine02', 'RibsTwist', 'Breast')) * 1.5, 0, 1) * (1 - np.clip(gc(Ws, ('Forearm', 'Hand', 'Head', 'Elbow')) * 2, 0, 1))
dq_c = np.clip(csmooth(dq_c, 4), 0, 1)
# dense versions through the same subdivision (linear in vertex data)
DWd = DW[:, deform] / np.maximum(DW[:, deform].sum(1, keepdims=True), 1e-9)
dW = Ws - Wd
chg = [i for i in range(len(dnames)) if np.abs(dW[:, i]).max() > 1e-7]
DWs = DWd.copy()
for k in range(0, len(chg), 3):
    cc = chg[k:k + 3]; blk = np.zeros((nc, 3)); blk[:, :len(cc)] = dW[:, cc]
    DWs[:, cc] += sub(blk)[:, :len(cc)]
DWs = np.clip(DWs, 0, None); DWs /= np.maximum(DWs.sum(1, keepdims=True), 1e-9)
dq_d = np.clip(sub(np.stack([dq_c, np.zeros(nc), np.zeros(nc)], 1))[:, 0], 0, 1)
print('WEIGHTS smoothed on %d cage verts; dual-quaternion region %d cage verts' % (int((zone > 0.05).sum()), int((dq_c > 0.01).sum())), flush=True)
gd = lambda keys: DWs[:, [i for i, n in enumerate(dnames) if any(k in n for k in keys)]].sum(1)
chain = {c: gd([f'CC_Base_{c}_' + k for k in ('Upperarm', 'Forearm', 'Elbow', 'Hand', 'Thumb', 'Index', 'Mid', 'Ring', 'Pinky')]) for c in 'LR'}
sh = {c: bone[f'CC_Base_{c}_Upperarm'][:3] for c in 'LR'}


def quat_of(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z_ = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z_]); return q / np.linalg.norm(q)


def qmul(a, b):
    return np.stack([a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1),
                     *(a[..., 0:1] * b[..., 1:] + b[..., 0:1] * a[..., 1:] + np.cross(a[..., 1:], b[..., 1:])).T], -1)


def qmat(q):
    w, x, y, z_ = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([np.stack([1 - 2 * (y * y + z_ * z_), 2 * (x * y - w * z_), 2 * (x * z_ + w * y)], -1),
                     np.stack([2 * (x * y + w * z_), 1 - 2 * (x * x + z_ * z_), 2 * (y * z_ - w * x)], -1),
                     np.stack([2 * (x * z_ - w * y), 2 * (y * z_ + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


# lower the A pose into the arms-down rest exactly like the runtime skins: linear blend, with dual quaternions
# blended in over the shoulder girdle
Sdown = SA.copy(); Lin = np.repeat(np.eye(3)[None], nv, 0)
for c in 'LR':
    Ri = np.array(arm_pose[c]).T; h = sh[c]; a = chain[c]
    lbs = SA + a[:, None] * ((SA - h) @ Ri.T + h - SA)
    L_l = np.eye(3)[None] + a[:, None, None] * (Ri - np.eye(3))[None]
    qr = quat_of(Ri); qr = qr if qr[0] >= 0 else -qr
    t = h - Ri @ h; qd = 0.5 * qmul(np.r_[0, t][None], qr[None])[0]
    br = (1 - a)[:, None] * np.array([1, 0, 0, 0.0])[None] + a[:, None] * qr[None]; bd = a[:, None] * qd[None]
    nr = np.linalg.norm(br, axis=1, keepdims=True); br /= nr; bd /= nr
    Rq = qmat(br); tq = 2 * qmul(bd, br * np.array([1, -1, -1, -1.0]))[:, 1:]
    dqs = np.einsum('nij,nj->ni', Rq, SA) + tq
    m = dq_d[:, None]
    Sdown += (lbs + m * (dqs - lbs)) - SA
    Lin += (L_l + dq_d[:, None, None] * (Rq - L_l)) - np.eye(3)[None]
U, s_, Vt = np.linalg.svd(Lin); Rrot = U @ Vt


def vnormals(P):
    n = np.cross(P[tv[:, 1]] - P[tv[:, 0]], P[tv[:, 2]] - P[tv[:, 0]])
    N = np.zeros_like(P)
    for k in range(3):
        for a in range(3): N[:, a] += np.bincount(tv[:, k], weights=n[:, a], minlength=len(P))
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-20)


Ndown_sharp = vnormals(Sdown); NA = vnormals(SA); NPr = vnormals(Pr)
# ray directions from a smoothed copy: small features (nipple, folds) must not fan the rays out
de = z['ded']; degv = np.maximum(np.bincount(de.ravel(), minlength=nv), 1).astype(float)
Ssm = Sdown.copy()
for it in range(40):
    acc = np.zeros_like(Ssm)
    for a in range(3):
        acc[:, a] = np.bincount(de[:, 0], weights=Ssm[de[:, 1], a], minlength=nv) + np.bincount(de[:, 1], weights=Ssm[de[:, 0], a], minlength=nv)
    Ssm += 0.5 * (acc / degv[:, None] - Ssm)
Ndown = vnormals(Ssm)
Ndown = np.where((np.einsum('ij,ij->i', Ndown, Ndown_sharp) > 0.2)[:, None], Ndown, Ndown_sharp)
sel = np.nonzero(r_d > 0.0005)[0]
t0 = time.time()
bvh = BVHTree.FromPolygons(Pr.tolist(), tv.tolist(), all_triangles=True)
print('BVH %.1fs' % (time.time() - t0), flush=True)
MAXD = 0.08
hits = np.full((nv, 2, 5), np.nan)                     # per direction: dist, nrm.dot, tri, (unused)
loc_out = np.full((nv, 2, 3), np.nan)
for i in sel:
    p = Vector(Sdown[i]); n = Vector(Ndown[i])
    for k, sgn in enumerate((1, -1)):
        loc, nrm, idx, dist = bvh.ray_cast(p, n * sgn, MAXD)
        if loc is not None:
            hits[i, k, 0] = dist; hits[i, k, 1] = nrm.dot(n); hits[i, k, 2] = idx
            loc_out[i, k] = loc
print('CAST %d verts %.1fs' % (len(sel), time.time() - t0), flush=True)
# nearest point too (fallback / diagnostics)
near = np.full((nv, 3), np.nan); near_d = np.full(nv, np.nan)
for i in sel:
    loc, nrm, idx, dist = bvh.find_nearest(Vector(Sdown[i]), MAXD)
    if loc is not None: near[i] = loc; near_d[i] = dist
np.savez_compressed(OUT + '/stage2_cast.npz', Ws=Ws, dnames=np.array(dnames), dq_c=dq_c, dq_d=dq_d, DWs=DWs.astype(np.float32), rc=rc, Cb=Cb, r_d=r_d, SA=SA, Sdown=Sdown, Rrot=Rrot, Ndown=Ndown, NA=NA, hits=hits, loc=loc_out, near=near, near_d=near_d, sel=sel, NPr=NPr)
print('CAST DONE %.1fs' % (time.time() - t0), flush=True)
