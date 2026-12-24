"""Export the latest Color models for the native/Three.js dance library.

Blender 5.2: --background --factory-startup --disable-autoexec
  --python-exit-code 1 --python scripts/prepare-color-dancers.py --
  --source-root F:/Color-Models

Source Blender files are read-only. Resolved meshes, portable PBR textures and a
T-pose dance skeleton are written only to assets/public/models. The authored
42 necklace joints and pendant remain separate rigid skin influences.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from color_facial_shapes import bake_shapes, install_shapes, prepare_ms_face

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--source-root', type=Path, default=ROOT / 'assets/characters')
parser.add_argument('--character', choices=['mr-color', 'ms-color'])
parser.add_argument('--repair-underarms', action=argparse.BooleanOptionalAction, default=False)
parser.add_argument('--output-dir', type=Path)
parser.add_argument('--mr-color-blend', default='mr-color/model/mrcolor_v3_acc.blend')
parser.add_argument('--rebuild-dir', type=Path, default=ROOT / 'artifacts/mr-color-dan-rebuild')
parser.add_argument('--shoulders', type=Path, help='artifacts/color-shoulders: use <character>/rebuild.npz from scripts/rebuild-color-shoulders.py')
parser.add_argument('--source-blend', type=Path, help='source model for --character, instead of the default under --source-root')
args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
OUTPUT = args.output_dir or ROOT / 'assets/public/models'
WORK = ROOT / 'artifacts/color-dancers'
OUTPUT.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)

MAPPING = {'CC_Base_Hip': 'Hips',
           'CC_Base_Waist': 'Spine', 'CC_Base_Spine01': 'Spine1',
           'CC_Base_Spine02': 'Spine2', 'CC_Base_NeckTwist01': 'Neck',
           'CC_Base_Head': 'Head'}
for side, cc in [('Left', 'L'), ('Right', 'R')]:
    for old, new in [('Clavicle', 'Shoulder'), ('Upperarm', 'Arm'),
                     ('Forearm', 'ForeArm'), ('Hand', 'Hand'), ('Thigh', 'UpLeg'),
                     ('Calf', 'Leg'), ('Foot', 'Foot'), ('ToeBase', 'ToeBase')]:
        MAPPING[f'CC_Base_{cc}_{old}'] = side + new
    for old, new in [('Thumb', 'Thumb'), ('Index', 'Index'), ('Mid', 'Middle'),
                     ('Ring', 'Ring'), ('Pinky', 'Pinky')]:
        for i in range(1, 4):
            MAPPING[f'CC_Base_{cc}_{old}{i}'] = f'{side}Hand{new}{i}'
    # Preserve the authored elbow/knee share joints and limb twist skinning.
    # The native pose correction drives these between their adjacent joints.


def pixels(image):
    w, h = image.size
    data = np.empty(w * h * 4, dtype=np.float32)
    image.pixels.foreach_get(data)
    return data.reshape(h, w, 4)


def image_from(name, data):
    h, w, _ = data.shape
    image = bpy.data.images.new(name, width=w, height=h, alpha=True)
    image.pixels.foreach_set(np.ascontiguousarray(data).ravel())
    image.filepath_raw = str(WORK / (name + '.png'))
    image.file_format = 'PNG'
    image.save()
    # Reload so the exporter embeds the actual sRGB PNG bytes.
    return bpy.data.images.load(image.filepath_raw, check_existing=False)


def portable_material(name, color=(1, 1, 1, 1), rough=.55, metal=0):
    mat = bpy.data.materials.new('Dance ' + name)
    mat.use_nodes = True
    mat['afterglow_pbr'] = True
    shader = mat.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value = color
    shader.inputs['Roughness'].default_value = rough
    shader.inputs['Metallic'].default_value = metal
    return mat, shader


def texture(mat, shader, image, slot='Base Color', normal=False):
    node = mat.node_tree.nodes.new('ShaderNodeTexImage')
    node.image = image
    if slot != 'Base Color':
        image.colorspace_settings.name = 'Non-Color'
    output = node.outputs['Color']
    if normal:
        convert = mat.node_tree.nodes.new('ShaderNodeNormalMap')
        convert.inputs['Strength'].default_value = .65
        mat.node_tree.links.new(output, convert.inputs['Color'])
        output = convert.outputs['Normal']
    mat.node_tree.links.new(output, shader.inputs[slot])
    return node


def alpha_texture(mat, shader, node, image=None):
    if image:
        node = texture(mat, shader, image, 'Alpha')
        channel = node.outputs['Color']
    else:
        channel = node.outputs['Alpha']
    cutoff = mat.node_tree.nodes.new('ShaderNodeMath')
    cutoff.operation = 'GREATER_THAN'
    cutoff.inputs[1].default_value = .35
    mat.node_tree.links.new(channel, cutoff.inputs[0])
    mat.node_tree.links.new(cutoff.outputs[0], shader.inputs['Alpha'])
    mat.surface_render_method = 'DITHERED'


def bake_color(obj, mat, label):
    """Resolve the headband's wordmark and its two UV maps without lighting."""
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 1
    scene.cycles.device = 'CPU'
    shader = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    output = next(n for n in mat.node_tree.nodes if n.type == 'OUTPUT_MATERIAL')
    original = output.inputs['Surface'].links[0].from_socket
    emission = mat.node_tree.nodes.new('ShaderNodeEmission')
    color = shader.inputs['Base Color']
    if color.is_linked:
        mat.node_tree.links.new(color.links[0].from_socket, emission.inputs['Color'])
    else:
        emission.inputs['Color'].default_value = color.default_value
    mat.node_tree.links.new(emission.outputs[0], output.inputs['Surface'])
    image = bpy.data.images.new(label, width=2048, height=1024, alpha=False)
    target = mat.node_tree.nodes.new('ShaderNodeTexImage')
    target.image = image
    mat.node_tree.nodes.active = target
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.bake(type='EMIT', margin=8, use_clear=True)
    image.filepath_raw = str(WORK / (label + '.png'))
    image.file_format = 'PNG'
    image.save()
    mat.node_tree.links.new(original, output.inputs['Surface'])
    mat.node_tree.nodes.remove(emission)
    mat.node_tree.nodes.remove(target)
    return bpy.data.images.load(image.filepath_raw, check_existing=False)


def materials(meshes, kind):
    cache = {}
    for obj in meshes:
        for index, old in enumerate(list(obj.data.materials)):
            if not old:
                continue
            if old.name in cache:
                obj.data.materials[index] = cache[old.name]
                continue
            images = [n.image for n in old.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image] if old.use_nodes else []
            if args.shoulders:                                             # skin maps repaired for the rebuilt shoulders replace the source's
                repaired = args.shoulders / kind / 'tex'
                images = [bpy.data.images.load(str(repaired / i.name), check_existing=True) if (repaired / i.name).is_file() else i for i in images]
            shader = next((n for n in old.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None) if old.use_nodes else None
            color = tuple(shader.inputs['Base Color'].default_value) if shader else (.07, .035, .015, 1)
            rough = shader.inputs['Roughness'].default_value if shader else .65
            metal = shader.inputs['Metallic'].default_value if shader else 0
            mat, bs = portable_material(old.name, color, rough, metal)
            base = next((i for i in images if '_base' in i.name.lower()), None)
            if base:
                tattoo = next((i for i in images if '_tattoo' in i.name), None)
                if tattoo:
                    data = pixels(base)
                    ink = pixels(tattoo)
                    assert ink.shape == data.shape, (base.name, tattoo.name)
                    data[:, :, :3] *= ink[:, :, :3]
                    base = image_from(kind + '-' + old.name.replace(' ', '-') + '-ink', data)
                texture(mat, bs, base)
                nrm = next((i for i in images if '_nrm' in i.name), None)
                roughness = next((i for i in images if '_rough' in i.name), None)
                if nrm:
                    texture(mat, bs, nrm, 'Normal', True)
                if roughness:
                    texture(mat, bs, roughness, 'Roughness')
            elif old.name == 'MrColor headband':
                texture(mat, bs, bake_color(obj, old, kind + '-headband'))
            elif old.name in ['MsColor head', 'MsColor eyelid skin']:
                base = next(i for i in images if i.name == 'color.png')
                node = texture(mat, bs, base)
                if old.name == 'MsColor head':
                    alpha = next(i for i in images if i.name == 'alpha.png')
                    alpha_texture(mat, bs, node, alpha)
                roughness = next((i for i in images if i.name == 'rough.png'), None)
                if roughness:
                    texture(mat, bs, roughness, 'Roughness')
            elif 'hair card' in old.name or 'hair cap' in old.name:
                base = next(i for i in images if 'Diffuse' in i.name)
                node = texture(mat, bs, base)
                bs.inputs['Base Color'].default_value = (.18, .10, .055, 1)
                alpha_texture(mat, bs, node, next(i for i in images if 'Opacity' in i.name))
                mat['afterglow_surface'] = 'hair'
                bs.inputs['Roughness'].default_value = .7
            elif 'Cornea' in old.name:
                bs.inputs['Base Color'].default_value = (1, 1, 1, 1)
                bs.inputs['Alpha'].default_value = .04
                bs.inputs['Roughness'].default_value = .08
                mat.surface_render_method = 'DITHERED'
                mat['afterglow_surface'] = 'eye-shell'
            elif images:
                opacity = next((i for i in images if 'Opacity' in i.name or 'lash_' in i.name), None)
                diffuse = next((i for i in images if 'Diffuse' in i.name or i.name == 'eye.png'), None)
                node = texture(mat, bs, diffuse) if diffuse else None
                if opacity:
                    bs.inputs['Base Color'].default_value = (.025, .012, .006, 1)
                    alpha_texture(mat, bs, node, opacity)
                if 'eye' in old.name.lower():
                    bs.inputs['Roughness'].default_value = .23
            mat.use_backface_culling = False
            cache[old.name] = mat
            obj.data.materials[index] = mat


def repair_underarms(meshes, rig):
    """Fold the fused axilla skin onto the torso/upper-arm envelope.

    Keep the closed authored topology, UVs and exterior muscle shapes. Only skin
    crossing the empty space below a raised arm moves; a smooth union provides
    a rounded axilla instead of the Tripo sculpt's broad triangular web.
    """
    target=next(o for o in meshes if o.name=='Body')
    world=np.array(target.matrix_world)
    current=np.empty(len(target.data.vertices)*3);target.data.vertices.foreach_get('co',current)
    current=current.reshape(-1,3)@world[:3,:3].T+world[:3,3]
    updated=current.copy()
    moved=np.zeros(len(current))
    count=0
    def smooth(a,b,x):
        t=np.clip((x-a)/(b-a),0,1);return t*t*(3-2*t)
    for side,sign in [('Left',1),('Right',-1)]:
        sh=np.array(rig.matrix_world@rig.data.bones[side+'Arm'].head_local)
        elbow=np.array(rig.matrix_world@rig.data.bones[side+'ForeArm'].head_local)
        sx=sh[0]*sign;sz=sh[2]
        x=current[:,0]*sign;z=current[:,2]
        body_band=(z>sz-.28)&(z<sz-.23)&(x<sx+.05)&(x>sx-.1)
        torso=min(sx-.015,float(np.quantile(x[body_band],.9))) if body_band.any() else sx-.025
        arm_band=(x>sx+.13)&(x<sx+.20)&(np.abs(z-sz)<.11)
        radius=float(np.quantile(np.abs(z[arm_band]-sz),.85)) if arm_band.any() else .06
        radius=np.clip(radius,.045,.080)
        floor=sz-radius
        selected=(x>torso)&(x<sx+.28)&(z>sz-.34)&(z<floor)&(np.abs(current[:,1]-sh[1])<.20)
        dx=x-torso;dz=floor-z
        k=.025
        h=np.clip(.5+.5*(dz-dx)/k,0,1)
        distance=dz*(1-h)+dx*h-k*h*(1-h)
        gx=h;gz=1-h
        correction=np.maximum(0,distance)/np.maximum(.001,gx*gx+gz*gz)
        correction=np.minimum(correction,.12)
        feather=(1-smooth(sx+.15,sx+.28,x))*smooth(sz-.34,sz-.20,z)
        correction*=feather
        updated[selected,0]-=sign*correction[selected]*gx[selected]
        updated[selected,2]+=correction[selected]*gz[selected]
        moved[selected]=np.maximum(moved[selected],smooth(0,.008,correction[selected])*feather[selected])
        count+=int(np.count_nonzero(selected&(correction>.001)))
    edges=np.empty(len(target.data.edges)*2,dtype=np.int32)
    target.data.edges.foreach_get('vertices',edges);edges=edges.reshape(-1,2)
    degree=np.maximum(1,np.bincount(edges.ravel(),minlength=len(current)))
    for _ in range(8):
        average=np.stack([(np.bincount(edges[:,0],updated[edges[:,1],axis],minlength=len(current))+
                           np.bincount(edges[:,1],updated[edges[:,0],axis],minlength=len(current)))/degree for axis in range(3)],axis=1)
        updated+=(average-updated)*(.4*moved[:,None])
    inverse=np.linalg.inv(world)
    target.data.vertices.foreach_set('co',np.ascontiguousarray((updated-world[:3,3])@inverse[:3,:3].T).ravel())
    target.data.update()
    if target.data.has_custom_normals:
        target.data.normals_split_custom_set([(0,0,0)]*len(target.data.loops))
    report={'vertices':count,'maxDisplacementMm':float(np.max(np.linalg.norm(updated-current,axis=1))*1000)}
    print('UNDERARM_ENVELOPE',json.dumps(report),flush=True)
    return report


# ---------------------------------------------------------------- Mr. Color v3: Dan-structured shoulders
# The v3 source rests in Dan's A pose with Dan's layout on the torso and shoulders. The runtime skins the shoulder
# girdle with dual quaternions (vertex attribute _DQS) and drives two correctives per side from the upper arm's
# elevation relative to the chest: the authored A-pose rest and the original arms-down sculpt. Both are baked here
# against an exact model of the runtime skinning, so the runtime reproduces each sculpt at its key.
def quat_of(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z]); q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def qmul(a, b):
    return np.stack([a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1),
                     *(a[..., 0:1] * b[..., 1:] + b[..., 0:1] * a[..., 1:] + np.cross(a[..., 1:], b[..., 1:])).T], -1)


def qmat(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def swing_arm(P, a, R, h, dq):
    """Runtime skinning when one arm chain (weight a) turns by R about the shoulder h: linear blend, with dual
    quaternions mixed in by dq. Returns positions and each vertex's linear map."""
    lbs = P + a[:, None] * ((P - h) @ R.T + h - P)
    lin_l = np.eye(3)[None] + a[:, None, None] * (R - np.eye(3))[None]
    qr = quat_of(R); qd = 0.5 * qmul(np.r_[0, h - R @ h][None], qr[None])[0]
    br = (1 - a)[:, None] * np.array([1, 0, 0, 0.0])[None] + a[:, None] * qr[None]; bd = a[:, None] * qd[None]
    nr = np.linalg.norm(br, axis=1, keepdims=True); br /= nr; bd /= nr
    Rq = qmat(br); tq = 2 * qmul(bd, br * np.array([1, -1, -1, -1.0]))[:, 1:]
    dqs = np.einsum('nij,nj->ni', Rq, P) + tq
    return lbs + dq[:, None] * (dqs - lbs), lin_l + dq[:, None, None] * (Rq - lin_l)


def mesh_smooth(mesh, x, it):
    e = np.empty(len(mesh.edges) * 2, np.int64); mesh.edges.foreach_get('vertices', e); e = e.reshape(-1, 2)
    deg = np.maximum(np.bincount(e.ravel(), minlength=len(mesh.vertices)), 1)
    for _ in range(it):
        acc = np.bincount(e[:, 0], weights=x[e[:, 1]], minlength=len(x)) + np.bincount(e[:, 1], weights=x[e[:, 0]], minlength=len(x))
        x = x + .5 * (acc / deg - x)
    return x


def world_points(obj, mesh=None):
    mesh = mesh or obj.data
    co = np.empty(len(mesh.vertices) * 3); mesh.vertices.foreach_get('co', co)
    M = np.array(obj.matrix_world); return co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


def arms_down_target(body):
    """The original arms-down sculpt on v3's layout, at the dance export's Multires level."""
    z = np.load(args.rebuild_dir / 'stage2_cast.npz'); s2 = np.load(args.rebuild_dir / 'stage2.npz')
    st1 = np.load(args.rebuild_dir / 'stage1.npz')
    arm_pose = json.loads((args.rebuild_dir / 'arm_pose.json').read_text())
    bone = {str(k): st1['bone_vals'][i] for i, k in enumerate(st1['bone_keys'])}
    dn = [str(n) for n in z['dnames']]; Ws = z['Ws']; Cb = z['Cb']; dq = z['dq_c']
    Cd = Cb.copy()
    for c in 'LR':
        a = Ws[:, [i for i, n in enumerate(dn) if n.startswith(f'CC_Base_{c}_') and any(k in n for k in ('Upperarm', 'Forearm', 'Elbow', 'Hand', 'Thumb', 'Index', 'Mid', 'Ring', 'Pinky'))]].sum(1)
        pos, _ = swing_arm(Cb, a, np.array(arm_pose[c]).T, bone[f'CC_Base_{c}_Upperarm'][:3].astype(np.float64), dq)
        Cd += pos - Cb
    dup = body.copy(); dup.data = body.data.copy(); bpy.context.scene.collection.objects.link(dup)
    if dup.data.shape_keys: dup.shape_key_clear()
    for m in list(dup.modifiers):
        if m.type != 'MULTIRES': dup.modifiers.remove(m)
    M = np.array(dup.matrix_world); Mi = np.linalg.inv(M)
    dup.data.vertices.foreach_set('co', ((Cd - M[:3, 3]) @ Mi[:3, :3].T).ravel()); dup.data.update()
    mr = next(m for m in dup.modifiers if m.type == 'MULTIRES'); mr.levels = 3
    bpy.context.view_layer.update()
    dense = bpy.data.meshes.new_from_object(dup.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    T = s2['Tdown'].astype(np.float64); assert len(dense.vertices) == len(T)
    dense.vertices.foreach_set('co', ((T - M[:3, 3]) @ Mi[:3, :3].T).ravel()); dense.update()
    tgt = bpy.data.objects.new('Tdown target', dense); bpy.context.scene.collection.objects.link(tgt); tgt.matrix_world = dup.matrix_world.copy()
    bpy.ops.object.select_all(action='DESELECT'); tgt.select_set(True); dup.select_set(True); bpy.context.view_layer.objects.active = dup
    assert 'FINISHED' in bpy.ops.object.multires_reshape(modifier=mr.name)
    mr.levels = min(2, mr.total_levels); bpy.context.view_layer.update()
    ev = bpy.data.meshes.new_from_object(dup.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    out = world_points(dup, ev)
    for o in (tgt, dup): bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.meshes.remove(ev); bpy.data.meshes.remove(dense)
    print('ARMS_DOWN_TARGET', len(out), flush=True)
    return out, arm_pose


def arm_correctives(body, rig, rest_a, down, dq, turn_to_t, arm_pose):
    """Bind-space shapes that make the runtime reproduce the A-pose rest and the arms-down sculpt."""
    P = world_points(body); nv = len(P)
    names = [g.name for g in body.vertex_groups]; W = np.zeros((nv, len(names)))
    for v in body.data.vertices:
        for g in v.groups: W[v.index, g.group] = g.weight
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    cols = lambda pred: [i for i, n in enumerate(names) if pred(n)]
    girdle = W[:, cols(lambda n: n in ('Spine1', 'Spine2', 'Neck', 'LeftShoulder', 'RightShoulder', 'LeftArm', 'RightArm') or any(k in n for k in ('UpperarmTwist', 'RibsTwist', 'Breast')))].sum(1)
    away = W[:, cols(lambda n: any(k in n for k in ('ForeArm', 'Forearm', 'Hand', 'Elbow', 'UpLeg', 'Leg', 'Foot', 'Toe', 'Head', 'Facial', 'Jaw', 'Eye', 'Teeth', 'Tongue')))].sum(1)
    region = np.clip(1.6 * girdle, 0, 1) * (1 - np.clip(2.5 * away, 0, 1))
    region = np.clip(mesh_smooth(body.data, region, 12), 0, 1); region = region * region * (3 - 2 * region)
    Mr = np.array(rig.matrix_world)
    head = lambda n: Mr[:3, :3] @ np.array(rig.data.bones[n].head_local) + Mr[:3, 3]
    up = head('Neck') - head('Spine1'); up /= np.linalg.norm(up)
    shapes, keys, turned = {}, {}, {}
    for side, c, sign in (('Left', 'L', 1), ('Right', 'R', -1)):
        chain = {side + 'Arm'} | {b.name for b in rig.data.bones[side + 'Arm'].children_recursive}
        a = W[:, cols(lambda n: n in chain)].sum(1)
        h = head(side + 'Arm'); d0 = head(side + 'ForeArm') - h; d0 /= np.linalg.norm(d0)
        x = P[:, 0] * sign; half = np.clip((x + .015) / .03, 0, 1); half = half * half * (3 - 2 * half)
        R_a = turn_to_t[side].T                                   # T bind -> authored A pose
        R_d = np.array(arm_pose[c]).T @ R_a                       # ... -> original arms-down rest
        keys[side.lower()] = []
        for label, R, target in (('A', R_a, rest_a), ('Down', R_d, down)):
            S, lin = swing_arm(P, a, R, h, dq)
            delta = np.linalg.solve(lin, (target - S)[..., None])[..., 0] * (region * half)[:, None]
            shapes[f'ArmPose{side}{label}'] = delta
            dk = R @ d0
            elev = math.degrees(math.asin(np.clip(dk @ up, -1, 1)) - math.asin(np.clip(d0 @ up, -1, 1)))
            keys[side.lower()].append({'shape': f'ArmPose{side}{label}', 'elevation': round(elev, 3)})
            print('CORRECTIVE', f'ArmPose{side}{label}', 'elevation %.1f deg, max %.1f mm, verts %d' % (elev, 1e3 * np.linalg.norm(delta, axis=1).max(), int((np.linalg.norm(delta, axis=1) > 1e-4).sum())), flush=True)
    return shapes, keys


# ---------------------------------------------------------------- rebuilt shoulders (scripts/rebuild-color-shoulders.py)
# The rebuild supplies the Body's T-pose bind (same vertices as the resolved sculpt), its skin weights, the
# dual-quaternion share per vertex and the rotation that swings each arm from the sculpt's rest to the T pose. Here the
# rig is rested in that T pose, and one corrective per arm is baked against the runtime skin so the hanging arm lands
# on the original sculpt. The rebuild's raised-arm correctives are installed beside it, and the necklace is carried
# with the skin wherever the rebuild reshaped the sculpt under it.
def apply_rebuilt_bind(obj, rb):
    co = world_points(obj); assert len(co) == len(rb['sculpt']), (len(co), len(rb['sculpt']))
    drift = float(np.abs(co - rb['sculpt'])[rb['domain']].max())
    assert drift < 2e-4, f'the source no longer matches the rebuild ({drift * 1e3:.3f} mm): run the rebuild again'
    M = np.array(obj.matrix_world); Mi = np.linalg.inv(M)
    new = co + (rb['bind'] - rb['sculpt'])
    obj.data.vertices.foreach_set('co', ((new - M[:3, 3]) @ Mi[:3, :3].T).ravel()); obj.data.update()
    names = [str(n) for n in rb['bone_names']]; idx = rb['idx']; w = rb['w']
    obj.vertex_groups.clear()
    for j in np.unique(idx[w > 1e-6]):
        group = obj.vertex_groups.new(name=names[int(j)])
        rows, cols = np.nonzero((idx == j) & (w > 1e-6)); values = np.round(w[rows, cols], 4)
        for weight in np.unique(values):                                   # vertices sharing a weight go in one call
            group.add(rows[values == weight].tolist(), float(weight), 'REPLACE')
    print('REBUILT_BIND', obj.name, 'moved %d vertices, source drift %.4f mm' % (int((np.linalg.norm(new - co, axis=1) > 1e-5).sum()), drift * 1e3), flush=True)
    return co


def rest_arms_in_t(rig, rb):
    Mr = np.array(rig.matrix_world); Mi = np.linalg.inv(Mr)
    bpy.ops.object.select_all(action='DESELECT'); rig.select_set(True); bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='POSE')
    for side, c in (('Left', 'L'), ('Right', 'R')):
        bone = rig.pose.bones[side + 'Arm']; R = rb['turn_' + c]
        h = Mr[:3, :3] @ np.array(bone.head) + Mr[:3, 3]; T = np.eye(4); T[:3, :3] = R; T[:3, 3] = h - R @ h
        bone.matrix = Matrix(Mi @ T @ Mr) @ bone.matrix
        bpy.context.view_layer.update()
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode='OBJECT')


def shoulder_correctives(body, rig, sculpt, rb):
    P = world_points(body); nv = len(P)
    names = [g.name for g in body.vertex_groups]; W = np.zeros((nv, len(names)))
    for v in body.data.vertices:
        for g in v.groups: W[v.index, g.group] = g.weight
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    cols = lambda pred: [i for i, n in enumerate(names) if pred(n)]
    away = W[:, cols(lambda n: any(k in n for k in ('ForeArm', 'Forearm', 'Hand', 'Elbow')))].sum(1)
    region = rb['domain'].astype(float) * (1 - np.clip(2.5 * away, 0, 1)); reach = {}
    Mr = np.array(rig.matrix_world)
    head = lambda n: Mr[:3, :3] @ np.array(rig.data.bones[n].head_local) + Mr[:3, 3]
    up = head('Neck') - head('Spine1'); up /= np.linalg.norm(up)
    shapes, keys, turned = {}, {}, {}
    for side, c, sign in (('Left', 'L', 1), ('Right', 'R', -1)):
        chain = {side + 'Arm'} | {b.name for b in rig.data.bones[side + 'Arm'].children_recursive}
        a = W[:, cols(lambda n: n in chain)].sum(1)
        h = head(side + 'Arm'); d0 = head(side + 'ForeArm') - h; d0 /= np.linalg.norm(d0)
        R = rb['turn_' + c].T                                              # T bind -> the sculpt's hanging arm
        # The rebuild solved this offset against the runtime skin with its helper joints. (The hanging arm is also
        # turned about its own axis from the bind, which the twist joints share out along the arm; a rigid swing of
        # the whole arm, as swing_arm models it, would no longer land on the sculpt.)
        delta = rb['down'].astype(np.float64) * (region * (P[:, 0] * sign > 0))[:, None]
        elev = math.degrees(math.asin(np.clip((R @ d0) @ up, -1, 1)) - math.asin(np.clip(d0 @ up, -1, 1)))
        shapes[f'ArmPose{side}Down'] = delta; keys[side.lower()] = [{'shape': f'ArmPose{side}Down', 'elevation': round(elev, 3)}]
        if 'down_normal' in rb: turned[f'ArmPose{side}Down'] = rb['down_normal'].astype(np.float64) * (region * (P[:, 0] * sign > 0))[:, None]
        size = np.linalg.norm(delta, axis=1)
        print('CORRECTIVE', f'ArmPose{side}Down', 'elevation %.1f deg, most %.1f mm, %d vertices' % (elev, 1e3 * size.max(), int((size > 1e-4).sum())), flush=True)
        # Raised arms: the rebuild solved these offsets against the runtime skin on this same bind.
        for i, name in enumerate(rb.get('raised_names', [])):
            delta = rb['raised'][i].astype(np.float64) * (P[:, 0] * sign > 0)[:, None]; size = np.linalg.norm(delta, axis=1); used = size > 1e-5
            # The export straightens the forearm after the rebuild, which shifts skin near the elbow by millimetres; an
            # offset does not depend on where its vertex rests, so only a bind that left the rebuild altogether is an error.
            drift = float(np.abs(P - rb['bind'])[size > 1e-3].max()) if (size > 1e-3).any() else 0.0
            assert drift < 5e-3, f'the exported bind left the rebuild under {name} ({drift * 1e3:.3f} mm)'
            shapes[f'ArmPose{side}{name}'] = delta; keys[side.lower()].append({'shape': f'ArmPose{side}{name}', 'elevation': round(float(rb['raised_elev'][i]), 3)})
            if 'raised_normal' in rb: turned[f'ArmPose{side}{name}'] = rb['raised_normal'][i].astype(np.float64) * (P[:, 0] * sign > 0)[:, None]
            print('CORRECTIVE', f'ArmPose{side}{name}', 'elevation %.1f deg, most %.1f mm, %d vertices, bind drift %.4f mm' % (rb['raised_elev'][i], 1e3 * size.max(), int(used.sum()), 1e3 * drift), flush=True)
        # Forward reach: the same kind of offsets, keyed by the arm's azimuth round to the front of the chest.
        for i, name in enumerate(rb.get('reach_names', [])):
            delta = rb['reach'][i].astype(np.float64) * (P[:, 0] * sign > 0)[:, None]; size = np.linalg.norm(delta, axis=1)
            shapes[f'ArmPose{side}{name}'] = delta
            reach.setdefault(side.lower(), []).append({'shape': f'ArmPose{side}{name}', 'azimuth': round(float(rb['reach_azimuth'][i]), 3), 'elevation': round(float(rb['reach_elevation'][i]), 3)})
            if 'reach_normal' in rb: turned[f'ArmPose{side}{name}'] = rb['reach_normal'][i].astype(np.float64) * (P[:, 0] * sign > 0)[:, None]
            print('CORRECTIVE', f'ArmPose{side}{name}', 'azimuth %.1f, elevation %.1f deg, most %.1f mm, %d vertices' % (rb['reach_azimuth'][i], rb['reach_elevation'][i], 1e3 * size.max(), int((size > 1e-5).sum())), flush=True)
    return shapes, keys, turned, reach


def exact_morph_normals(path, rig, meshes, body, turned):
    """Replace the normals the exporter derived from every shape key (scripts/color_glb.py says why). A corrective's
    come from the pose it was shaped for (`turned`, in world axes); a facial shape's are simply how it turns the
    surface. Either way a vertex the shape does not touch gets none, where the exporter wrote the difference between
    the mesh's authored normals and computed ones for every vertex of every shape, which every active shape then added
    to the lighting of the whole body."""
    import color_glb, color_skin as cskin
    glb = color_glb.Glb(path); before = Path(path).stat().st_size
    turn = lambda M: M[:3, :3] / abs(np.linalg.det(M[:3, :3])) ** (1 / 3)   # a matrix's rotation, without its scale
    to_file = lambda v: np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)           # the exporter writes Y up
    Ma = np.array(rig.matrix_world); rewritten = 0; values = 0
    for obj in meshes:
        keys = obj.data.shape_keys
        if not keys or len(keys.key_blocks) < 2: continue
        n = len(obj.data.vertices); Mo = np.array(obj.matrix_world)

        def coords(key):
            co = np.empty(n * 3); key.data.foreach_get('co', co); return co.reshape(-1, 3)
        obj.data.calc_loop_triangles(); faces = np.empty(len(obj.data.loop_triangles) * 3, np.int64); obj.data.loop_triangles.foreach_get('vertices', faces); faces = faces.reshape(-1, 3)
        base = coords(keys.key_blocks[0]); rest = cskin.vertex_normals(base, faces); world = {}
        for key in keys.key_blocks[1:]:
            if obj is body and key.name in turned: world[key.name] = np.asarray(turned[key.name], np.float64)
            else:
                world[key.name] = (cskin.vertex_normals(coords(key), faces) - rest) @ turn(Mo).T; world[key.name][np.linalg.norm(world[key.name], axis=1) < 1e-4] = 0
        at = base @ Mo[:3, :3].T + Mo[:3, 3]; name = next((glb.gltf['meshes'][node['mesh']]['name'] for node in glb.gltf['nodes'] if node.get('name') == obj.name and 'mesh' in node), obj.data.name)
        # A skinned mesh is written in its armature's space (here a hundredth of world scale); try the mesh's own space
        # and the world's too, and take the one the file's vertices actually lie in.
        spaces = (((at - Ma[:3, 3]) @ np.linalg.inv(Ma[:3, :3]).T, turn(Ma)), (base, turn(Mo)), (at, np.eye(3)))
        first = glb.accessor(next(m for m in glb.gltf['meshes'] if m['name'] == name)['primitives'][0]['attributes']['POSITION']).astype(np.float64)
        miss = [float(np.max(color_glb.nearest(to_file(points))(first)[1])) / max(float(np.abs(points).max()), 1e-9) for points, _ in spaces]
        points, rotation = spaces[int(np.argmin(miss))]
        done, kept = color_glb.replace_target_normals(glb, name, to_file(points), {key: to_file(vectors @ rotation) for key, vectors in world.items()}, tolerance=1e-4 * max(float(np.abs(points).max()), 1e-9))
        assert done == len(world), f'{obj.name}: {done} of {len(world)} shapes found in the exported file'
        rewritten += done; values += kept
    after = glb.save(path)
    print('MORPH_NORMALS', '%d shapes, %d normal offsets kept; %.1f MB -> %.1f MB' % (rewritten, values, before / 1e6, after / 1e6), flush=True)
    return {'shapes': rewritten, 'offsets': values, 'bytesBefore': before, 'bytesAfter': after}


# ---------------------------------------------------------------- deep bends: flesh against flesh
# Bent far enough, a forearm meets the biceps and a calf meets the hamstring. Skin alone lets one pass through the
# other, which shows as a pinched, swirled pit inside the fold, and at the bottom of a squat as the calf coming out
# through the thigh. scripts/color_bends.py finds, for each joint and a few bend angles, the shape in which the two
# sides meet instead; the runtimes blend those keys by the joint's bend (src/arm-pose-correctives.ts, native
# ArmPoseCorrectives).
def bend_correctives(body, rig, dq, twist):
    """{shape: bind-pose offsets}, {shape: offsets to the bind-pose normals}, and the runtimes' key list."""
    import color_skin as cskin, color_bends
    P = world_points(body); n = len(P); bones = list(rig.data.bones); cc = {v: k for k, v in MAPPING.items()}
    Mr = np.array(rig.matrix_world); world = lambda co: Mr[:3, :3] @ np.array(co) + Mr[:3, 3]; index = {b.name: i for i, b in enumerate(bones)}
    sk = cskin.Skeleton(dict(bone_names=np.array([cc.get(b.name, b.name) for b in bones]), bone_parent=np.array([index[b.parent.name] if b.parent else -1 for b in bones]),
                             bone_head=np.stack([world(b.head_local) for b in bones]), bone_tail=np.stack([world(b.tail_local) for b in bones]),
                             bone_rest=np.stack([np.eye(4)] * len(bones)), upperarm_twist=np.array(twist)))
    names = [g.name for g in body.vertex_groups]; W = np.zeros((n, len(bones)))
    for v in body.data.vertices:
        for g in v.groups:
            if names[g.group] in index: W[v.index, index[names[g.group]]] = g.weight
    idx, w = cskin.top4(W)
    body.data.calc_loop_triangles(); faces = np.empty(len(body.data.loop_triangles) * 3, np.int64); body.data.loop_triangles.foreach_get('vertices', faces); faces = faces.reshape(-1, 3)
    return color_bends.shapes(P, sk, idx, w, dq, faces, log=lambda text: print(text, flush=True))


def fingertip_directions(body, points, source):
    """World direction of every finger's last segment: from its joint to the tip of the skin it moves.
    The last finger bone has no next knuckle to point at, and its fingers are straightened by aiming each bone
    (`aim`), so the bone needs a true direction. Without one, a bone created from a matrix alone points straight up,
    and aiming that along the arm folded every fingertip up and back over its finger (about 130 degrees): the
    fingertips that bent the wrong way in every dance and exercise. `points` are the Body's vertices in the pose
    the source skeleton rests in."""
    names = [g.name for g in body.vertex_groups]
    wanted = {names.index(n): n for cc in 'LR' for f in ('Thumb', 'Index', 'Mid', 'Ring', 'Pinky') for n in [f'CC_Base_{cc}_{f}3'] if n in names and n in source.data.bones}
    W = {n: np.zeros(len(points)) for n in wanted.values()}
    for v in body.data.vertices:
        for g in v.groups:
            if g.group in wanted: W[wanted[g.group]][v.index] = g.weight
    Mr = np.array(source.matrix_world); world = lambda co: Mr[:3, :3] @ np.array(co) + Mr[:3, 3]; out = {}
    for name, w in W.items():
        own = w > .5
        if own.sum() < 20: continue
        bone = source.data.bones[name]; joint = world(bone.head_local); reach = np.linalg.norm(points[own] - world(bone.parent.head_local), axis=1)
        tip = points[own][reach > np.quantile(reach, .9)].mean(0)
        behind = float(((points[own] - joint) @ (tip - joint) < 0).mean())
        assert np.linalg.norm(tip - joint) > .008 and behind < .2, f'{name}: the skin of the last finger joint does not lie ahead of it'
        out[name] = (tip - joint) / np.linalg.norm(tip - joint)
    return out


def seat_neck(body, head):
    """Seat a separate head on the body it overlaps. Ms. Color's head ends in a skirt that lies on the top of her body
    mesh, whose own edge zigzags four centimetres up the neck: two skins on one surface, less than a millimetre apart
    and weighted to different joints. They fight for the same pixels at rest, the skirt's ragged edge (ruffles left by
    the head's reduction) stands on the skin as a serrated lip, and the two part along the zigzag as the neck turns.
    Both ragged edges are put out of sight: a smooth ring is drawn round the neck through the middle of the overlap;
    above it the head lies on top and the body just inside it, below it the body lies on top and the head's skirt just
    inside. Where they lie on each other the skirt follows the body's surface, and each takes the other's skin weights,
    so they move as one. What is left to see is one even line round the base of the neck."""
    from mathutils import kdtree
    step = lambda x: (lambda t: t * t * (3 - 2 * t))(float(np.clip(x, 0, 1)))

    def open_edge(points, mesh):
        mesh.calc_loop_triangles(); tri = np.empty(len(mesh.loop_triangles) * 3, np.int64); mesh.loop_triangles.foreach_get('vertices', tri); tri = tri.reshape(-1, 3)
        edge = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1); edge, count = np.unique(edge, axis=0, return_counts=True); return np.unique(edge[count == 1])
    H = world_points(head); B = world_points(body); rim = open_edge(H, head.data); rim = rim[H[rim, 2] < H[:, 2].min() + .08]   # the skirt's edge, not eye or mouth openings
    top = open_edge(B, body.data); top = top[B[top, 2] > B[:, 2].max() - .12]
    if not len(rim) or not len(top): return None
    centre = H[rim, :2].mean(0); angle = lambda p: np.arctan2(p[..., 1] - centre[1], p[..., 0] - centre[0]); bins = 36
    which = lambda p: np.floor((angle(p) + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    low = np.full(bins, np.nan); high = np.full(bins, np.nan)
    for k in range(bins):
        if (which(H[rim]) == k).any(): low[k] = H[rim][which(H[rim]) == k, 2].min()
        if (which(B[top]) == k).any(): high[k] = B[top][which(B[top]) == k, 2].max()
    for field in (low, high):
        known = np.isfinite(field); field[~known] = np.interp(np.where(~known)[0], np.where(known)[0], field[known], period=bins)
    ring = (low + high) / 2
    for _ in range(4): ring = (np.roll(ring, 1) + ring + np.roll(ring, -1)) / 3
    above = lambda p: p[2] - np.interp((angle(p) + np.pi) / (2 * np.pi) * bins - .5, np.arange(bins), ring, period=bins)   # height over the ring
    skin = kdtree.KDTree(len(H)); [skin.insert(Vector(p), i) for i, p in enumerate(H)]; skin.balance()
    names = [g.name for g in head.vertex_groups]; body_names = [g.name for g in body.vertex_groups]
    groups = {g.name: g for g in body.vertex_groups}; head_groups = {g.name: g for g in head.vertex_groups}
    normal = np.empty(len(B) * 3); body.data.vertices.foreach_get('normal', normal); normal = normal.reshape(-1, 3) @ np.array(body.matrix_world.to_3x3().normalized()).T

    def share(mesh, index, own_names, other, other_index, other_names, amount, table):
        """Blend a vertex's skin weights toward those of a vertex of the other mesh."""
        mine = {own_names[g.group]: g.weight * (1 - amount) for g in mesh.data.vertices[index].groups}
        for g in other.data.vertices[other_index].groups: mine[other_names[g.group]] = mine.get(other_names[g.group], 0) + g.weight * amount
        for g in list(mesh.data.vertices[index].groups): mesh.vertex_groups[g.group].remove([index])
        total = sum(mine.values())
        for name, weight in mine.items():
            if weight / total > 1e-4: (table.get(name) or table.setdefault(name, mesh.vertex_groups.new(name=name))).add([index], weight / total, 'REPLACE')
    # the skirt: laid on the body's surface within three centimetres of the ring, under its skin below the ring
    near_body = np.where(B[:, 2] > ring.min() - .06)[0]; under_skin = kdtree.KDTree(len(near_body)); [under_skin.insert(Vector(B[i]), k) for k, i in enumerate(near_body)]; under_skin.balance()
    # The head is some ten times denser than the body here, so "the body under a skirt vertex" has to be a point of the
    # body's surface and the normal the body shades with there, not its nearest vertex: by nearest vertex the skirt was
    # laid and lit in patches the size of the body's faces, which showed as hard-edged glossy streaks round the neck.

    def shading(obj):
        mesh = obj.data; n = np.empty(len(mesh.loops) * 3); mesh.corner_normals.foreach_get('vector', n); corner = np.empty(len(mesh.loops), np.int64); mesh.loops.foreach_get('vertex_index', corner)
        R = np.array(obj.matrix_world.to_3x3().normalized()); return n.reshape(-1, 3) @ R.T, corner, R
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-20)
    from mathutils import bvhtree, interpolate
    of_body, corner, _ = shading(body); lit = np.zeros_like(B); np.add.at(lit, corner, of_body); lit = unit(lit)
    faces = [tuple(f.vertices) for f in body.data.polygons]; surface = bvhtree.BVHTree.FromPolygons([Vector(q) for q in B], faces)
    laid = 0; flat = H.copy(); lay = np.zeros(len(H)); towards = np.zeros_like(H)
    for i in np.where(H[:, 2] < ring.max() + .035)[0]:
        over = above(H[i]); hold = 1 - step((over - .01) / .02)
        if hold <= 0: continue
        spot, _, face, gap = surface.find_nearest(Vector(H[i]))
        if spot is None or gap > .03: continue
        corners = faces[face]; share_of = interpolate.poly_3d_calc([Vector(B[v]) for v in corners], spot); facing = sum((wt * lit[v] for wt, v in zip(share_of, corners)), np.zeros(3)); facing /= max(np.linalg.norm(facing), 1e-20)
        height = .0006 - .0021 * step(-over / .006)
        flat[i] = H[i] + hold * (np.array(spot) + facing * height - H[i]); laid += 1; lay[i] = hold; towards[i] = facing
        _, k, _ = under_skin.find(Vector(H[i])); j = int(near_body[k])
        share(head, int(i), names, body, j, body_names, hold * step(-over / .006 + .5), head_groups)
    # the body: just inside the head above the ring
    moved = B.copy(); seated = 0
    for i in np.where(B[:, 2] > ring.min() - .01)[0]:
        _, j, near = skin.find(Vector(B[i])); inside = step(above(B[i]) / .006)
        if near > .004 or inside <= 0: continue
        moved[i] -= normal[i] * .0012 * inside; seated += 1; share(body, int(i), body_names, head, j, names, inside, groups)
    for obj, points in ((body, moved), (head, flat)):
        M = np.array(obj.matrix_world); obj.data.vertices.foreach_set('co', ((points - M[:3, 3]) @ np.linalg.inv(M)[:3, :3].T).ravel()); obj.data.update()
    # Two skins on one surface must catch the light alike, or the head's edge shows as a band round the neck however
    # well their colours agree: where the skirt lies on the body it takes the normals the body shades with (its own
    # differed from them by 11 degrees in the middle and 27 at worst).
    own, corner, Rh = shading(head); part = lay[corner][:, None]; mixed = unit(own * (1 - part) + towards[corner] * part)
    turn = np.degrees(np.arccos(np.clip((mixed * own).sum(1), -1, 1)))[lay[corner] > .5]
    head.data.normals_split_custom_set((mixed @ Rh).tolist())
    print('NECK_SHADING', 'the skirt takes the normals of the body under it: turned %.1f degrees in the middle, %.1f at most' % (float(np.median(turn)) if len(turn) else 0, float(turn.max()) if len(turn) else 0), flush=True)
    print('NECK_SEATED', '%d head vertices laid on the body, %d body vertices set inside the head; the ring runs %.0f to %.0f mm above the lowest point of the skirt' % (
        laid, seated, 1e3 * (ring.min() - H[rim, 2].min()), 1e3 * (ring.max() - H[rim, 2].min())), flush=True)
    return seated


def carry_necklace(meshes, source, rb, sculpt):
    """Where the rebuild reshaped the sculpt itself (Mr. Color's neck), the necklace must come with the skin it lies
    on. Every link is rigid on its own joint, so each joint and its link move by what the skin under them moved.
    Returns {bone: world offset} for the dance skeleton."""
    move = rb['clean'] - rb['sculpt']; changed = np.linalg.norm(move, axis=1) > 1e-4
    chain = [b for b in source.data.bones if b.name.startswith('Chain_')]
    if not changed.any() or not chain: return {}
    Mr = np.array(source.matrix_world); heads = np.array([Mr[:3, :3] @ np.array(b.head_local) + Mr[:3, 3] for b in chain])
    near = np.where((np.abs(sculpt - heads.mean(0)) < (heads.max(0) - heads.min(0)) / 2 + .06).all(1))[0]
    offsets = {}
    for bone, head in zip(chain, heads):
        d2 = ((sculpt[near] - head) ** 2).sum(1); pick = np.argsort(d2)[:24]; w = np.exp(-d2[pick] / (2 * .012 ** 2)) + 1e-9
        offsets[bone.name] = (w[:, None] * move[near[pick]]).sum(0) / w.sum()
    for obj in meshes:
        groups = {g.index: offsets[g.name] for g in obj.vertex_groups if g.name in offsets}
        if not groups or obj.name == 'Body': continue
        M = np.array(obj.matrix_world); Mi = np.linalg.inv(M)[:3, :3]; co = np.empty(len(obj.data.vertices) * 3); obj.data.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
        for v in obj.data.vertices:
            total = sum(g.weight for g in v.groups)
            if total > 0: co[v.index] += Mi @ sum((g.weight / total) * groups.get(g.group, np.zeros(3)) for g in v.groups)
        obj.data.vertices.foreach_set('co', co.ravel()); obj.data.update()
    size = np.array([np.linalg.norm(o) for o in offsets.values()])
    print('NECKLACE_CARRIED', '%d joints, %d moved more than 1 mm, most %.1f mm' % (len(offsets), int((size > 1e-3).sum()), 1e3 * size.max()), flush=True)
    return offsets


def export(kind):
    relative = args.mr_color_blend if kind == 'mr-color' else 'ms-color/b/model/mscolor.blend'
    source_path = args.source_root / relative
    if not source_path.exists() and kind == 'ms-color':
        source_path = args.source_root / 'ms-color/model/mscolor.blend'
    if args.source_blend: source_path = args.source_blend
    assert source_path.is_file(), source_path
    rb = dict(np.load(args.shoulders / kind / 'rebuild.npz', allow_pickle=True)) if args.shoulders else None
    bpy.ops.wm.open_mainfile(filepath=str(source_path), load_ui=False, use_scripts=False)
    source = bpy.data.objects['DanRig']
    source.animation_data_clear()
    source.data.pose_position = 'REST'
    bpy.context.scene.frame_set(0)
    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH' and o.visible_get() and not o.hide_render]
    dan_body = kind == 'mr-color' and bpy.data.objects['Body'].get('afterglow_body') == 'dan-structure-v3'
    if dan_body:
        down_target, arm_pose = arms_down_target(bpy.data.objects['Body'])
    # Resolve sculpt detail while retaining the authored facial deformations.
    # Never evaluate source scripts or save over the .blend.
    for obj in meshes:
        obj.animation_data_clear()
        for modifier in obj.modifiers:
            if modifier.type == 'MULTIRES':
                modifier.levels = min(2, modifier.total_levels)
            elif modifier.type == 'PARTICLE_SYSTEM':
                modifier.show_viewport = False
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    for obj in meshes:
        resolved, facial = bake_shapes(obj, deps, authored=True)
        obj.data = resolved
        for modifier in list(obj.modifiers):
            obj.modifiers.remove(modifier)
        if obj.data.shape_keys:
            obj.shape_key_clear()
        # Preserve the 8K head atlas and skin weights while reducing the dense
        # sculpt to 280k triangles, appropriate for the full-body dance camera.
        if obj.name == 'Head' and len(obj.data.polygons) > 280000:
            bpy.ops.object.select_all(action='DESELECT')
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            decimate = obj.modifiers.new('Dance camera detail', 'DECIMATE')
            decimate.ratio = 280000 / sum(len(p.vertices) - 2 for p in obj.data.polygons)
            bpy.ops.object.modifier_apply(modifier=decimate.name)
        print('RESOLVED', kind, obj.name, len(obj.data.vertices), flush=True)
        if rb is not None and obj.name == 'Body':
            sculpt_world = apply_rebuilt_bind(obj, rb)
        if dan_body and obj.name == 'Body':
            rest_a = world_points(obj)
            gi = obj.vertex_groups['dqs_mask'].index; dq_mask = np.zeros(len(obj.data.vertices))
            for v in obj.data.vertices:
                for g in v.groups:
                    if g.group == gi: dq_mask[v.index] = g.weight
            assert len(rest_a) == len(down_target), (len(rest_a), len(down_target))
        install_shapes(obj, facial)
    carried = carry_necklace(meshes, source, rb, sculpt_world) if rb is not None else {}
    if kind == 'ms-color':
        prepare_ms_face(meshes)
    mapping = dict(MAPPING)
    # Preserve necklace, facial, and individual toe joints. Helpers not used by
    # mocap follow their nearest animated ancestor instead of remaining rigid.
    for bone in source.data.bones:
        if bone.name not in mapping:
            mapping[bone.name] = bone.name
    parents = {'Spine': 'Hips', 'Spine1': 'Spine', 'Spine2': 'Spine1', 'Neck': 'Spine2', 'Head': 'Neck'}
    for side in ['Left', 'Right']:
        for name, parent in [('Shoulder', 'Spine2'), ('Arm', side + 'Shoulder'), ('ForeArm', side + 'Arm'),
                             ('Hand', side + 'ForeArm'), ('UpLeg', 'Hips'), ('Leg', side + 'UpLeg'),
                             ('Foot', side + 'Leg'), ('ToeBase', side + 'Foot')]:
            parents[side + name] = parent
        for finger in ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']:
            for i in range(1, 4):
                parents[f'{side}Hand{finger}{i}'] = side + 'Hand' if i == 1 else f'{side}Hand{finger}{i-1}'
    bones = {}
    for bone in source.data.bones:
        name = mapping[bone.name]
        if name in bones:
            continue
        parent = parents.get(name, mapping.get(bone.parent.name) if bone.parent else None)
        if name == 'Hips':
            parent = None
        bones[name] = (bone.matrix_local.copy(), bone.length, parent)
        if bone.name in carried:                                            # a necklace joint that moved with the skin under it
            bones[name][0].translation += Vector(np.linalg.inv(np.array(source.matrix_world))[:3, :3] @ carried[bone.name])
    data = bpy.data.armatures.new('Color dance skeleton')
    rig = bpy.data.objects.new('Color dance rig', data)
    bpy.context.scene.collection.objects.link(rig)
    rig.matrix_world = source.matrix_world.copy()
    bpy.ops.object.select_all(action='DESELECT')
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    tips = fingertip_directions(bpy.data.objects['Body'], sculpt_world if rb is not None else world_points(bpy.data.objects['Body']), source)
    to_rig = np.linalg.inv(np.array(source.matrix_world))[:3, :3]
    bpy.ops.object.mode_set(mode='EDIT')
    for name, (matrix, length, parent) in bones.items():
        bone = data.edit_bones.new(name)
        bone.matrix = matrix
        bone.length = max(.005, length)
    for name, (_, _, parent) in bones.items():
        if parent and parent != name:
            data.edit_bones[name].parent = data.edit_bones[parent]
    for side in ['Left', 'Right']:
        for name, end in [('Arm', 'ForeArm'), ('ForeArm', 'Hand'), ('UpLeg', 'Leg'), ('Leg', 'Foot')]:
            data.edit_bones[side + name].tail = data.edit_bones[side + end].head
        for finger in ['Thumb','Index','Middle','Ring','Pinky']:
            for segment in [1,2]:
                data.edit_bones[f'{side}Hand{finger}{segment}'].tail=data.edit_bones[f'{side}Hand{finger}{segment+1}'].head
            # The last segment points at its fingertip (see fingertip_directions).
            last = data.edit_bones[f'{side}Hand{finger}3']; aimed = tips.get(f"CC_Base_{side[0]}_{'Mid' if finger == 'Middle' else finger}3")
            if aimed is not None: last.tail = last.head + Vector(to_rig @ aimed) * last.length
    bpy.ops.object.mode_set(mode='OBJECT')
    if rb is not None: rest_arms_in_t(rig, rb)
    for obj in meshes:
        original = [g.name for g in obj.vertex_groups]
        weights = []
        for v in obj.data.vertices:
            merged = {}
            for group in v.groups:
                name = mapping.get(original[group.group])
                if name in bones and group.weight > 1e-6:
                    merged[name] = merged.get(name, 0) + group.weight
            best = sorted(merged.items(), key=lambda item: -item[1])[:4]
            total = sum(w for _, w in best)
            weights.append([(name, w / total) for name, w in best] if total else [('Head' if obj.name in ['Head', 'Eyes', 'Lashes', 'Hair', 'Headband'] else 'Hips', 1)])
        obj.vertex_groups.clear()
        groups = {name: obj.vertex_groups.new(name=name) for name in bones}
        for i, influences in enumerate(weights):
            for name, weight in influences:
                groups[name].add([i], weight, 'REPLACE')
        world = obj.matrix_world.copy()
        obj.parent = rig
        obj.matrix_world = world
        modifier = obj.modifiers.new('Dance skin', 'ARMATURE')
        modifier.object = rig
        modifier.use_deform_preserve_volume = True
    bpy.data.objects.remove(source, do_unlink=True)
    bpy.context.view_layer.update()

    def aim(name, direction):
        bone = rig.pose.bones[name]
        delta = (bone.tail - bone.head).normalized().rotation_difference(Vector(direction).normalized())
        transform = delta.to_matrix().to_4x4() @ bone.matrix
        transform.translation = bone.matrix.translation
        bone.matrix = transform
        bpy.context.view_layer.update()

    bind_report = []
    def basis(long, wide):
        x = long.normalized()
        y = (wide - x * wide.dot(x)).normalized()
        return Matrix((x, y, x.cross(y))).transposed()

    for side, sign in [('Left', 1), ('Right', -1)]:
        for part in ['Arm', 'ForeArm']:
            aim(side + part, (sign, 0, 0))
        hand = rig.pose.bones[side + 'Hand']
        palm = rig.pose.bones[side + 'HandMiddle1'].head - hand.head
        across = rig.pose.bones[side + 'HandIndex1'].head - rig.pose.bones[side + 'HandPinky1'].head
        arm = hand.head - rig.pose.bones[side + 'ForeArm'].head
        up = rig.pose.bones['Head'].head - rig.pose.bones['Hips'].head
        forward = arm.cross(up) * sign
        delta = basis(arm, forward) @ basis(palm, across).transposed()
        matrix = delta.to_4x4() @ hand.matrix
        matrix.translation = hand.matrix.translation
        hand.matrix = matrix
        bpy.context.view_layer.update()
        # CC4's neutral fingers are gently curled. Straighten each segment from
        # its actual next knuckle, keeping its length and the thumb's opposition.
        for finger in ['Index', 'Middle', 'Ring', 'Pinky']:
            direction = rig.pose.bones[f'{side}Hand{finger}1'].head - hand.head
            direction = arm.normalized() * direction.length
            for segment in [1, 2, 3]:
                aim(f'{side}Hand{finger}{segment}', direction)
        # Feet face forward and sit under the hips; preserve their authored
        # world pitch while straightening the source's wide, toe-out A stance.
        foot = rig.pose.bones[side + 'Foot']
        foot_world_rotation = foot.matrix.to_3x3().copy()
        for part in ['UpLeg', 'Leg']:
            aim(side + part, (0, 0, -1))
        foot = rig.pose.bones[side + 'Foot']
        foot_matrix = foot_world_rotation.to_4x4()
        foot_matrix.translation = foot.head
        foot.matrix = foot_matrix
        bpy.context.view_layer.update()
        forward = rig.pose.bones[side + 'ToeBase'].head - foot.head
        forward.z = 0
        yaw = forward.normalized().rotation_difference(Vector((0,-1,0)))
        foot_matrix = yaw.to_matrix().to_4x4() @ foot.matrix
        foot_matrix.translation = foot.matrix.translation
        foot.matrix = foot_matrix
        bpy.context.view_layer.update()
        wrist_bend = math.degrees((hand.head-rig.pose.bones[side+'ForeArm'].head).angle(
            rig.pose.bones[side+'HandMiddle1'].head-hand.head))
        assert wrist_bend < .1, f'{side}: neutral wrist bend {wrist_bend}'
        bind_report.append({'side':side,'wristBend':wrist_bend})
        shoulder = rig.matrix_world @ rig.pose.bones[side + 'Arm'].head
        wrist = rig.matrix_world @ rig.pose.bones[side + 'Hand'].head
        print('DANCE_BIND', side, list(shoulder), list(wrist), flush=True)
        assert (wrist.x - shoulder.x) * sign > .4, 'Dance bind must extend arms outward'
    # Reconstruct the source's share/twist joints for the neutral bake too.
    # Their heads follow the posed limb; only their orientation is corrected.
    for cc, side in [('L','Left'),('R','Right')]:
        for helper, first, second, weight in [
            (f'CC_Base_{cc}_ElbowShareBone',side+'Arm',side+'ForeArm',.5),
            (f'CC_Base_{cc}_KneeShareBone',side+'UpLeg',side+'Leg',.5),
            (f'CC_Base_{cc}_ToeBaseShareBone',side+'Foot',side+'ToeBase',.5),
        ]:
            if helper not in rig.pose.bones:
                continue
            def deformation(name):
                return (rig.pose.bones[name].matrix.to_3x3() @ data.bones[name].matrix_local.to_3x3().inverted()).to_quaternion()
            rotation = deformation(first).slerp(deformation(second),weight).to_matrix() @ data.bones[helper].matrix_local.to_3x3()
            joint = rig.pose.bones[helper]
            matrix = rotation.to_4x4()
            matrix.translation = joint.head
            joint.matrix = matrix
            bpy.context.view_layer.update()
        fore=side+'ForeArm';hand=side+'Hand'
        arm_delta=deformation(fore);hand_delta=deformation(hand)
        axis=(rig.pose.bones[hand].head-rig.pose.bones[fore].head).normalized()
        relative=hand_delta@arm_delta.inverted()
        projection=axis*Vector((relative.x,relative.y,relative.z)).dot(axis)
        twist=Quaternion((relative.w,*projection)).normalized()
        for number in [1,2]:
            name=f'CC_Base_{cc}_ForearmTwist0{number}'
            if name not in rig.pose.bones:continue
            delta=Quaternion().slerp(twist,number/3)@arm_delta
            joint=rig.pose.bones[name]
            matrix=(delta.to_matrix()@data.bones[name].matrix_local.to_3x3()).to_4x4()
            matrix.translation=joint.head
            joint.matrix=matrix
            bpy.context.view_layer.update()
    turn_to_t = {}
    Rw_rig = np.array(rig.matrix_world.to_3x3().normalized())
    for side in ('Left', 'Right'):
        pb = rig.pose.bones[side + 'Arm']
        turn_to_t[side] = Rw_rig @ (np.array(pb.matrix.to_3x3()) @ np.linalg.inv(np.array(data.bones[side + 'Arm'].matrix_local.to_3x3()))) @ Rw_rig.T
    deps = bpy.context.evaluated_depsgraph_get()
    facial_deltas = {}
    for obj in meshes:
        resolved, facial_deltas[obj.name] = bake_shapes(obj, deps)
        obj.data = resolved
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='POSE')
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    shoulder_report=repair_underarms(meshes,rig) if args.repair_underarms else None
    correctives = None
    if dan_body:
        body = bpy.data.objects['Body']
        shapes, keys = arm_correctives(body, rig, rest_a, down_target, dq_mask, turn_to_t, arm_pose)
        correctives = {'keys': keys}
    if rb is not None and 'Head' in bpy.data.objects and bpy.data.objects['Head'] in meshes: seat_neck(bpy.data.objects['Body'], bpy.data.objects['Head'])
    if rb is not None:
        body = bpy.data.objects['Body']; dq_mask = rb['dq']
        shapes, keys, turned, reach = shoulder_correctives(body, rig, sculpt_world + (rb['clean'] - rb['sculpt']), rb)
        correctives = {'keys': keys, 'reach': reach}
        bend_shapes, bend_turned, bends = bend_correctives(body, rig, rb['dq'], [float(v) for v in rb['upperarm_twist']]); shapes.update(bend_shapes); turned.update(bend_turned); correctives['bends'] = bends
    # Add the deltas after the anatomy repair so facial weights cannot undo
    # the repaired shoulders on the shared Body mesh.
    for obj in meshes:
        install_shapes(obj, facial_deltas[obj.name])
    if dan_body or rb is not None:
        if not body.data.shape_keys: body.shape_key_add(name='Basis', from_mix=False)
        base = np.empty(len(body.data.vertices) * 3); body.data.shape_keys.key_blocks[0].data.foreach_get('co', base); base = base.reshape(-1, 3)
        Mi = np.linalg.inv(np.array(body.matrix_world))[:3, :3]
        for name, delta in shapes.items():
            key = body.shape_key_add(name=name, from_mix=False)
            key.data.foreach_set('co', (base + delta @ Mi.T).ravel()); key.value = 0
        attr = body.data.attributes.new('_DQS', 'FLOAT', 'POINT'); attr.data.foreach_set('value', dq_mask.astype(np.float32))
        body['afterglow_reconstruction'] = 'color-dan-v3' if dan_body else 'color-shoulders-v4'
        body['afterglow_arm_correctives'] = json.dumps(keys)
        if rb is not None: body['afterglow_bend_correctives'] = json.dumps(bends)
        if rb is not None and reach: body['afterglow_reach_correctives'] = json.dumps(reach)
        body['afterglow_skinning'] = 'dual-quaternion-shoulders'
    materials(meshes, kind)
    bpy.ops.object.select_all(action='DESELECT')
    rig.select_set(True)
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = rig
    rig['afterglow_character'] = kind
    rig['afterglow_source'] = str(source_path)
    rig['afterglow_anatomy'] = 'cc4-dance-v2'
    if rb is not None and 'upperarm_twist' in rb:                          # share of the arm's roll each upper-arm twist joint takes
        rig['afterglow_upperarm_twist'] = [float(v) for v in rb['upperarm_twist']]
    out = OUTPUT / (kind + '.glb')
    bpy.ops.export_scene.gltf(filepath=str(out), export_format='GLB', use_selection=True,
                              export_animations=False, export_skins=True, export_extras=True,
                              export_def_bones=False, export_apply=False, export_morph=True,
                              export_morph_normal=True, export_morph_tangent=False, export_attributes=True,
                              export_yup=True, export_image_format='AUTO')
    morph_normals = exact_morph_normals(out, rig, meshes, body, turned) if rb is not None else None
    report = {'character': kind, 'source': str(source_path),
              'sourceSha256': hashlib.file_digest(source_path.open('rb'), 'sha256').hexdigest(),
              'output': str(out), 'bytes': out.stat().st_size,
              'bones': len(data.bones), 'necklaceJoints': len([b for b in data.bones if b.name.startswith('Chain_')]),
              'meshes': [{'name': o.name, 'vertices': len(o.data.vertices)} for o in meshes],
              'sourceModified': False, 'embeddedScriptsExecuted': False}
    report['neutralHands'] = bind_report
    report['fingertipsAimed'] = sorted(tips)
    report['shoulderReference'] = shoulder_report
    report['armCorrectives'] = correctives
    report['morphNormals'] = morph_normals
    report['facialShapes'] = {o.name: list(facial_deltas[o.name]) for o in meshes if facial_deltas[o.name]}
    (WORK / (kind + '-preparation.json')).write_text(json.dumps(report, indent=2))
    print('COLOR_DANCER_READY', json.dumps(report), flush=True)


for character in [args.character] if args.character else ['mr-color', 'ms-color']:
    export(character)
