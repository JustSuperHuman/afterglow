"""Rig the supplied Teen Titans Robin OBJ for Afterglow's shared dances.

Run with Blender: blender --background --factory-startup --python scripts/prepare-robin.py
The downloaded OBJ has no skeleton. This script retains its meshes, UVs and
textures, creates a Mixamo-named body and finger skeleton, skins the cape, and
binds the staff to Robin's left hand. Source files are kept in assets/reference.
"""

import bpy
import hashlib
import json
import math
from pathlib import Path
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'assets/reference/robin/source'
OUTPUT = ROOT / 'assets/public/models/robin-teen-titans.glb'
BLEND = ROOT / 'assets/reference/robin/robin-rigged.blend'
REPORT = ROOT / 'artifacts/robin/rig-report.json'


def smooth(a, b, value):
    t = max(0.0, min(1.0, (value - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)


def chain(value, stops):
    if value <= stops[0][0]:
        return {stops[0][1]: 1.0}
    for (low, first), (high, second) in zip(stops, stops[1:]):
        if value <= high:
            t = smooth(low, high, value)
            return {first: 1.0 - t, second: t} if first != second else {first: 1.0}
    return {stops[-1][1]: 1.0}


def add_weights(target, weights, amount=1.0):
    for bone, weight in weights.items():
        target[bone] = target.get(bone, 0.0) + weight * amount


bpy.ops.wm.read_factory_settings(use_empty=True)
assert (SOURCE / 'Robin.obj').is_file(), f'Missing {SOURCE / "Robin.obj"}'
bpy.ops.wm.obj_import(filepath=str(SOURCE / 'Robin.obj'), forward_axis='Y', up_axis='Z')
meshes = {obj.name: obj for obj in bpy.data.objects if obj.type == 'MESH'}
assert set(meshes) == {'rdmobj00', 'rdmobj01', 'rdmobj01.001', 'rdmobj01.002'}, set(meshes)
body, cape_black, staff, cape_yellow = (meshes[name] for name in
    ('rdmobj00', 'rdmobj01', 'rdmobj01.001', 'rdmobj01.002'))
for obj in meshes.values():
    obj.matrix_world = Matrix.Rotation(math.pi / 2, 4, 'X') @ obj.matrix_world
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
for obj, name in [(body, 'Robin'), (cape_black, 'Cape lining'),
                  (cape_yellow, 'Cape outer'), (staff, 'Robin staff')]:
    obj.name = name
    for slot in obj.material_slots:
        if slot.material:
            slot.material.name = name + ' texture'
            slot.material.use_backface_culling = False

armature = bpy.data.armatures.new('Robin skeleton')
rig = bpy.data.objects.new('Robin rig', armature)
bpy.context.scene.collection.objects.link(rig)
rig.show_in_front = True
armature.display_type = 'STICK'
bpy.ops.object.select_all(action='DESELECT')
rig.select_set(True)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode='EDIT')


def bone(name, head, tail, parent=None, deform=True):
    item = armature.edit_bones.new(name)
    item.head = Vector(head)
    item.tail = Vector(tail)
    item.use_deform = deform
    if parent:
        item.parent = armature.edit_bones[parent]
    return item


bone('Hips', (0, .025, .95), (0, .025, 1.015))
bone('Spine', (0, .025, 1.015), (0, .025, 1.13), 'Hips')
bone('Spine1', (0, .025, 1.13), (0, .025, 1.27), 'Spine')
bone('Spine2', (0, .025, 1.27), (0, .025, 1.43), 'Spine1')
bone('Neck', (0, .025, 1.43), (0, .025, 1.53), 'Spine2')
bone('Head', (0, .025, 1.53), (0, .025, 1.80), 'Neck')

for side, sign in [('Left', 1), ('Right', -1)]:
    x = lambda value: sign * value
    bone(side + 'Shoulder', (x(.155), .055, 1.35), (x(.285), .055, 1.35), 'Spine2')
    bone(side + 'Arm', (x(.285), .055, 1.35), (x(.475), .055, 1.345), side + 'Shoulder')
    bone(side + 'ForeArm', (x(.475), .055, 1.345), (x(.705), .055, 1.34), side + 'Arm')
    bone(side + 'Hand', (x(.705), .055, 1.34), (x(.79), .055, 1.34), side + 'ForeArm')
    bone(side + 'UpLeg', (x(.104), .025, .935), (x(.104), .025, .52), 'Hips')
    bone(side + 'Leg', (x(.104), .025, .52), (x(.104), .025, .15), side + 'UpLeg')
    bone(side + 'Foot', (x(.104), .025, .15), (x(.104), -.09, .065), side + 'Leg')
    bone(side + 'ToeBase', (x(.104), -.09, .065), (x(.104), -.17, .045), side + 'Foot')
    for finger, spread in [('Thumb', -.014), ('Index', .018), ('Middle', .043),
                           ('Ring', .066), ('Pinky', .093)]:
        first = side + 'Hand' + finger + '1'
        second = side + 'Hand' + finger + '2'
        third = side + 'Hand' + finger + '3'
        if finger == 'Thumb':
            # The source thumb points forward and down, away from the four
            # fingers that extend along X.
            bone(first, (x(.72), .018, 1.34), (x(.715), -.002, 1.322), side + 'Hand')
            bone(second, (x(.715), -.002, 1.322), (x(.715), -.02, 1.305), first)
            bone(third, (x(.715), -.02, 1.305), (x(.72), -.038, 1.283), second)
        else:
            tip = .823 if finger == 'Pinky' else .854
            mid = .811 if finger == 'Pinky' else .829
            base = .798 if finger == 'Pinky' else .807
            bone(first, (x(.785), spread, 1.34), (x(base), spread, 1.34), side + 'Hand')
            bone(second, (x(base), spread, 1.34), (x(mid), spread, 1.34), first)
            bone(third, (x(mid), spread, 1.34), (x(tip), spread, 1.34), second)

bone('CapeRoot', (0, .145, 1.405), (0, .15, 1.31), 'Spine2')
for segment, x in [('Left', .16), ('Center', 0), ('Right', -.16)]:
    upper = 'Cape' + segment + 'Upper'
    lower = 'Cape' + segment + 'Lower'
    bone(upper, (x * .55, .15, 1.31), (x, .16, 1.03), 'CapeRoot')
    bone(lower, (x, .16, 1.03), (x * 1.25, .17, .72), upper)
bpy.ops.object.mode_set(mode='OBJECT')


def body_weights(x, y, z):
    weights = {}
    ax = abs(x)
    side = 'Left' if x >= 0 else 'Right'
    arm = smooth(.16, .23, ax) * smooth(1.19, 1.29, z) * (1.0 - smooth(1.44, 1.51, z))
    leg = 1.0 - smooth(.89, 1.02, z)
    torso = chain(z, [(.94, 'Hips'), (1.065, 'Spine'), (1.17, 'Spine1'),
                      (1.35, 'Spine2'), (1.47, 'Neck'), (1.55, 'Head')])
    add_weights(weights, torso, (1.0 - arm) * (1.0 - leg))
    if leg > 0:
        foot = chain(z, [(0.0, side + 'Foot'), (.12, side + 'Foot'),
                         (.235, side + 'Leg'), (.445, side + 'Leg'),
                         (.575, side + 'UpLeg'), (.82, side + 'UpLeg'), (.99, 'Hips')])
        toe = smooth(.055, .125, -y)
        toe *= 1.0 - smooth(.045, .13, z)
        foot[side + 'ToeBase'] = toe
        foot[side + 'Foot'] = foot.get(side + 'Foot', 0.0) * (1.0 - toe)
        central = (1.0 - smooth(.015, .07, ax)) * smooth(.69, .93, z) * .55
        add_weights(weights, foot, leg * (1.0 - central))
        weights['Hips'] = weights.get('Hips', 0.0) + leg * central
    if arm > 0:
        arm_chain = chain(ax, [(.15, 'Spine2'), (.26, side + 'Shoulder'),
                               (.31, side + 'Arm'), (.46, side + 'Arm'),
                               (.53, side + 'ForeArm'), (.69, side + 'ForeArm'),
                               (.77, side + 'Hand')])
        thumb_amount = smooth(-.005, .025, -y) * smooth(.685, .725, ax)
        fingers_amount = smooth(.785, .825, ax) * (1.0 - thumb_amount)
        add_weights(weights, arm_chain, arm * (1.0 - thumb_amount - fingers_amount))
        if thumb_amount:
            add_weights(weights, chain(-y, [(-.005, side + 'Hand'),
                                            (.008, side + 'HandThumb1'),
                                            (.022, side + 'HandThumb2'),
                                            (.037, side + 'HandThumb3')]), arm * thumb_amount)
        if fingers_amount:
            finger = ('Index' if y < .031 else 'Middle' if y < .055 else
                      'Ring' if y < .08 else 'Pinky')
            stops = ([(.785, side + 'Hand'), (.798, side + 'HandPinky1'),
                      (.811, side + 'HandPinky2'), (.823, side + 'HandPinky3')]
                     if finger == 'Pinky' else
                     [(.785, side + 'Hand'), (.805, side + 'Hand' + finger + '1'),
                      (.827, side + 'Hand' + finger + '2'),
                      (.851, side + 'Hand' + finger + '3')])
            add_weights(weights, chain(ax, stops), arm * fingers_amount)
    total = sum(weights.values())
    return {name: amount / total for name, amount in weights.items() if amount > 1e-5}


def cape_weights(x, z):
    center = 1.0 - smooth(.025, .10, abs(x))
    side = 'Left' if x >= 0 else 'Right'
    weights = {}
    for name, share in [('Center', center), (side, 1.0 - center)]:
        if share <= 0:
            continue
        add_weights(weights, chain(-z, [(-1.41, 'CapeRoot'),
                                        (-1.26, 'Cape' + name + 'Upper'),
                                        (-.83, 'Cape' + name + 'Lower')]), share)
    return weights


def skin(obj, weight_fn):
    groups = {name: obj.vertex_groups.new(name=name) for name in armature.bones.keys()}
    used = set()
    for vertex in obj.data.vertices:
        raw = weight_fn(*vertex.co)
        top = sorted(raw.items(), key=lambda item: item[1], reverse=True)[:4]
        kept = sum(amount for _, amount in top)
        weights = {name: amount / kept for name, amount in top}
        total = sum(weights.values())
        assert .999 < total < 1.001, (obj.name, vertex.index, weights)
        for name, amount in weights.items():
            if amount > 1e-4:
                groups[name].add([vertex.index], amount, 'REPLACE')
                used.add(name)
    obj.parent = rig
    modifier = obj.modifiers.new('Robin skin', 'ARMATURE')
    modifier.object = rig
    return used


usage = {}
usage['body'] = sorted(skin(body, body_weights))
for cape in [cape_black, cape_yellow]:
    usage[cape.name] = sorted(skin(cape, lambda x, y, z: cape_weights(x, z)))
usage['staff'] = sorted(skin(staff, lambda x, y, z: {'LeftHand': 1.0}))

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
BLEND.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.object.select_all(action='DESELECT')
for obj in [rig, *meshes.values()]:
    obj.select_set(True)
bpy.context.view_layer.objects.active = rig
bpy.ops.wm.save_as_mainfile(filepath=str(BLEND))
bpy.ops.export_scene.gltf(filepath=str(OUTPUT), export_format='GLB', use_selection=True,
                          export_yup=True, export_skins=True, export_animations=False,
                          export_materials='EXPORT', export_texcoords=True,
                          export_normals=True)
REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text(json.dumps({
    'sourceArchiveSha256': hashlib.sha256((ROOT / 'assets/reference/robin/ROBIN-TEEN-TITANS.rar').read_bytes()).hexdigest(),
    'output': str(OUTPUT),
    'bones': len(armature.bones),
    'boneNames': [bone.name for bone in armature.bones],
    'meshes': {obj.name: {'vertices': len(obj.data.vertices), 'faces': len(obj.data.polygons)} for obj in meshes.values()},
    'weightedBones': usage,
}, indent=2))
print('Prepared Robin:', OUTPUT, len(armature.bones), 'bones')
