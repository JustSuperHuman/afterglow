"""Prepare the user-downloaded CC BY Chibi rig for the shared dance library.
Run with Blender --background --python scripts/prepare-chibi.py.
Keeps the original GLB untouched; writes a mapped, front-facing T-bind version.
"""
import bpy
import math
from pathlib import Path
from mathutils import Vector, Matrix

ROOT = Path(__file__).resolve().parent.parent
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(ROOT / 'assets/public/models/chibi-idle.glb'))
rig = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
for obj in bpy.data.objects:
    obj.animation_data_clear()
for action in list(bpy.data.actions):
    bpy.data.actions.remove(action)
for bone in rig.pose.bones:
    bone.matrix_basis.identity()
bpy.context.view_layer.update()

mapping = {
    'Bone_Armature': 'Hips',
    'Bone.002_Armature': 'LeftUpLeg', 'Bone.003_Armature': 'LeftLeg',
    'Bone.004_Armature': 'LeftFoot', 'Bone.005_Armature': 'LeftToeBase',
    'Bone.007_Armature': 'RightUpLeg', 'Bone.008_Armature': 'RightLeg',
    'Bone.009_Armature': 'RightFoot', 'Bone.010_Armature': 'RightToeBase',
    'Bone.011_Armature': 'Spine', 'Bone.012_Armature': 'Spine1',
    'Bone.028_Armature': 'Spine2', 'Bone.013_Armature': 'Neck', 'Bone.014_Armature': 'Head',
    'Bone.015_Armature': 'LeftShoulder', 'Bone.016_Armature': 'LeftArm',
    'Bone.017_Armature': 'LeftForeArm', 'Bone.019_Armature': 'LeftHand',
    'Bone.021_Armature': 'RightShoulder', 'Bone.022_Armature': 'RightArm',
    'Bone.023_Armature': 'RightForeArm', 'Bone.024_Armature': 'RightHand',
}
for old, new in mapping.items():
    rig.data.bones[old].name = new

def aim(name, world_direction):
    bpy.context.view_layer.update()
    bone = rig.pose.bones[name]
    current = (rig.matrix_world.to_3x3() @ (bone.tail - bone.head)).normalized()
    delta = current.rotation_difference(Vector(world_direction).normalized())
    local_delta = rig.matrix_world.to_quaternion().inverted() @ delta @ rig.matrix_world.to_quaternion()
    matrix = local_delta.to_matrix().to_4x4() @ bone.matrix
    matrix.translation = bone.matrix.translation
    bone.matrix = matrix
    bpy.context.view_layer.update()

# The source faces -X in Blender. A neutral T bind removes the source idle
# posture from subsequent mocap rotations; this avoids double-bending the arms.
for name in ['Spine', 'Spine1', 'Spine2', 'Neck', 'Head']:
    aim(name, (0, 0, 1))
for side, sign in [('Left', -1), ('Right', 1)]:
    for part in ['Shoulder', 'Arm', 'ForeArm', 'Hand']:
        aim(side + part, (0, sign, 0))
    for part in ['UpLeg', 'Leg']:
        aim(side + part, (0, 0, -1))
    for part in ['Foot', 'ToeBase']:
        aim(side + part, (-1, 0, 0))

# Bake exactly this neutral deformation into the mesh, then make it the bind
# pose. UVs, materials, vertex groups and accessory bones remain intact.
depsgraph = bpy.context.evaluated_depsgraph_get()
for obj in list(bpy.data.objects):
    if obj.type == 'MESH' and any(m.type == 'ARMATURE' for m in obj.modifiers):
        evaluated = obj.evaluated_get(depsgraph)
        obj.data = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=depsgraph)
bpy.context.view_layer.objects.active = rig
rig.select_set(True)
bpy.ops.object.mode_set(mode='POSE')
bpy.ops.pose.armature_apply(selected=False)
bpy.ops.object.mode_set(mode='OBJECT')
bpy.context.view_layer.update()
attached_world = [(o, o.matrix_world.copy()) for o in bpy.data.objects if o.parent_type == 'BONE']
bpy.ops.object.mode_set(mode='EDIT')
# The source's root pivot is below the pelvis. Place the dance hips at the
# actual pelvis without moving the children or their skin at rest.
hips = rig.data.edit_bones['Hips']
hips.head = rig.data.edit_bones['Spine'].head.copy()
hips.tail = hips.head + Vector((0, .2, 0))
bpy.ops.object.mode_set(mode='OBJECT')
bpy.context.view_layer.update()
for obj, matrix in attached_world:
    obj.matrix_world = matrix
bpy.context.view_layer.update()

# Gentle original rest motion for quiet passages; the dance clips are installed
# by the app. Key every bone so quiet blends also restore hair/accessory poses.
for side, sign in [('Left', -1), ('Right', 1)]:
    aim(side + 'Arm', (0, sign * .2, -1))
    aim(side + 'ForeArm', (-.06, sign * .12, -1))
for bone in rig.pose.bones:
    bone.rotation_mode = 'QUATERNION'
    bone.keyframe_insert('rotation_quaternion', frame=1)
    bone.keyframe_insert('rotation_quaternion', frame=61)
    bone.keyframe_insert('rotation_quaternion', frame=31)
chest = rig.pose.bones['Spine2']
from mathutils import Quaternion
chest.rotation_quaternion = chest.rotation_quaternion @ Quaternion((1, 0, 0), .014)
chest.keyframe_insert('rotation_quaternion', frame=31)
rig.animation_data.action.name = 'Chibi breathing'
bpy.context.scene.render.fps = 30
bpy.context.scene.frame_start = 1
bpy.context.scene.frame_end = 61
bpy.context.scene.frame_set(1)

root = bpy.data.objects['Sketchfab_model']
root.matrix_world = Matrix.Rotation(math.pi / 2, 4, 'Z') @ root.matrix_world
bpy.context.view_layer.update()
bpy.ops.object.select_all(action='DESELECT')
for obj in bpy.data.objects:
    if obj.name not in ['Icosphere', 'Lamp', 'Lamp.001']:
        obj.select_set(True)
bpy.ops.export_scene.gltf(filepath=str(ROOT / 'assets/public/models/chibi-dance.glb'), export_format='GLB', use_selection=True, export_animations=True, export_animation_mode='ACTIONS', export_yup=True, export_skins=True, export_extras=True)
print('Prepared Chibi rig:', len(mapping), 'mapped body joints')
