import bpy,json
from pathlib import Path
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=r'F:\JustSomethin\assets\public\models\amy.glb')
rig=next(o for o in bpy.data.objects if o.type=='ARMATURE')
for b in rig.data.bones:
 if 'Hand' in b.name: print(b.name, list(rig.matrix_world@b.head_local),list(rig.matrix_world@b.tail_local))
for o in bpy.data.objects:
 if o.type=='MESH': print('MESH',o.name,len(o.data.vertices),[m.name for m in o.data.materials])
bpy.ops.wm.save_as_mainfile(filepath=r'F:\JustSomethin\assets\reference\white-swimwear\hand-donor.blend')
