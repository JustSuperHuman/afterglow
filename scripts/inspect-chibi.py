import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=r'F:\JustSomethin\assets\public\models\chibi-idle.glb')
for o in bpy.data.objects:
 print(o.name,o.type,'parent',o.parent.name if o.parent else None,'rot',tuple(o.rotation_euler),'scale',tuple(o.scale))
 if o.type=='MESH':print('MODIFIERS',[(m.name,m.type) for m in o.modifiers], 'v',len(o.data.vertices),'bounds', [tuple(round(v,3) for v in p) for p in o.bound_box])
