import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=r'F:\JustSomethin\assets\public\models\chibi-idle.glb')
o=next(o for o in bpy.data.objects if o.type=='ARMATURE')
print('BEFORE',o.matrix_world)
bpy.context.view_layer.update()
print('AFTER',o.matrix_world)
print('ROOT',bpy.data.objects['Sketchfab_model'].matrix_world)
