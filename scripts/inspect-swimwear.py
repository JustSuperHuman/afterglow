import bpy, json, math
from pathlib import Path
from mathutils import Vector
ROOT = Path(__file__).resolve().parent.parent
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(ROOT / 'assets/reference/white-swimwear/original.glb'))
mesh = next(o for o in bpy.data.objects if o.type == 'MESH')
bpy.context.view_layer.objects.active = mesh
mesh.select_set(True)
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
coords = [v.co for v in mesh.data.vertices]
low = Vector(tuple(min(v[i] for v in coords) for i in range(3)))
high = Vector(tuple(max(v[i] for v in coords) for i in range(3)))
print('BOUNDING BOX', list(low), list(high), 'vertices',len(coords),'polygons',len(mesh.data.polygons))
center = (low+high)/2
scene=bpy.context.scene
scene.render.engine='CYCLES'; scene.cycles.samples=16
scene.render.resolution_x=700; scene.render.resolution_y=950; scene.render.resolution_percentage=100
scene.world=bpy.data.worlds.new('Studio'); scene.world.color=(.25,.25,.25)
for pos,power,size in [((2,-4,4),600,4),((-3,-1,2),400,3),((1,3,3),500,3)]:
 bpy.ops.object.light_add(type='AREA',location=pos); bpy.context.object.data.energy=power; bpy.context.object.data.shape='DISK'; bpy.context.object.data.size=size
 bpy.context.object.rotation_euler=(center-bpy.context.object.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.object.camera_add(); scene.camera=bpy.context.object
scene.camera.data.type='ORTHO'; scene.camera.data.ortho_scale=(high.z-low.z)*1.2
for name,axis in [('front',(0,-4,0)),('back',(0,4,0)),('side',(4,0,0))]:
 scene.camera.location=center+Vector(axis)
 scene.camera.rotation_euler=(center-scene.camera.location).to_track_quat('-Z','Y').to_euler()
 scene.render.filepath=str(ROOT/f'artifacts/swimwear-{name}.png'); bpy.ops.render.render(write_still=True)
bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'assets/reference/white-swimwear/inspection.blend'))
