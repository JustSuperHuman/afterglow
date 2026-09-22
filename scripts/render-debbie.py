import bpy, sys, math
from pathlib import Path
from mathutils import Vector
ROOT=Path(__file__).resolve().parent.parent
mode=sys.argv[sys.argv.index('--')+1] if '--' in sys.argv else 'rigged'
bpy.ops.wm.open_mainfile(filepath=str(ROOT/'assets/reference/debbie/debbie-dance.blend'))
mesh=next(o for o in bpy.data.objects if o.type=='MESH');rig=next(o for o in bpy.data.objects if o.type=='ARMATURE')
for o in list(bpy.data.objects):
 if o.type not in ['MESH','ARMATURE']: bpy.data.objects.remove(o,do_unlink=True)
scene=bpy.context.scene; scene.frame_set(1)
scene.render.engine='CYCLES';scene.cycles.samples=48;scene.cycles.use_denoising=True;scene.view_settings.view_transform="AgX";scene.view_settings.look="AgX - Medium High Contrast";scene.view_settings.exposure=-1.2
scene.render.resolution_x=450;scene.render.resolution_y=600;scene.render.resolution_percentage=100
scene.world=bpy.data.worlds.new('Studio');scene.world.color=(.3,.3,.3)
center=Vector((0,0,.84))
for pos,power in [((2,-4,4),600),((-3,-1,2),400),((1,3,3),500)]:
 bpy.ops.object.light_add(type='AREA',location=pos);bpy.context.object.data.energy=power;bpy.context.object.data.size=4
 bpy.context.object.rotation_euler=(center-bpy.context.object.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.object.camera_add();scene.camera=bpy.context.object;scene.camera.data.type='ORTHO';scene.camera.data.ortho_scale=1.85
for name,axis in [('front',(0,-4,0))]:
 scene.camera.location=center+Vector(axis);scene.camera.rotation_euler=(center-scene.camera.location).to_track_quat('-Z','Y').to_euler()
 scene.render.filepath=str(ROOT/'assets/public/models/thumbs/debbie.png');bpy.ops.render.render(write_still=True)
