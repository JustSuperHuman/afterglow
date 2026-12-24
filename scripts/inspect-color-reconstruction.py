"""Headless donor alignment and geometry inspection, without touching live assets."""
import argparse
import bpy
import json
import math
import numpy as np
import sys
from pathlib import Path
from mathutils import Vector, Matrix

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/color-reconstruction'
parser=argparse.ArgumentParser();parser.add_argument('character');parser.add_argument('--sculpt',action='store_true');args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
character=args.character
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(ROOT/'assets/public/models'/f'{character}.glb'))
original=set(bpy.context.scene.objects)
rig=next(o for o in original if o.type=='ARMATURE')
body=next(o for o in original if o.type=='MESH' and 'Body' in o.name)
source={o.name:{'vertices':len(o.data.vertices),'materials':[m.name for m in o.data.materials],
               'bounds':[list(o.matrix_world@Vector(c)) for c in o.bound_box]} for o in original if o.type=='MESH'}
bone={b.name:{'head':list(rig.matrix_world@b.head_local),'tail':list(rig.matrix_world@b.tail_local)} for b in rig.data.bones}
if args.sculpt:bpy.ops.import_scene.gltf(filepath=str(OUT/character/'tripo-sculpt.glb'))
else:bpy.ops.import_scene.fbx(filepath=str(OUT/character/'tripo-donor.fbx'))
donors=[o for o in bpy.context.scene.objects if o not in original and o.type=='MESH']
for o in original:o.hide_render=True
bpy.ops.object.select_all(action='DESELECT')
for o in donors:o.select_set(True)
bpy.context.view_layer.objects.active=donors[0];bpy.ops.object.join()
donor=donors[0];donor.name='Tripo shoulder donor'
bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
p=np.array([v.co[:] for v in donor.data.vertices]);span=np.ptp(p,axis=0)
if span[1]>span[0]:
    rotation=Matrix.Rotation(-math.pi/2,4,'Z')
    for v in donor.data.vertices:v.co=rotation@v.co
p=np.array([v.co[:] for v in donor.data.vertices]);lo=p.min(0);hi=p.max(0)
source_points=np.concatenate([np.array([o.matrix_world@Vector(c) for c in o.bound_box]) for o in original if o.type=='MESH' and o.name in ['Body','Head','Hair','Headband']])
src_lo=source_points.min(0);src_hi=source_points.max(0)
scale=(src_hi[2]-src_lo[2])/(hi[2]-lo[2]);p=(p-np.array([(hi[0]+lo[0])/2,(hi[1]+lo[1])/2,lo[2]]))*scale
p[:,0]*=(src_hi[0]-src_lo[0])/np.ptp(p[:,0])
arm_z=np.median([v[2] for v in p if .32<abs(v[0])<.55])
target_arm_z=np.mean([bone[n]['head'][2] for n in ['LeftArm','RightArm']])
p[:,2]+=target_arm_z-arm_z
donor.data.vertices.foreach_set('co',p.ravel());donor.data.update()
report={'character':character,'source':source,'bones':bone,'donor':{'vertices':len(p),'polygons':len(donor.data.polygons),'bounds':[p.min(0).tolist(),p.max(0).tolist()],
       'materials':[m.name for m in donor.data.materials],'heightScale':scale,'armZCorrection':float(target_arm_z-arm_z)}}
(OUT/character/('alignment-sculpt.json' if args.sculpt else 'alignment.json')).write_text(json.dumps(report,indent=2))
scene=bpy.context.scene;scene.render.engine='BLENDER_WORKBENCH';scene.display.shading.light='STUDIO'
scene.display.shading.color_type='SINGLE';scene.display.shading.single_color=(.58,.61,.66);scene.display.shading.show_cavity=True
scene.render.resolution_x=1400;scene.render.resolution_y=1000;scene.render.resolution_percentage=100
data=bpy.data.cameras.new('Donor inspection');data.type='ORTHO';data.ortho_scale=1.45
camera=bpy.data.objects.new('Donor inspection',data);scene.collection.objects.link(camera);scene.camera=camera
target=Vector((0,0,1.3))
for view,offset in [('front',(0,-5,.05)),('back',(0,5,.05)),('oblique',(3,-5,.1))]:
    camera.location=target+Vector(offset);camera.rotation_euler=(target-camera.location).to_track_quat('-Z','Y').to_euler()
    scene.render.filepath=str(OUT/character/f'donor-{view}.png');bpy.ops.render.render(write_still=True)
# This is an intermediate working file. The original .blend and live GLB are never saved.
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/character/('aligned-sculpt.blend' if args.sculpt else 'aligned.blend')),compress=True)
print('ALIGNMENT_READY',json.dumps(report['donor']),flush=True)
