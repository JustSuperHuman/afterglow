"""Render historical Mr. Color files without changing their geometry or files."""
import bpy
import hashlib
import json
import math
import sys
from pathlib import Path
from mathutils import Vector

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/mr-color-history'
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'assets/characters/shared/production-rig/scripts'))
from hugh_rig_cc import Rig

versions=[
    ('v1','Original production body',ROOT/'assets/characters/shared/mr-color-v1/mc_model_tex.blend'),
    ('early-v2','October 6 dressed v2, before toe/arm changes',ROOT/'assets/characters/mr-color/model/mrcolor_v2_acc.pre-toes.blend'),
    ('pre-armpit','October 13, before armpit changes',Path('F:/X-Followers/characters/mr-color/model/mrcolor_v2_acc.pre-armpit.blend')),
    ('pre-armbulk','October 13, before arm enlargement',Path('F:/X-Followers/characters/mr-color/model/mrcolor_v2_acc.pre-armbulk.blend')),
    ('current','October 15 production handoff',Path('F:/Color-Models/mr-color/model/mrcolor_v2_acc.blend')),
]
report=[]
for name,label,filename in versions:
    bpy.ops.wm.open_mainfile(filepath=str(filename),load_ui=False,use_scripts=False)
    scene=bpy.context.scene
    arm=bpy.data.objects['DanRig'];arm.animation_data_clear();arm.data.pose_position='POSE'
    for bone in arm.pose.bones:bone.matrix_basis.identity()
    for obj in scene.objects:
        if obj.type=='MESH':
            for modifier in obj.modifiers:
                if modifier.type=='MULTIRES':modifier.levels=2
                if modifier.type=='PARTICLE_SYSTEM':modifier.show_render=modifier.show_viewport=False
    bpy.context.view_layer.update()
    source_hash=hashlib.file_digest(filename.open('rb'),'sha256').hexdigest()
    solver=Rig(arm)
    data=bpy.data.cameras.new('History camera');camera=bpy.data.objects.new('History camera',data)
    scene.collection.objects.link(camera);scene.camera=camera;data.type='ORTHO';data.ortho_scale=1.95
    scene.render.engine='BLENDER_WORKBENCH'
    scene.display.shading.light='STUDIO';scene.display.shading.color_type='SINGLE';scene.display.shading.single_color=(.54,.58,.63)
    scene.display.shading.show_cavity=True;scene.display.shading.cavity_type='BOTH';scene.display.shading.show_shadows=True
    scene.render.resolution_x=1200;scene.render.resolution_y=950;scene.render.resolution_percentage=100
    shots=[]
    for frame,(pose,angle) in enumerate([('rest',None),('raised90',90),('raised135',135),('overhead',165)],1):
        if angle is None:arm.data.pose_position='REST'
        else:
            arm.data.pose_position='POSE';p=solver.new_pose()
            for side,sign in [('Left',1),('Right',-1)]:
                direction=Vector((sign*math.sin(math.radians(angle)),0,-math.cos(math.radians(angle))))
                shoulder=solver.rest['CC_Base_'+('L' if side=='Left' else 'R')+'_Upperarm'][1]
                wrist=shoulder+direction*(solver.L[side+'upper']+solver.L[side+'fore'])*.999
                p.arm_ik(side,wrist,Vector((0,-1,0)))
                p.hand(side,direction,Vector((0,-1,0)))
            solver.key(p,frame);scene.frame_set(frame)
        bpy.context.view_layer.update()
        target=Vector((0,0,1.22))
        for view,offset in [('front',Vector((0,-5,.35))),('oblique',Vector((3,-5,.35)))]:
            camera.location=target+offset
            camera.rotation_euler=(target-camera.location).to_track_quat('-Z','Y').to_euler()
            file=OUT/f'{name}-{pose}-{view}.png';scene.render.filepath=str(file)
            bpy.ops.render.render(write_still=True)
            shots.append({'pose':pose,'view':view,'file':str(file.relative_to(ROOT))})
    record={'id':name,'label':label,'file':str(filename),'sha256':source_hash,
            'bytes':filename.stat().st_size,'shots':shots}
    report.append(record)
    (OUT/'versions.json').write_text(json.dumps(report,indent=2))
    print('HISTORY_REVIEW',name,str(filename),flush=True)
print('HISTORY_COMPLETE',len(report),flush=True)
