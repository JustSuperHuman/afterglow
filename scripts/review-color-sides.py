"""Independent neutral-studio side review; never writes the input model.

Blender --background --disable-autoexec --python-exit-code 1 --python
scripts/review-color-sides.py -- --model PATH --label NAME [--albedo]
"""
import argparse
import bpy
import hashlib
import json
import math
import numpy as np
import sys
from pathlib import Path
from mathutils import Matrix, Vector

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--model',type=Path,required=True)
parser.add_argument('--label',required=True)
parser.add_argument('--albedo',action='store_true')
parser.add_argument('--clay',action='store_true')
parser.add_argument('--no-correctives',action='store_true')
parser.add_argument('--recalculate-normals',action='store_true')
parser.add_argument('--welded-normals',action='store_true')
parser.add_argument('--poses',default='tpose,lowered,y,overhead')
parser.add_argument('--views',default='front,back,left,right,left45,right45')
parser.add_argument('--samples',type=int,default=12)
args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
if any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.label):
    raise RuntimeError('Label must be a simple directory name')
source=args.model.resolve()
output=ROOT/'artifacts/color-side-repair/review'/args.label
output.mkdir(parents=True,exist_ok=True)
source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
if source.suffix.lower()=='.blend':
    bpy.ops.wm.open_mainfile(filepath=str(source),load_ui=False,use_scripts=False)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
scene=bpy.context.scene
rigs=[o for o in scene.objects if o.type=='ARMATURE']
rig=max(rigs,key=lambda o:len(o.data.bones))
for obj in scene.objects:
    if obj.type=='MESH':
        if obj.name=='Icosphere':obj.hide_render=True
        for modifier in obj.modifiers:
            if modifier.type=='PARTICLE_SYSTEM':modifier.show_render=False
            if modifier.type=='MULTIRES':modifier.levels=modifier.render_levels=min(2,modifier.render_levels)
        if obj.data.shape_keys:
            for key in obj.data.shape_keys.key_blocks[1:]:key.value=0
        if args.welded_normals and obj.name=='Body':
            mesh=obj.data
            if mesh.shape_keys:
                xyz=np.array([v.co[:] for v in mesh.shape_keys.key_blocks[0].data])
                mesh.vertices.foreach_set('co',xyz.ravel())
            else:xyz=np.array([v.co[:] for v in mesh.vertices])
            mesh.normals_split_custom_set([(0,0,0)]*len(mesh.loops));mesh.update()
            _,weld=np.unique(np.round(xyz,4),axis=0,return_inverse=True)
            loop_vertex=np.array([loop.vertex_index for loop in mesh.loops])
            normals=np.array([normal.vector[:] for normal in mesh.corner_normals])
            sums=np.zeros((weld.max()+1,3));np.add.at(sums,weld[loop_vertex],normals)
            sums/=np.maximum(np.linalg.norm(sums,axis=1),1e-8)[:,None]
            mesh.normals_split_custom_set(sums[weld[loop_vertex]].tolist());mesh.update()
        elif args.recalculate_normals and obj.data.has_custom_normals:
            obj.data.normals_split_custom_set([(0,0,0)]*len(obj.data.loops))
rig.animation_data_clear()
rig.data.pose_position='POSE'
for bone in rig.pose.bones:bone.matrix_basis.identity()
bpy.context.view_layer.update()
canonical={''.join(c for c in b.name.lower() if c.isalnum()):b.name for b in rig.data.bones}
def bone_name(side,part):
    names={'arm':[side+'Arm','CC_Base_'+('L' if side=='Left' else 'R')+'_Upperarm'],
           'forearm':[side+'ForeArm','CC_Base_'+('L' if side=='Left' else 'R')+'_Forearm'],
           'hand':[side+'Hand','CC_Base_'+('L' if side=='Left' else 'R')+'_Hand']}[part]
    return next(name for name in names if name in rig.data.bones)
source_solver=None
if source.suffix.lower()=='.blend' and rig.name=='DanRig':
    sys.path.insert(0,str(ROOT/'assets/characters/shared/production-rig/scripts'))
    from hugh_rig_cc import Rig
    source_solver=Rig(rig)
for obj in list(scene.objects):
    if obj.type in {'LIGHT','CAMERA'}:bpy.data.objects.remove(obj,do_unlink=True)

if args.albedo:
    for material in bpy.data.materials:
        if not material.use_nodes:continue
        shader=next((node for node in material.node_tree.nodes if node.type=='BSDF_PRINCIPLED'),None)
        target=next((node for node in material.node_tree.nodes if node.type=='OUTPUT_MATERIAL' and node.is_active_output),None)
        if not shader or not target:continue
        emission=material.node_tree.nodes.new('ShaderNodeEmission')
        color=shader.inputs['Base Color']
        if color.is_linked:material.node_tree.links.new(color.links[0].from_socket,emission.inputs['Color'])
        else:emission.inputs['Color'].default_value=color.default_value
        material.node_tree.links.new(emission.outputs[0],target.inputs['Surface'])
else:
    # Review texture placement with broad light, without legacy glossy shaders
    # blowing skin detail out to white. The input is never saved.
    for material in bpy.data.materials:
        if not material.use_nodes:continue
        shader=next((node for node in material.node_tree.nodes if node.type=='BSDF_PRINCIPLED'),None)
        if shader:
            if args.clay:
                for socket_name in ['Base Color','Normal']:
                    for link in list(shader.inputs[socket_name].links):material.node_tree.links.remove(link)
                shader.inputs['Base Color'].default_value=(.42,.45,.49,1)
            shader.inputs['Roughness'].default_value=.75
            shader.inputs['Metallic'].default_value=0
            shader.inputs['Coat Weight'].default_value=0

scene.render.engine='CYCLES'
scene.cycles.device='CPU';scene.cycles.samples=args.samples;scene.cycles.use_denoising=not args.albedo
scene.render.resolution_x=1200;scene.render.resolution_y=1200;scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.render.film_transparent=False
scene.view_settings.view_transform='Standard'
scene.view_settings.look='None'
scene.view_settings.exposure=0;scene.view_settings.gamma=1
scene.world=bpy.data.worlds.new('Neutral review world');scene.world.use_nodes=True
scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.8,.8,.8,1)
scene.world.node_tree.nodes['Background'].inputs[1].default_value=.45
for name,location,power,size in [('Key',(-3,-4,4),250,5),('Fill',(3,-2,3),180,5),('Back',(0,4,4),220,5)]:
    data=bpy.data.lights.new(name,'AREA');data.energy=power;data.shape='DISK';data.size=size
    obj=bpy.data.objects.new(name,data);scene.collection.objects.link(obj);obj.location=location
    obj.rotation_euler=(Vector((0,0,1.2))-obj.location).to_track_quat('-Z','Y').to_euler()
data=bpy.data.cameras.new('Independent side review');data.type='ORTHO';data.ortho_scale=1.75
camera=bpy.data.objects.new('Independent side review',data);scene.collection.objects.link(camera);scene.camera=camera
target=Vector((0,0,1.2))
views={'front':(0,-5,.02),'back':(0,5,.02),'left':(5,0,.02),'right':(-5,0,.02),'left45':(4,-4,.02),'right45':(-4,-4,.02)}
poses={'tpose':0,'lowered':-65,'y':55,'overhead':85}
manifest={'input':str(source),'sha256':source_hash,'albedoOnly':args.albedo,'clay':args.clay,'views':[]}
for frame,pose in enumerate(args.poses.split(','),1):
    angle=poses[pose]
    for bone in rig.pose.bones:bone.matrix_basis.identity()
    for obj in scene.objects:
        if obj.type=='MESH' and obj.data.shape_keys:
            for key in obj.data.shape_keys.key_blocks[1:]:key.value=0
    bpy.context.view_layer.update()
    if source_solver:
        p=source_solver.new_pose()
        from_down=math.radians(angle+90)
        for side,sign in [('Left',1),('Right',-1)]:
            direction=Vector((sign*math.sin(from_down),0,-math.cos(from_down)))
            shoulder=source_solver.rest['CC_Base_'+('L' if side=='Left' else 'R')+'_Upperarm'][1]
            wrist=shoulder+direction*(source_solver.L[side+'upper']+source_solver.L[side+'fore'])*.999
            p.arm_ik(side,wrist,Vector((0,-1,0)));p.hand(side,direction,Vector((0,-1,0)))
        source_solver.key(p,frame);scene.frame_set(frame)
    else:
        for side,sign in [('Left',1),('Right',-1)]:
            name=bone_name(side,'arm');child=bone_name(side,'forearm')
            current=(rig.matrix_world@rig.pose.bones[child].matrix).translation-(rig.matrix_world@rig.pose.bones[name].matrix).translation
            direction=Vector((sign*math.cos(math.radians(angle)),0,math.sin(math.radians(angle))))
            rotation=current.normalized().rotation_difference(direction)
            bone=rig.pose.bones[name];world=rig.matrix_world@bone.matrix;position=world.translation.copy()
            world=rotation.to_matrix().to_4x4()@world;world.translation=position;bone.matrix=rig.matrix_world.inverted()@world
            bpy.context.view_layer.update()
        for obj in scene.objects:
            if obj.type!='MESH' or not obj.data.shape_keys:continue
            for side in ['Left','Right']:
                key=obj.data.shape_keys.key_blocks.get('ArmRaise'+side)
                if key and not args.no_correctives:
                    raised=float(obj.get('afterglow_arm_raise_degrees_'+side.lower(),45))
                    t=max(0,min(1,angle/raised));key.value=t*t*(3-2*t)
    bpy.context.view_layer.update()
    for view in args.views.split(','):
        camera.location=target+Vector(views[view]);camera.rotation_euler=(target-camera.location).to_track_quat('-Z','Y').to_euler()
        path=output/f'{pose}-{view}.png';scene.render.filepath=str(path);bpy.ops.render.render(write_still=True)
        manifest['views'].append({'pose':pose,'view':view,'file':str(path)})
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('POSE_REVIEWED',args.label,pose,flush=True)
if hashlib.sha256(source.read_bytes()).hexdigest()!=source_hash:raise RuntimeError('Input model changed during review')
print('SIDE_REVIEW_READY',str(output),flush=True)
