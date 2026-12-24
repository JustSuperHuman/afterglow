"""Solve shoulder correctives against a posed clean guide on the original UV cage."""
import bpy
import json
import math
import numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
from mathutils.bvhtree import BVHTree

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/color-side-repair'
folder=OUT/'mr-color'
bpy.ops.wm.open_mainfile(filepath=str(folder/'geometry-fitted.blend'),load_ui=False,use_scripts=False)
body=bpy.data.objects['Body'];mesh=body.data
rig=next(m.object for m in body.modifiers if m.type=='ARMATURE')
objects=set(bpy.context.scene.objects)
points=np.array([body.matrix_world@v.co for v in mesh.shape_keys.key_blocks[0].data])
heads={b.name:rig.matrix_world@b.head_local for b in rig.data.bones}
edges=np.array([edge.vertices[:] for edge in mesh.edges],dtype=np.int32)
degree=np.maximum(1,np.bincount(edges.ravel(),minlength=len(points)))
_,weld=np.unique(np.round(points,6),axis=0,return_inverse=True);counts=np.bincount(weld)

def smooth(a,b,x):
    t=np.clip((x-a)/(b-a),0,1);return t*t*(3-2*t)

# The donor only guides the torso attachment. Restore the already-verified
# anatomical humerus weights outside the shoulder instead of blending the ribs
# into the biceps, which can collapse arm depth in a twisting dance.
with bpy.data.libraries.load(str(folder/'merged.blend'),link=False) as (available,requested):
    requested.objects=['Body']
verified=requested.objects[0]
verified_names={group.index:group.name for group in verified.vertex_groups}
target_groups={group.name:group.index for group in body.vertex_groups}
restore=smooth(.225,.285,np.abs(points[:,0]))*smooth(1.30,1.37,points[:,2])*(1-smooth(1.57,1.62,points[:,2]))
for index in np.flatnonzero(restore>.0001):
    index=int(index);vertex=mesh.vertices[index]
    old={group.group:group.weight for group in vertex.groups}
    source={target_groups[verified_names[group.group]]:group.weight for group in verified.data.vertices[index].groups if verified_names[group.group] in target_groups}
    factor=float(restore[index])
    values=sorted(((slot,(1-factor)*old.get(slot,0)+factor*source.get(slot,0)) for slot in set(old)|set(source)),key=lambda pair:-pair[1])[:4]
    total=sum(value for _,value in values)
    for group in list(vertex.groups):body.vertex_groups[group.group].remove([index])
    for slot,value in values:
        if value>1e-7:body.vertex_groups[slot].add([index],value/total,'REPLACE')
bpy.data.objects.remove(verified,do_unlink=True)

# Smooth the newly combined shoulder skin field, including UV seam duplicates.
mask=smooth(.065,.14,np.abs(points[:,0]))*(1-smooth(.225,.28,np.abs(points[:,0])))*smooth(1.22,1.31,points[:,2])*(1-smooth(1.54,1.58,points[:,2]))
names=[group.name for group in body.vertex_groups]
allowed={'Hips','Spine','Spine1','Spine2','Neck','Head'}
for side in ['Left','Right']:
    allowed.update(side+part for part in ['Shoulder','Arm','ForeArm'])
    allowed.update('CC_Base_'+('L' if side=='Left' else 'R')+'_'+part for part in ['ElbowShareBone','ForearmTwist01','ForearmTwist02','UpperarmTwist01','UpperarmTwist02'])
slots=[index for index,name in enumerate(names) if name in allowed]
column={slot:i for i,slot in enumerate(slots)}
skin=np.zeros((len(points),len(slots)))
for vertex in mesh.vertices:
    for group in vertex.groups:
        if group.group in column:skin[vertex.index,column[group.group]]=group.weight
for _ in range(24):
    sums=np.zeros_like(skin);np.add.at(sums,edges[:,0],skin[edges[:,1]]);np.add.at(sums,edges[:,1],skin[edges[:,0]])
    averaged=sums/degree[:,None]
    skin+=((averaged-skin)*.45)*mask[:,None]
    welded=np.zeros((len(counts),len(slots)));np.add.at(welded,weld,skin);skin=(welded/counts[:,None])[weld]
for index in np.flatnonzero(mask>.001):
    index=int(index);vertex=mesh.vertices[index]
    choices=np.argsort(skin[index])[-4:];total=skin[index,choices].sum()
    for group in list(vertex.groups):body.vertex_groups[group.group].remove([index])
    for choice in choices:
        if skin[index,choice]>1e-7:body.vertex_groups[slots[choice]].add([index],float(skin[index,choice]/total),'REPLACE')

bpy.ops.import_scene.gltf(filepath=str(ROOT/'artifacts/color-reconstruction/models/mr-color.glb'))
guide=next(o for o in bpy.context.scene.objects if o not in objects and o.type=='MESH' and o.name.startswith('Body'))
guide_rig=next(m.object for m in guide.modifiers if m.type=='ARMATURE')
rest={bone.name:rig.matrix_world@bone.matrix_local for bone in rig.data.bones}

def set_pose(target,side,sign,degrees):
    for bone in target.pose.bones:bone.matrix_basis.identity()
    bpy.context.view_layer.update()
    bone=target.pose.bones[side+'Arm'];world=target.matrix_world@bone.matrix;position=world.translation.copy()
    world=Matrix.Rotation(-sign*math.radians(degrees),4,'Y')@world;world.translation=position
    bone.matrix=target.matrix_world.inverted()@world;bpy.context.view_layer.update()

report={}
for side,sign in [('Left',1),('Right',-1)]:
    for obj in [body,guide]:
        if obj.data.shape_keys:
            for key in obj.data.shape_keys.key_blocks[1:]:key.value=0
    angle=55.
    set_pose(rig,side,sign,angle);set_pose(guide_rig,side,sign,angle)
    evaluated=guide.evaluated_get(bpy.context.evaluated_depsgraph_get());target=evaluated.to_mesh()
    target.calc_loop_triangles()
    target_points=[evaluated.matrix_world@vertex.co for vertex in target.vertices]
    tree=BVHTree.FromPolygons(target_points,[tuple(tri.vertices) for tri in target.loop_triangles],all_triangles=True)
    matrices={name:np.array(rig.matrix_world@rig.pose.bones[name].matrix@rest[name].inverted()) for name in names if name in rest}
    amount=smooth(.065,.14,points[:,0]*sign)*(1-smooth(.225,.275,points[:,0]*sign))*smooth(1.24,1.32,points[:,2])*(1-smooth(1.54,1.58,points[:,2]))
    correction=np.zeros_like(points)
    for index in np.flatnonzero(amount>.0001):
        index=int(index);matrix=np.zeros((4,4))
        for group in mesh.vertices[index].groups:
            if names[group.group] in matrices:matrix+=matrices[names[group.group]]*group.weight
        posed=(matrix@np.append(points[index],1))[:3]
        location,normal,face,distance=tree.find_nearest(Vector(posed))
        if location is None:continue
        change=np.array(location)-posed
        distance=np.linalg.norm(change)
        if distance>.065:change*=.065/distance
        correction[index]=np.linalg.solve(matrix[:3,:3],change)*amount[index]
    for _ in range(24):
        sums=np.zeros_like(correction);np.add.at(sums,edges[:,0],correction[edges[:,1]]);np.add.at(sums,edges[:,1],correction[edges[:,0]])
        correction=(correction*.65+(sums/degree[:,None])*.35)*(amount>0)[:,None]
        welded=np.zeros((len(counts),3));np.add.at(welded,weld,correction);correction=(welded/counts[:,None])[weld]
    key=mesh.shape_keys.key_blocks['ArmRaise'+side]
    inverse=body.matrix_world.inverted()
    key.data.foreach_set('co',np.array([inverse@Vector(value) for value in points+correction]).ravel());key.value=0
    assert np.max(np.linalg.norm(correction[amount==0],axis=1))<.00001,'Corrective moved skin outside its support'
    body['afterglow_arm_raise_degrees_'+side.lower()]=angle
    evaluated.to_mesh_clear()
    report[side]={'solveElevation':angle,'vertices':int((np.linalg.norm(correction,axis=1)>.0001).sum()),'maxDisplacement':float(np.linalg.norm(correction,axis=1).max())}
for obj in list(bpy.context.scene.objects):
    if obj not in objects:bpy.data.objects.remove(obj,do_unlink=True)
for bone in rig.pose.bones:bone.matrix_basis.identity()
bpy.context.view_layer.update()
bpy.ops.wm.save_as_mainfile(filepath=str(folder/'geometry-fitted.blend'),compress=True)
(folder/'posed-surface-report.json').write_text(json.dumps(report,indent=2))
print('POSE_SURFACE_REFIT',json.dumps(report),flush=True)
