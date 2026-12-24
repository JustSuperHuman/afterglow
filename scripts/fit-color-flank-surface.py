"""Fit the original UV surface to the clean torso envelope without replacing it."""
import argparse
import bpy
import hashlib
import json
import numpy as np
import sys
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--input',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--guide',type=Path,default=ROOT/'artifacts/color-reconstruction/models/mr-color.glb')
args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
bpy.ops.wm.open_mainfile(filepath=str(args.input.resolve()),load_ui=False,use_scripts=False)
body=bpy.data.objects['Body'];mesh=body.data
rig=next(m.object for m in body.modifiers if m.type=='ARMATURE')
original_objects=set(bpy.context.scene.objects)
export_objects=[o for o in original_objects if o.type=='MESH' and o.name!='Icosphere' and any(m.type=='ARMATURE' and m.object==rig for m in o.modifiers)]
uv_before=np.array([loop.uv[:] for loop in mesh.uv_layers.active.data],dtype=np.float32)
slots_before=np.array([p.material_index for p in mesh.polygons],dtype=np.int32)
heads={b.name:rig.matrix_world@b.head_local for b in rig.data.bones}
for bone in rig.pose.bones:bone.matrix_basis.identity()
for obj in export_objects:
    if obj.data.shape_keys:
        for key in obj.data.shape_keys.key_blocks[1:]:key.value=0
bpy.context.view_layer.update()
bpy.ops.import_scene.gltf(filepath=str(args.guide.resolve()))
guide=next(o for o in bpy.context.scene.objects if o not in original_objects and o.type=='MESH' and o.name.startswith('Body'))
guide.data.calc_loop_triangles()
guide_points=[guide.matrix_world@vertex.co for vertex in guide.data.vertices]
triangles=[tuple(tri.vertices) for tri in guide.data.loop_triangles]
tree=BVHTree.FromPolygons(guide_points,triangles,all_triangles=True)
points=np.array([body.matrix_world@vertex.co for vertex in mesh.shape_keys.key_blocks[0].data])

def smooth(a,b,value):
    t=np.clip((value-a)/(b-a),0,1)
    return t*t*(3-2*t)

used=[set() for _ in mesh.vertices]
for polygon in mesh.polygons:
    for index in polygon.vertices:used[index].add(mesh.materials[polygon.material_index].name.lower())
is_torso=np.array([any('mrcolor body' in name for name in names) for names in used])
is_arm=np.array([any('mrcolor arm' in name for name in names) for names in used])
is_head=np.array([any('mrcolor head' in name for name in names) for names in used])
arm_flank=is_arm*(1-smooth(.24,.31,np.abs(points[:,0])))*(1-smooth(1.405,1.46,points[:,2]))
flank_surface=np.maximum(is_torso.astype(float),arm_flank)
weight=smooth(.065,.145,np.abs(points[:,0]))*smooth(1.105,1.20,points[:,2])*(1-smooth(1.405,1.475,points[:,2]))*flank_surface
weight[is_head]=0
_,weld=np.unique(np.round(points,6),axis=0,return_inverse=True)
counts=np.bincount(weld)
weld_weight=np.zeros(len(counts));np.maximum.at(weld_weight,weld,weight)
weight=weld_weight[weld]
delta=np.zeros_like(points)
for index in np.flatnonzero(weight>.0001):
    point=points[index]
    center=Vector((0,.5*(heads['Spine1'].y+heads['Spine2'].y),point[2]))
    direction=Vector(point)-center;direction.z=0
    if direction.length_squared<1e-9:continue
    location,normal,face,distance=tree.ray_cast(center,direction.normalized(),.6)
    if location is None:continue
    change=np.array(location)-point
    change[2]=0
    magnitude=np.linalg.norm(change)
    if magnitude>.12:change*=.12/magnitude
    delta[index]=change*weight[index]

# Equalize displacement across UV splits and smooth the transition field.
edges=np.array([edge.vertices[:] for edge in mesh.edges],dtype=np.int32)
degree=np.maximum(1,np.bincount(edges.ravel(),minlength=len(points)))
for _ in range(15):
    sums=np.zeros_like(delta)
    np.add.at(sums,edges[:,0],delta[edges[:,1]])
    np.add.at(sums,edges[:,1],delta[edges[:,0]])
    delta=(delta*.7+(sums/degree[:,None])*.3)*(weight>0)[:,None]
    welded=np.zeros((len(counts),3));np.add.at(welded,weld,delta)
    delta=(welded/counts[:,None])[weld]
fitted=points+delta

# The source lat flap also carried arm influences. Match the clean guide's
# continuous body weighting, rather than pulling the ribs upward with the arm.
weight_field=smooth(.065,.13,np.abs(points[:,0]))*smooth(1.105,1.185,points[:,2])*(1-smooth(1.49,1.54,points[:,2]))*flank_surface
field_weld=np.zeros(len(counts));np.maximum.at(field_weld,weld,weight_field)
weight_field=field_weld[weld]
weight_field[is_head]=0
group_map={group.name:group.index for group in body.vertex_groups}
guide_groups={group.index:group.name for group in guide.vertex_groups}
for index in np.flatnonzero(weight_field>.0001):
    index=int(index)
    location,normal,face,distance=tree.find_nearest(Vector(fitted[index]))
    if face is None:continue
    a,b,c=(guide_points[i] for i in triangles[face])
    bary=barycentric_transform(location,a,b,c,Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1)))
    weights={}
    for vertex,amount in zip(triangles[face],bary):
        for group in guide.data.vertices[vertex].groups:
            name=guide_groups[group.group]
            if name in group_map:
                slot=group_map[name];weights[slot]=weights.get(slot,0)+max(0,float(amount))*group.weight
    old={group.group:group.weight for group in mesh.vertices[index].groups}
    blend=float(weight_field[index])
    weights={slot:old.get(slot,0)*(1-blend)+weights.get(slot,0)*blend for slot in set(old)|set(weights)}
    values=sorted(weights.items(),key=lambda pair:-pair[1])[:4]
    total=sum(value for _,value in values)
    for group in list(mesh.vertices[index].groups):body.vertex_groups[group.group].remove([index])
    for slot,value in values:
        if value>1e-7:body.vertex_groups[slot].add([index],value/total,'REPLACE')

inverse=body.matrix_world.inverted()
base_positions=np.array([body.matrix_world@vertex.co for vertex in mesh.shape_keys.key_blocks[0].data])
for key in mesh.shape_keys.key_blocks:
    old_values=np.array([body.matrix_world@vertex.co for vertex in key.data])
    if key.name.startswith('ArmRaise'):
        # Those former deltas were solved against the misshapen lat surface.
        # The clean torso guide is already the raised-arm target here.
        old_values=base_positions+(old_values-base_positions)*(1-weight_field[:,None])
    values=old_values+delta
    local=np.array([inverse@Vector(value) for value in values])
    key.data.foreach_set('co',local.ravel())
for polygon in mesh.polygons:polygon.use_smooth=True
if mesh.has_custom_normals:
    # Recompute normals only on the moved surface; keep the face and ink layout.
    normals=np.array([loop.vector[:] for loop in mesh.corner_normals])
    edited=np.linalg.norm(delta,axis=1)>.00001
    for index,loop in enumerate(mesh.loops):
        if edited[loop.vertex_index]:normals[index]=0
    mesh.normals_split_custom_set(normals.tolist())
mesh.update()
assert np.array_equal(uv_before,np.array([loop.uv[:] for loop in mesh.uv_layers.active.data],dtype=np.float32))
assert np.array_equal(slots_before,np.array([p.material_index for p in mesh.polygons],dtype=np.int32))
body['afterglow_surface_repair']='original UV charts; coherent flank albedo; geometry-only torso fitting'
report={'source':str(args.input),'guide':str(args.guide),'verticesFitted':int((np.linalg.norm(delta,axis=1)>.00001).sum()),
    'maxDisplacementMeters':float(np.linalg.norm(delta,axis=1).max()),'uvSHA256':hashlib.sha256(uv_before.tobytes()).hexdigest(),
    'materialSHA256':hashlib.sha256(slots_before.tobytes()).hexdigest(),'uvAndMaterialSlotsUnchanged':True,
    'guideWeightVertices':int((weight_field>.001).sum()),'staleFlankCorrectivesRemoved':True}
for obj in list(bpy.context.scene.objects):
    if obj not in original_objects:bpy.data.objects.remove(obj,do_unlink=True)
bpy.context.view_layer.update()
args.output.parent.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(args.output.resolve()),compress=True)
models=args.output.parent.parent/'models';models.mkdir(exist_ok=True)
bpy.ops.object.select_all(action='DESELECT');rig.select_set(True)
for obj in export_objects:obj.select_set(True)
bpy.context.view_layer.objects.active=rig
bpy.ops.export_scene.gltf(filepath=str(models/'mr-color.glb'),export_format='GLB',use_selection=True,
    export_animations=False,export_skins=True,export_extras=True,export_def_bones=False,export_apply=False,
    export_morph=True,export_morph_normal=True,export_morph_tangent=False,export_yup=True,export_image_format='AUTO')
(args.output.parent/'flank-report.json').write_text(json.dumps(report,indent=2))
print('FLANK_SURFACE_FITTED',json.dumps(report),flush=True)
