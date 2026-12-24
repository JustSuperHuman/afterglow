"""Restore coherent original skin charts on the newly fitted arm surfaces."""
import argparse
import bpy
import json
import numpy as np
import sys
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/color-arms-up-v2'
parser=argparse.ArgumentParser();parser.add_argument('character')
args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
folder=OUT/args.character
bpy.ops.wm.open_mainfile(filepath=str(folder/'merged.blend'),load_ui=False,use_scripts=False)
body=bpy.data.objects['Body'];mesh=body.data
rig=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
original=set(bpy.context.scene.objects)
export_objects=[o for o in original if o.type=='MESH' and o.name!='Icosphere' and any(m.type=='ARMATURE' and m.object==rig for m in o.modifiers)]
heads={b.name:rig.matrix_world@b.head_local for b in rig.data.bones}
bpy.ops.import_scene.gltf(filepath=str(ROOT/'artifacts/color-reconstruction/pre-install'/f'{args.character}.glb'))
source=next(o for o in bpy.context.scene.objects if o not in original and o.type=='MESH' and o.name.startswith('Body'))
source.data.calc_loop_triangles()
vertices=[source.matrix_world@v.co for v in source.data.vertices]
triangles=[tuple(t.vertices) for t in source.data.loop_triangles]
uv=source.data.uv_layers.active.data
coordinates=[tuple(uv[loop].uv.copy() for loop in tri.loops) for tri in source.data.loop_triangles]
materials=[tri.material_index for tri in source.data.loop_triangles]
tree=BVHTree.FromPolygons(vertices,triangles,all_triangles=True)
points=[body.matrix_world@v.co for v in mesh.vertices]
mapping={}
for index,material in enumerate(source.data.materials):
    # Sharing the source material keeps the exact original skin/tattoo images.
    mesh.materials.append(material)
    mapping[index]=len(mesh.materials)-1

def project(point):
    side='Left' if point.x>0 else 'Right'
    arm=heads[side+'Arm']
    if abs(point.x)>abs(arm.x)+.015:
        center=Vector((point.x,arm.y,arm.z))
        direction=point-center
        if direction.length_squared>1e-8:
            hit,normal,index,distance=tree.ray_cast(center,direction.normalized(),.35)
            if hit is not None:
                return hit,index
    hit,normal,index,distance=tree.find_nearest(point)
    return hit,index

cache={}
target_uv=mesh.uv_layers.active.data
changed=0
for polygon in mesh.polygons:
    center=sum((points[index] for index in polygon.vertices),Vector())/len(polygon.vertices)
    side='Left' if center.x>0 else 'Right';arm=heads[side+'Arm'];elbow=heads[side+'ForeArm']
    if not (.125<abs(center.x)<abs(elbow.x)+.05 and arm.z-.23<center.z<arm.z+.15):
        continue
    location,index=project(center)
    if index is None:
        continue
    material=materials[index]
    polygon.material_index=mapping[material]
    a,b,c=(vertices[i] for i in triangles[index])
    u,v,w=(Vector((p.x,p.y,0)) for p in coordinates[index])
    # One source chart per triangle prevents the stretched stripes produced by
    # mixing opposite UV islands at individual corners of a dense graft face.
    for loop in polygon.loop_indices:
        vertex=mesh.loops[loop].vertex_index
        if vertex not in cache:
            cache[vertex]=project(points[vertex])[0]
        mapped=barycentric_transform(cache[vertex],a,b,c,u,v,w)
        target_uv[loop].uv=(mapped.x,mapped.y)
    changed+=1
mesh.update()
for obj in bpy.context.scene.objects:
    if obj not in original:
        obj.hide_render=True
for bone in rig.pose.bones:
    bone.matrix_basis.identity()
for obj in export_objects:
    if obj.data.shape_keys:
        for key in obj.data.shape_keys.key_blocks[1:]:
            key.value=0
bpy.context.view_layer.update()
bpy.ops.object.select_all(action='DESELECT');rig.select_set(True)
for obj in export_objects:
    obj.select_set(True)
bpy.context.view_layer.objects.active=rig
bpy.ops.export_scene.gltf(filepath=str(OUT/'models'/f'{args.character}.glb'),export_format='GLB',use_selection=True,
    export_animations=False,export_skins=True,export_extras=True,export_def_bones=False,export_apply=False,
    export_morph=True,export_morph_normal=True,export_morph_tangent=False,export_yup=True,export_image_format='AUTO')
bpy.ops.wm.save_as_mainfile(filepath=str(folder/'textured.blend'),compress=True)
report={'character':args.character,'remappedFaces':changed,'method':'original skin charts projected by arm cross section, one chart per face'}
(folder/'texture-report.json').write_text(json.dumps(report,indent=2))
print('ARM_TEXTURES_REPAIRED',json.dumps(report),flush=True)
