"""Clean reconstructed skin influences and material transitions before promotion."""
import bpy
import json
import numpy as np
import sys
from pathlib import Path
from mathutils import Vector

ROOT=Path(__file__).resolve().parents[1]
character=sys.argv[-1]
folder=ROOT/'artifacts/color-reconstruction'/character
bpy.ops.wm.open_mainfile(filepath=str(folder/'grafted.blend'),load_ui=False,use_scripts=False)
body=bpy.data.objects['Body'];mesh=body.data
rig=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
for b in rig.pose.bones:b.matrix_basis.identity()
for o in bpy.context.scene.objects:
    if o.type=='MESH' and o.data.shape_keys:
        for key in o.data.shape_keys.key_blocks[1:]:key.value=0
bpy.context.view_layer.update()
points=np.array([body.matrix_world@v.co for v in mesh.vertices])
spine=(rig.matrix_world@rig.data.bones['Spine1'].head_local).z
elbow=abs((rig.matrix_world@rig.data.bones['LeftForeArm'].head_local).x)
mask=(points[:,2]>spine+.025)&(points[:,2]<1.556)&(abs(points[:,0])<elbow+.075)
names=[g.name for g in body.vertex_groups]
allowed={'Hips','Spine','Spine1','Spine2','Neck','Head'}
for side,cc in [('Left','L'),('Right','R')]:
    allowed.update(side+suffix for suffix in ['Shoulder','Arm','ForeArm'])
    allowed.update(f'CC_Base_{cc}_{suffix}' for suffix in ['ElbowShareBone','ForearmTwist01','ForearmTwist02'])
indices=[i for i,n in enumerate(names) if n in allowed]
column={i:j for j,i in enumerate(indices)}
weights=np.zeros((len(mesh.vertices),len(indices)),dtype=np.float64)
removed=0
for v in mesh.vertices:
    for g in v.groups:
        if g.group in column:weights[v.index,column[g.group]]=g.weight
        elif mask[v.index] and g.weight>.0001:removed+=1
total=weights.sum(1);valid=total>1e-9;weights[valid]/=total[valid,None]
# Smooth the complete local field before reducing it to the four runtime slots.
# This removes isolated weight spikes without changing the face, hands or feet.
edges=np.array([e.vertices[:] for e in mesh.edges],dtype=np.int32)
degree=np.bincount(edges.ravel(),minlength=len(weights));degree=np.maximum(degree,1)
for _ in range(8):
    sums=np.zeros_like(weights)
    np.add.at(sums,edges[:,0],weights[edges[:,1]])
    np.add.at(sums,edges[:,1],weights[edges[:,0]])
    weights[mask]=weights[mask]*.65+(sums/degree[:,None])[mask]*.35
for v in mesh.vertices:
    if not mask[v.index]:continue
    for group in list(v.groups):body.vertex_groups[group.group].remove([v.index])
    row=weights[v.index];order=np.argsort(row)[-4:];value=row[order];value/=sum(value)
    for c,w in zip(order,value):
        if w>1e-6:body.vertex_groups[indices[c]].add([v.index],float(w),'REPLACE')

# The old head's alpha feather cannot be projected onto a new neck surface.
# Use its neighboring opaque neck color for the new vertices at that join.
neck_material=None
if character=='ms-color':
    neck_material=bpy.data.materials.new('Reconstructed MsColor neck skin');neck_material.use_nodes=True
    neck_material['afterglow_pbr']=True
    shader=neck_material.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value=(.22,.092,.043,1);shader.inputs['Roughness'].default_value=.65
    # Sample the character's existing opaque neck, in linear color space.
    candidates=[]
    uv=mesh.uv_layers.active.data
    pixel_cache={}
    for poly in mesh.polygons:
        p=body.matrix_world@poly.center
        mat=mesh.materials[poly.material_index]
        if p.z>1.555 and p.z<1.58 and mat and 'head' in mat.name.lower() and mat.use_nodes:
            bsdf=next((n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
            if not bsdf or not bsdf.inputs['Base Color'].links:continue
            node=bsdf.inputs['Base Color'].links[0].from_node
            if node.type!='TEX_IMAGE' or not node.image:continue
            image=node.image;w,h=image.size
            if not image.has_data:continue
            if image.name not in pixel_cache:
                pixels=np.empty(w*h*4,dtype=np.float32);image.pixels.foreach_get(pixels)
                pixel_cache[image.name]=pixels.reshape(h,w,4)
            texels=pixel_cache[image.name]
            for loop in poly.loop_indices:
                u,v=uv[loop].uv;rgba=texels[min(h-1,int(v*h)%h),min(w-1,int(u*w)%w)]
                if rgba[3]>.99 and rgba[:3].min()>.01:candidates.append(rgba[:3])
            if len(candidates)>60:break
    if candidates:
        color=np.median(candidates,axis=0)
        linear=np.where(color<=.04045,color/12.92,((color+.055)/1.055)**2.4)
        shader.inputs['Base Color'].default_value=(*linear,1)
    mesh.materials.append(neck_material);neck_index=len(mesh.materials)-1
    for poly in mesh.polygons:
        p=body.matrix_world@poly.center
        if 1.49<p.z<1.556 and abs(p.x)<.13:
            mat=mesh.materials[poly.material_index]
            if 'head' in mat.name.lower():poly.material_index=neck_index

report={'character':character,'smoothedVertices':int(mask.sum()),'unrelatedInfluencesRemoved':removed,
        'neckColor':list(neck_material.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value) if neck_material else None}
(folder/'polish-report.json').write_text(json.dumps(report,indent=2))
bpy.ops.object.select_all(action='DESELECT');rig.select_set(True)
for o in bpy.context.scene.objects:
    if o.type=='MESH' and o.name!='Icosphere' and any(m.type=='ARMATURE' for m in o.modifiers):o.select_set(True)
bpy.context.view_layer.objects.active=rig
bpy.ops.export_scene.gltf(filepath=str(ROOT/'artifacts/color-reconstruction/models'/f'{character}.glb'),export_format='GLB',use_selection=True,
    export_animations=False,export_skins=True,export_extras=True,export_def_bones=False,export_apply=False,
    export_morph=True,export_morph_normal=True,export_morph_tangent=False,export_yup=True,export_image_format='AUTO')
bpy.ops.wm.save_as_mainfile(filepath=str(folder/'polished.blend'),compress=True)
print('POLISHED',json.dumps(report),flush=True)
