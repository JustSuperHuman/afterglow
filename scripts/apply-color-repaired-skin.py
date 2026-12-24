"""Attach reviewed atlas repairs to the newest original-topology geometry."""
import bpy
import argparse
import hashlib
import json
import numpy as np
import sys
from pathlib import Path
from mathutils import Vector
from mathutils.kdtree import KDTree

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/color-side-repair'
folder=OUT/'mr-color'
bpy.ops.wm.open_mainfile(filepath=str(folder/'geometry-fitted.blend'),load_ui=False,use_scripts=False)
body=bpy.data.objects['Body'];mesh=body.data
rig=next(m.object for m in body.modifiers if m.type=='ARMATURE')
uv=np.array([loop.uv[:] for loop in mesh.uv_layers.active.data],dtype=np.float32)
slots=np.array([p.material_index for p in mesh.polygons],dtype=np.int32)
parser=argparse.ArgumentParser();parser.add_argument('--materials-root',type=Path,default=OUT/'diagnostics/final-v3')
args=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
images=args.materials_root.resolve()
report={'uvSHA256':hashlib.sha256(uv.tobytes()).hexdigest(),'materialSHA256':hashlib.sha256(slots.tobytes()).hexdigest(),'atlases':{}}
for part in ['Body','Arm']:
    color_path=images/f'MrColor-{part}-seamless.png'
    normal_path=images/f'MrColor-{part}-side-normals.png'
    color=bpy.data.images.load(str(color_path),check_existing=False);color.colorspace_settings.name='sRGB';color.pack()
    normal=bpy.data.images.load(str(normal_path),check_existing=False);normal.colorspace_settings.name='Non-Color';normal.pack()
    material=next(m for m in mesh.materials if m.name.lower()=='dance mrcolor '+part.lower())
    bsdf=next(n for n in material.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    for link in list(bsdf.inputs['Base Color'].links):material.node_tree.links.remove(link)
    texture=material.node_tree.nodes.new('ShaderNodeTexImage');texture.image=color
    material.node_tree.links.new(texture.outputs['Color'],bsdf.inputs['Base Color'])
    bsdf.inputs['Base Color'].default_value=(1,1,1,1)
    normal_node=next((n for n in material.node_tree.nodes if n.type=='NORMAL_MAP'),None)
    if normal_node is None:normal_node=material.node_tree.nodes.new('ShaderNodeNormalMap')
    for link in list(normal_node.inputs['Color'].links):material.node_tree.links.remove(link)
    normal_texture=material.node_tree.nodes.new('ShaderNodeTexImage');normal_texture.image=normal
    material.node_tree.links.new(normal_texture.outputs['Color'],normal_node.inputs['Color'])
    material.node_tree.links.new(normal_node.outputs['Normal'],bsdf.inputs['Normal'])
    normal_node.inputs['Strength'].default_value=.65
    material['afterglow_pbr']=True
    for node in list(material.node_tree.nodes):
        if node.type=='TEX_IMAGE' and not any(output.is_linked for output in node.outputs):material.node_tree.nodes.remove(node)
    report['atlases'][part]={'colorSHA256':hashlib.sha256(color_path.read_bytes()).hexdigest(),'normalSHA256':hashlib.sha256(normal_path.read_bytes()).hexdigest()}
body['afterglow_surface_repair']='original UV topology; restored tattoo charts; harmonic flank skin and clean torso weights'

# The authored Head chart includes the neck seam. Keep those vertices and every
# coincident copy at their original coordinates and outside arm correctives.
existing=set(bpy.context.scene.objects)
bpy.ops.import_scene.gltf(filepath=str(ROOT/'artifacts/color-reconstruction/pre-install/mr-color.glb'))
source=next(o for o in bpy.context.scene.objects if o not in existing and o.type=='MESH' and o.name.startswith('Body'))
assert len(source.data.vertices)==len(mesh.vertices)
source_basis=np.array([source.matrix_world@vertex.co for vertex in source.data.shape_keys.key_blocks[0].data])
_,source_weld=np.unique(np.round(source_basis,6),axis=0,return_inverse=True)
head=np.zeros(len(mesh.vertices),dtype=bool)
for polygon in mesh.polygons:
    if 'mrcolor head' in mesh.materials[polygon.material_index].name.lower():
        head[list(polygon.vertices)]=True
weld_head=np.zeros(int(source_weld.max())+1,dtype=bool);np.logical_or.at(weld_head,source_weld,head)
head=weld_head[source_weld]
inverse=body.matrix_world.inverted()
head_local=np.array([inverse@Vector(value) for value in source_basis])
head_tree=KDTree(int(head.sum()))
for tree_index,vertex_index in enumerate(np.flatnonzero(head)):head_tree.insert(Vector(source_basis[vertex_index]),tree_index)
head_tree.balance()
distance=np.array([head_tree.find(Vector(point))[2] for point in source_basis])
head_blend=np.clip(distance/.035,0,1);head_blend=head_blend*head_blend*(3-2*head_blend)
head_blend[head]=0
for key in mesh.shape_keys.key_blocks:
    positions=np.array([vertex.co[:] for vertex in key.data])
    if key.name in source.data.shape_keys.key_blocks:
        original_key=source.data.shape_keys.key_blocks[key.name]
        original_positions=np.array([inverse@(source.matrix_world@vertex.co) for vertex in original_key.data])
        positions=original_positions+(positions-original_positions)*head_blend[:,None]
    elif key.name.startswith('ArmRaise'):
        positions=head_local+(positions-head_local)*head_blend[:,None]
    key.data.foreach_set('co',positions.ravel())
for obj in list(bpy.context.scene.objects):
    if obj not in existing:bpy.data.objects.remove(obj,do_unlink=True)
report['headAndNeckVerticesRestored']=int(head.sum())
objects=[o for o in bpy.context.scene.objects if o.type=='MESH' and o.name!='Icosphere' and any(m.type=='ARMATURE' and m.object==rig for m in o.modifiers)]
for bone in rig.pose.bones:bone.matrix_basis.identity()
for obj in objects:
    if obj.data.shape_keys:
        for key in obj.data.shape_keys.key_blocks[1:]:key.value=0
        basis=np.array([vertex.co[:] for vertex in obj.data.shape_keys.key_blocks[0].data],dtype=np.float32)
        obj.data.vertices.foreach_set('co',basis.ravel())
        obj.data.update()

# Refit shape positions must also be the mesh basis used to calculate normals.
# Weld only shading across UV copies; retain all authored texture coordinates.
normal_points=np.array([vertex.co[:] for vertex in mesh.shape_keys.key_blocks[0].data])
_,normal_weld=np.unique(np.round(normal_points,5),axis=0,return_inverse=True)
if mesh.has_custom_normals:mesh.normals_split_custom_set([(0,0,0)]*len(mesh.loops))
mesh.update()
normal_sums=np.zeros((int(normal_weld.max())+1,3))
for polygon in mesh.polygons:
    for loop_index in polygon.loop_indices:
        normal_sums[normal_weld[mesh.loops[loop_index].vertex_index]]+=np.array(polygon.normal)*polygon.area
normal_sums/=np.maximum(np.linalg.norm(normal_sums,axis=1)[:,None],1e-12)
normals=np.array([normal_sums[normal_weld[loop.vertex_index]] for loop in mesh.loops])
mesh.normals_split_custom_set(normals.tolist());mesh.update()
report['meshBasisCacheSynchronized']=True
report['normalsWeldedAcrossUVSeams']=True
bpy.context.view_layer.update()
bpy.ops.object.select_all(action='DESELECT');rig.select_set(True)
for obj in objects:obj.select_set(True)
bpy.context.view_layer.objects.active=rig
bpy.ops.wm.save_as_mainfile(filepath=str(folder/'final.blend'),compress=True)
bpy.ops.export_scene.gltf(filepath=str(OUT/'models/mr-color.glb'),export_format='GLB',use_selection=True,
    export_animations=False,export_skins=True,export_extras=True,export_def_bones=False,export_apply=False,
    export_morph=True,export_morph_normal=True,export_morph_tangent=False,export_yup=True,export_image_format='AUTO')
(folder/'surface-manifest.json').write_text(json.dumps(report,indent=2))
print('REPAIRED_SKIN_APPLIED',json.dumps(report),flush=True)
