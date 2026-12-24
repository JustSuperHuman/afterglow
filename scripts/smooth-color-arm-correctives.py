"""Bound corrective gradients so a raised sculpt cannot pull small skin edges apart."""
import argparse
import bpy
import json
import numpy as np
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/color-arms-up-v2'
parser=argparse.ArgumentParser();parser.add_argument('character')
args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
folder=OUT/args.character
bpy.ops.wm.open_mainfile(filepath=str(folder/'textured.blend'),load_ui=False,use_scripts=False)
body=bpy.data.objects['Body'];mesh=body.data
rig=next(m.object for m in body.modifiers if m.type=='ARMATURE')
basis=np.array([v.co[:] for v in mesh.shape_keys.key_blocks[0].data])
edges=np.array([e.vertices[:] for e in mesh.edges],dtype=np.int32)
length=np.linalg.norm(basis[edges[:,1]]-basis[edges[:,0]],axis=1)
limit=np.maximum(.00015,length*.75)
_,welded=np.unique(np.round(basis,6),axis=0,return_inverse=True)
counts=np.bincount(welded)
report={}
for name in ['ArmRaiseLeft','ArmRaiseRight']:
    key=mesh.shape_keys.key_blocks[name]
    delta=np.array([v.co[:] for v in key.data])-basis
    active=np.linalg.norm(delta,axis=1)>1e-8
    before=float((np.linalg.norm(delta[edges[:,1]]-delta[edges[:,0]],axis=1)/np.maximum(length,.00015)).max())
    for iteration in range(100):
        difference=delta[edges[:,1]]-delta[edges[:,0]]
        distance=np.linalg.norm(difference,axis=1)
        factor=np.maximum(0,(distance-limit)/np.maximum(distance,1e-12))*.5
        if factor.max()<.0005:
            break
        bad=factor>0
        force=difference[bad]*factor[bad,None]
        adjustment=np.zeros_like(delta)
        np.add.at(adjustment,edges[bad,0],force)
        np.add.at(adjustment,edges[bad,1],-force)
        degree=np.maximum(1,np.bincount(edges[bad].ravel(),minlength=len(delta)))
        delta[active]+=(adjustment/degree[:,None])[active]*.85
        if iteration%5==0:
            sums=np.zeros((len(counts),3));np.add.at(sums,welded,delta)
            delta=(sums/counts[:,None])[welded]
    sums=np.zeros((len(counts),3));np.add.at(sums,welded,delta)
    delta=(sums/counts[:,None])[welded]
    after=float((np.linalg.norm(delta[edges[:,1]]-delta[edges[:,0]],axis=1)/np.maximum(length,.00015)).max())
    key.data.foreach_set('co',(basis+delta).ravel())
    key.value=0
    report[name]={'maxDisplacementGradientBefore':before,'maxDisplacementGradientAfter':after,'iterations':iteration+1}
for bone in rig.pose.bones:bone.matrix_basis.identity()
objects=[o for o in bpy.context.scene.objects if o.type=='MESH' and o.name!='Icosphere' and any(m.type=='ARMATURE' and m.object==rig for m in o.modifiers)]
bpy.ops.object.select_all(action='DESELECT');rig.select_set(True)
for obj in objects:
    obj.select_set(True)
    if obj.data.shape_keys:
        for key in obj.data.shape_keys.key_blocks[1:]:key.value=0
bpy.context.view_layer.objects.active=rig
bpy.context.view_layer.update()
bpy.ops.export_scene.gltf(filepath=str(OUT/'models'/f'{args.character}.glb'),export_format='GLB',use_selection=True,
    export_animations=False,export_skins=True,export_extras=True,export_def_bones=False,export_apply=False,
    export_morph=True,export_morph_normal=True,export_morph_tangent=False,export_yup=True,export_image_format='AUTO')
bpy.ops.wm.save_as_mainfile(filepath=str(folder/'final.blend'),compress=True)
(folder/'corrective-report.json').write_text(json.dumps(report,indent=2))
print('SMOOTH_ARM_CORRECTIVES',json.dumps(report),flush=True)
