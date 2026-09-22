import bpy,json
from pathlib import Path
root=Path(__file__).resolve().parent.parent
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(root/'assets/reference/leon-source.glb'))
report=[]
for o in bpy.data.objects:
 if o.type in ['ARMATURE','MESH']:
  report.append({'name':o.name,'type':o.type,'parent':o.parent.name if o.parent else None,'location':list(o.location),'scale':list(o.scale),
   'vertices':len(o.data.vertices) if o.type=='MESH' else 0,'bones':[b.name for b in o.data.bones] if o.type=='ARMATURE' else [],
   'bounds':[list(o.matrix_world @ __import__('mathutils').Vector(v)) for v in o.bound_box] if o.type=='MESH' else []})
(root/'artifacts/leon-blender-inspection.json').write_text(json.dumps(report,indent=2))
print('LEON_INSPECTION',len(report),flush=True)
