import bpy, json
from pathlib import Path
root = Path(__file__).resolve().parent.parent
bpy.ops.wm.open_mainfile(filepath=r'C:\Users\james\Downloads\Grace+Ashcroft+UnPacked.blend', load_ui=False)
report = {
 'objects': [{'name':o.name, 'type':o.type, 'hidden':o.hide_render, 'parent':o.parent.name if o.parent else None, 'vertices':len(o.data.vertices) if o.type=='MESH' else 0,
  'modifiers':[(m.type, m.object.name if m.type=='ARMATURE' and m.object else '') for m in o.modifiers],
  'bones':[{'name':b.name,'parent':b.parent.name if b.parent else None,'head':list(b.head_local),'tail':list(b.tail_local),'deform':b.use_deform} for b in o.data.bones] if o.type=='ARMATURE' else []} for o in bpy.data.objects],
 'images':[{'name':i.name,'size':list(i.size),'packed':bool(i.packed_file),'path':i.filepath} for i in bpy.data.images],
 'materials':[{'name':m.name,'nodes':[(n.name,n.type,n.image.name if n.type=='TEX_IMAGE' and n.image else None) for n in m.node_tree.nodes] if m.node_tree else []} for m in bpy.data.materials]
}
(root/'artifacts/grace-inspection.json').write_text(json.dumps(report,indent=2))
print('GRACE_INSPECTION',len(report['objects']),len(report['images']),flush=True)
