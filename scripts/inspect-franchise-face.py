import bpy,json,sys
from pathlib import Path
root=Path('F:/JustSomethin');k=sys.argv[-1]
p=root/('assets/reference/franchise-rigs/hornet/Dynamic Hornet v1.0.0.blend' if k=='hornet' else 'assets/reference/franchise-rigs/mario/Mario_RIG.blend')
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
r={}
for m in bpy.data.materials:
 if m.use_nodes and (k=='hornet' and m.name=='Head' or k=='mario' and ('Eye' in m.name or 'Cornea' in m.name)):
  r[m.name]={'nodes':[{ 'name':n.name,'type':n.type,'attribute':getattr(n,'attribute_name',None),'uv':getattr(n,'uv_map',None),'image':n.image.name if n.type=='TEX_IMAGE' and n.image else None} for n in m.node_tree.nodes],'links':[(l.from_node.name,l.from_socket.name,l.to_node.name,l.to_socket.name) for l in m.node_tree.links]}
for o in bpy.data.objects:
 if o.type=='MESH' and ('Head' in o.name or 'Eyes' in o.name or 'eye' in o.name.lower()):
  r[o.name]={'visible':o.visible_get(),'materials':[m.name for m in o.data.materials if m],'uv':[(u.name,u.active_render) for u in o.data.uv_layers],'attrs':[(a.name,a.domain,a.data_type) for a in o.data.attributes],'mods':[(m.name,m.type) for m in o.modifiers]}
(root/f'artifacts/rigs/{k}-face.json').write_text(json.dumps(r,indent=2))
