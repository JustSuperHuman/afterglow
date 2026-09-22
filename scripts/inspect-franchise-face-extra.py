import bpy,sys,json
from pathlib import Path
k=sys.argv[-1];root=Path('F:/JustSomethin')
bpy.ops.wm.open_mainfile(filepath=str(root/('assets/reference/franchise-rigs/hornet/Dynamic Hornet v1.0.0.blend' if k=='hornet' else 'assets/reference/franchise-rigs/mario/Mario_RIG.blend')),load_ui=False,use_scripts=False)
r={}
if k=='hornet':
 m=bpy.data.materials['Head'];r['attributes']=[(n.name,n.attribute_name) for n in m.node_tree.nodes if n.type=='ATTRIBUTE']
 for name in ['Eyes','Eyes_Overlay','Head']:
  o=bpy.data.objects[name];e=o.evaluated_get(bpy.context.evaluated_depsgraph_get());r[name]={'verts':len(e.data.vertices),'faces':len(e.data.polygons),'bounds':list(map(list,e.bound_box)),'attrs':[(a.name,a.domain,a.data_type) for a in e.data.attributes],'groups':[g.name for g in o.vertex_groups]}
 for ng in bpy.data.node_groups:
  if 'Cutter' in ng.name:r[ng.name]=[(n.name,n.type) for n in ng.nodes]
else:
 for name in ['Mario_GEO_eyeball.L','Mario_GEO_eyeball.R']:
  o=bpy.data.objects[name];m=o.modifiers['UVProject'];r[name]={'uv':m.uv_layer,'proj':[(p.object.name,list(map(list,p.object.matrix_world))) for p in m.projectors if p.object],'bounds':list(map(list,o.bound_box)),'matrix':list(map(list,o.matrix_world))}
(root/f'artifacts/rigs/{k}-face-extra.json').write_text(json.dumps(r,indent=2))
