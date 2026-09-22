import bpy,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
bpy.ops.wm.open_mainfile(filepath=r'C:\Users\james\Downloads\Grace+Ashcroft+UnPacked.blend',load_ui=False)
report={'objects':[],'materials':[]}
for o in bpy.data.objects:
 if o.type=='MESH' and any(s in o.name.lower() for s in ['eyes mesh','hairmesh','eyelash','eyebrow']):
  report['objects'].append({'name':o.name,'parent_type':o.parent_type,'parent_bone':o.parent_bone,'vertices':len(o.data.vertices),'polygons':len(o.data.polygons),'scale':list(o.scale),'matrix':[list(r) for r in o.matrix_world],'materials':[m.name for m in o.data.materials], 'uvs':[{'name':u.name,'active':u.active_render} for u in o.data.uv_layers], 'groups':[g.name for g in o.vertex_groups], 'counts':{m.name:sum(p.material_index==i for p in o.data.polygons) for i,m in enumerate(o.data.materials)}})
for m in bpy.data.materials:
 if m.name in ['GraceHair-2','Eye Right','EyeMoisture Right-1','Eyebrows-1','Eyelash-1']:
  report['materials'].append({'name':m.name,'nodes':[{'name':n.name,'type':n.type,'image':n.image.name if n.type=='TEX_IMAGE' and n.image else None,'tree':n.node_tree.name if n.type=='GROUP' else None, 'inputs':{s.name:(list(s.default_value) if hasattr(s.default_value,'__len__') and not isinstance(s.default_value,str) else s.default_value) for s in n.inputs if hasattr(s,'default_value') and isinstance(s.default_value,(float,int,str)) or hasattr(s,'default_value') and s.type in ['RGBA','VECTOR']}} for n in m.node_tree.nodes], 'links':[(l.from_node.name,l.from_socket.name,l.to_node.name,l.to_socket.name) for l in m.node_tree.links]})
(ROOT/'artifacts/grace-face-source.json').write_text(json.dumps(report,indent=2))
for name in ['DIMG GraceHair_D','DIMG GraceHair_G','DIMG GraceHair_B']:
 tree=bpy.data.node_groups.get(name)
 if tree:
  print('GROUP',name,[(n.name,n.type, n.image.name if n.type=='TEX_IMAGE' and n.image else None,[(s.name,list(s.default_value) if s.type in ['RGBA','VECTOR'] else s.default_value) for s in n.inputs if hasattr(s,'default_value') and s.type in ['RGBA','VECTOR','VALUE']]) for n in tree.nodes],flush=True)
print('FACE_INSPECTION',json.dumps(report['objects']))
