import bpy,json,sys
from pathlib import Path
key=sys.argv[sys.argv.index('--')+1]
root=Path('F:/JustSomethin')
p={'spider-man-bnd':'assets/reference/franchise-rigs/spider-man-bnd/Spider-Man+Brand+New+Day.blend','samus':'assets/reference/franchise-rigs/samus/V1.1/DreadSamus_Public_v1.1.blend','mario':'assets/reference/franchise-rigs/mario/Mario_RIG.blend','hornet':'assets/reference/franchise-rigs/hornet/Dynamic Hornet v1.0.0.blend'}[key]
bpy.ops.wm.open_mainfile(filepath=str(root/p),load_ui=False,use_scripts=False)
r={'objects':[],'materials':[],'rigs':[],'images':[]}
for o in bpy.data.objects:
 if o.type=='ARMATURE':
  r['rigs'].append({'name':o.name,'matrix':list(map(list,o.matrix_world)), 'bones':[{'name':b.name,'parent':b.parent.name if b.parent else None,'head':list(b.head_local),'tail':list(b.tail_local),'deform':b.use_deform} for b in o.data.bones]})
 if o.type=='MESH' and any(m.type=='ARMATURE' for m in o.modifiers):
  r['objects'].append({'name':o.name,'visible':o.visible_get(),'hideRender':o.hide_render,'hideViewport':o.hide_viewport,'collections':[(c.name,c.hide_render,c.hide_viewport) for c in o.users_collection],'parent':o.parent.name if o.parent else None,'bbox':list(map(list,o.bound_box)),'matrix':list(map(list,o.matrix_world)),'groups':[g.name for g in o.vertex_groups],'materials':[m.name if m else None for m in o.data.materials],'modifiers':[(m.name,m.type,m.show_viewport,m.show_render) for m in o.modifiers]})
for m in bpy.data.materials:
 if m.use_nodes:r['materials'].append({'name':m.name,'nodes':[{'name':n.name,'type':n.type,'image':n.image.name if n.type=='TEX_IMAGE' and n.image else None,'group':n.node_tree.name if n.type=='GROUP' and n.node_tree else None,'inputs':[(i.name,str(i.default_value)) for i in n.inputs if not i.is_linked and hasattr(i,'default_value')]} for n in m.node_tree.nodes],'links':[(l.from_node.name,l.from_socket.name,l.to_node.name,l.to_socket.name) for l in m.node_tree.links]})
for im in bpy.data.images:r['images'].append({'name':im.name,'file':im.filepath,'source':im.source,'tiles':[t.number for t in im.tiles]})
(root/f'artifacts/rigs/{key}-detail.json').write_text(json.dumps(r,indent=2))
