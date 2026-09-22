import bpy
bpy.ops.wm.open_mainfile(filepath=r'C:\Users\james\Downloads\V3_blender4.4Scene\V3_blender4.4Scene\Debbie_Packed_44.blend',load_ui=False)
m=bpy.data.materials['V3_Hair']
for n in m.node_tree.nodes:
 print(n.name,n.type,'image',n.image.name if n.type=='TEX_IMAGE' else '')
 for i in n.inputs:
  if i.is_linked:print(' INPUT',i.name,[(l.from_node.name,l.from_socket.name) for l in i.links])
for i in bpy.data.images:
 if 'Alpha' in i.name:print('ALPHA',i.name,i.colorspace_settings.name,min(i.pixels[::4]),max(i.pixels[::4]))
