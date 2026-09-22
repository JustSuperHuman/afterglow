import bpy, json
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
bpy.ops.wm.open_mainfile(filepath=str(ROOT/'assets/reference/white-swimwear/inspection.blend'))
mesh=next(o for o in bpy.data.objects if o.type=='MESH')
for mat in mesh.data.materials:
 print('MATERIAL',mat.name)
 for n in mat.node_tree.nodes:
  if n.type=='TEX_IMAGE': print('IMAGE',n.name,n.image.name,n.image.size[:],[(l.to_node.name,l.to_socket.name) for l in n.outputs['Color'].links])
image=next(n.image for n in mesh.data.materials[0].node_tree.nodes if n.type=='TEX_IMAGE' and any(l.to_socket.name=='Base Color' for l in n.outputs['Color'].links))
import numpy as np
pixels=np.array(image.pixels[:]).reshape(image.size[1],image.size[0],4)
uv=mesh.data.uv_layers.active.data; colors={}
for loop in mesh.data.loops:
 u,v=uv[loop.index].uv; colors[loop.vertex_index]=pixels[int(v*(image.size[1]-1))%image.size[1],int(u*(image.size[0]-1))%image.size[0],:3]
samples=[]
for v in mesh.data.vertices:
 x,y,z=v.co
 if abs(x)>.14 and -.24<z<.23 and v.index%55==0: samples.append({'co':[round(c,3) for c in v.co],'rgb':[round(float(c),3) for c in colors[v.index]]})
(ROOT/'artifacts/swimwear-color-samples.json').write_text(json.dumps(samples,indent=2))
print(json.dumps(samples[:40]))
