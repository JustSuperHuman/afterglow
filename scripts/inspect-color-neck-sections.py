import bpy,sys,json,numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
c=sys.argv[-1];bpy.ops.wm.open_mainfile(filepath=str(ROOT/'artifacts/color-reconstruction'/c/'aligned.blend'),load_ui=False,use_scripts=False)
out={}
for name in ['Body','Tripo shoulder donor']:
 o=bpy.data.objects[name];m=o.data;m.calc_loop_triangles()
 p=np.array([o.matrix_world@v.co for v in m.vertices]);t=np.array([tri.vertices[:] for tri in m.loop_triangles]);q=p[t]
 rows=[]
 for z in np.arange(1.46,1.641,.01):
  hit=q[(q[:,:,2].min(1)<z)&(q[:,:,2].max(1)>z)];adj={};positions={}
  for tri in hit:
   ends=[]
   for i,j in [(0,1),(1,2),(2,0)]:
    a,b=tri[i],tri[j]
    if (a[2]-z)*(b[2]-z)<0:
     v=a+(b-a)*(z-a[2])/(b[2]-a[2]);key=tuple(np.round(v,5));ends.append(key);positions[key]=v
   if len(ends)==2:
    a,b=ends;adj.setdefault(a,set()).add(b);adj.setdefault(b,set()).add(a)
  unseen=set(adj);groups=[]
  while unseen:
   todo=[unseen.pop()];comp=[]
   while todo:
    key=todo.pop();comp.append(positions[key])
    for v in adj[key]:
     if v in unseen:unseen.remove(v);todo.append(v)
   if len(comp)>6:
    a=np.array(comp);groups.append({'count':len(comp),'min':a.min(0).round(4).tolist(),'max':a.max(0).round(4).tolist()})
  rows.append({'z':round(float(z),3),'sections':groups})
 out[name]={'bounds':[p.min(0).tolist(),p.max(0).tolist()],'rows':rows}
(ROOT/'artifacts/color-reconstruction'/c/'neck-sections.json').write_text(json.dumps(out,indent=2))
print('NECK_SECTIONS',c,json.dumps(out),flush=True)
