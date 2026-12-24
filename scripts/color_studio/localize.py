from studio import Model,PAIR
from collision import Surface
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
for who in PAIR:
 a=Model(who)
 print(who)
 for loc in ['stomach','hips','toes','thumbs']:
  x,y,z=a.p.T
  if loc=='stomach':use=(y>1.04)&(abs(x)<.08)&(y<1.16)&(z>0)
  if loc=='hips':use=(y>.66)&(abs(x)<.10)&(y<1.04)
  if loc=='toes': use=(y<.086)&(z>.1)
  if loc=='thumbs':use=(abs(x)>.674)
  f=a.f[use[a.f].all(1)]
  surface=Surface(a.p,f)
  e,fhit=surface.pairs(a.p)
  print(loc,len(e))
  material=np.searchsorted(a.offsets[1:],a.first,side='right')
  for k in np.unique(material[e[:,0]]):
   print(k,[(int(q),int(n)) for q,n in zip(*np.unique(material[fhit[e[:,0]==k,0]],return_counts=True))])
  if not len(e): continue
  r=np.unique(np.r_[e.ravel(),fhit.ravel()])
  for k in np.unique(material[r]):
   sel=r[material[r]==k]; print('group',k,len(sel),end=' ')
   points=a.p[sel]; idx=a.first[sel]
   weights=np.bincount(a.J[idx].ravel(),a.W[idx].ravel())
   print([(a.joints[i],round(weights[i],1)) for i in np.argsort(-weights)[:5] if weights[i]>.01])
   if loc=='hips' and who=='ms-color':
    for i in sel[::13]:
     print('mm',np.round(a.p[i]*1000,2),'normal',a.N[a.first[i]].round(1),[(a.joints[b],round(float(w),2)) for b,w in zip(a.J[a.first[i]],a.W[a.first[i]]) if w>.001])

