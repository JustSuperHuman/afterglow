from studio import *
from bend_view import ready
from collision import Surface
from domain import Patch
from motion import hinges
from rig import prepare
from fit import apply_patch,pathof
from scipy import sparse
def where(a,name,group,side,rows):
 patch=Patch(a,group,side)
 surf=Surface(patch.p,patch.faces,patch.edges)
 v=Skin(a,patch.ix,normals=False)
 ids=np.array([a.labels.index(i) if isinstance(i,str) else i for i in rows])
 V,_=v.evaluate(a.m[ids],a.coefs[ids],False)
 for i,q in zip(ids,to_np(V)*1000):
  ed,f=surf.pairs(q)
  if not len(ed): continue
  p=position(a.m[i],a.jp)*1000
  A,B,C=[p[a.idx[b]] for b in patch.bones[1:]]
  u,r=norm(A-B),norm(C-B)
  ax,sep=norm(u+r),norm(u-r)
  across=np.cross(sep,ax)
  d=(patch.p-a.head(patch.bones[2])*1000)@a.axis(patch.bones[2],patch.bones[1])
  fold=np.stack([ax,sep,across])
  nq=(q-B)@fold.T
  x=np.mean(nq[ed],1)
  d1=d[ed].mean(1)
  d2=d[f].mean(1)
  pts=np.c_[x,d1,d2]
  print(a.who,group,a.labels[i],len(ed),'angle %.1f'%np.degrees(np.arccos(-u@r)))
  print(np.round(np.percentile(pts,[0,50,100],axis=0),1))
if __name__=='__main__':
 for who in PAIR:
  tag=sys.argv[1]
  a=prepare(who)
  for d in pathof(tag,a).glob('*.npz'):apply_patch(a,d)
  for group in ['Elbow','Knee']:
   rows=['hinge-135','hinge-145','hinge-150','hinge-155',337,349,603]
   where(a,sys.argv[1],group,'Left',rows)

