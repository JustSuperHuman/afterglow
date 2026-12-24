"""Locate the contact patches already present in the bind pose."""
import numpy as np
from studio import Model,W,PAIR
from collision import Surface
from scipy.sparse.csgraph import connected_components
from scipy import sparse
def components(a,edge,fac):
    tri=np.unique(np.r_[edge.ravel(),fac.ravel()])
    sub=np.zeros(len(a.p),bool)
    sub[tri]=True
    for _ in range(1):
        sub[np.unique(a.edges[sub[a.edges].any(1)])]=True
    ids=np.flatnonzero(sub)
    ed=a.edges[sub[a.edges].all(1)]
    b=sparse.csr_matrix((np.ones(len(ed)),ed.T),shape=(len(a.p),len(a.p)))
    num,c=connected_components(b[ids][:,ids],directed=False)
    for k in range(num):
        use=np.intersect1d(ids[c==k],tri)
        q=a.p[use]*1000
        print(len(use),np.round(q.min(0),1),np.round(q.max(0),1))
if __name__=='__main__':
 for who in PAIR:
    a=Model(who)
    for label,use in [('torso',(a.p[:,1]<a.hh+.041)&(a.p[:,1]>.105)&(a.first<a.offsets[4])),
                      ('digits',((a.p[:,1]<.155)|(abs(a.p[:,0])>a.hand+.01))&(a.first<a.offsets[4]))]:
        tri=a.f[use[a.f].all(1)]
        surface=Surface(a.p,tri)
        ed,fac=surface.pairs(a.p)
        print(who,label,len(ed),flush=True)
        if len(ed):components(a,ed,fac)
