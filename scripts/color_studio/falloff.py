"""Soften boundaries between artist-painted and analytical volume fields.
Report actual induced displacement at the joins. Units in millimetres.
"""
from studio import *
from rig import put
from scipy.sparse import csr_matrix,diags
from scipy.sparse.csgraph import dijkstra
from motion import hinges,helper_rotations
import torch

def channels(a):
    x,y,z=a.p.T
    center=.83935 if a.who=='ms-color' else .8619
    raw=a.D[a.first].astype('d')
    d=raw.copy()
    # Tangent-continuous interpolation over 78 mm, keeping the upper limit.
    h=step((y-center+.042)/.080)
    band=(abs(y-center)<.053)&(a.first<a.offsets[4])
    high=.21*h
    d[band]=high[band]
    return d,band

def other(a,base):
    # Preserve intentional plateaus at tapered joints. Diffuse only near sharp
    # steps in the mask, weighted by rest-edge length on the welded surface.
    l,r=a.edges.T
    size=len(a.p)
    jump=abs(base[l]-base[r])
    mask=(a.first[l]<a.offsets[4])&(a.first[r]<a.offsets[4])&(jump>.124)
    near=np.unique(a.edges[mask])
    mm=np.maximum(a.length*1000.,.35)
    A=csr_matrix((mm,(l,r)),shape=(size,size))
    dist=dijkstra(A+A.T,directed=False,indices=near,min_only=True,limit=19.0)
    # A 6-17 mm collar. Keep individual fingers independent.
    t=step((18.-dist)/13.)
    B=csr_matrix((1./mm,(l,r)),shape=(size,size))
    B+=B.T
    B=diags(1./np.maximum(B.sum(axis=1).A1,.0001))@B
    d=base.copy()
    for i in range(11):
        d+=t*.57*(B@d-d)
    return d

def scan(a,d):
    l,r=a.edges.T
    jump=abs(a.D[a.first[l]]-a.D[a.first[r]])
    sel=(a.first[l]<a.offsets[4])&(a.first[r]<a.offsets[4])&(jump>.134)
    ids,rev=np.unique(a.edges[sel].ravel(),return_inverse=True)
    A=np.load(W/'perform'/'show120'/a.who/'squat.npz')['mat'][::6]
    m=[A]
    for key in ['press','wide','lunge','row','curl','deadlift','arnold']:
        m.append(np.load(W/'perform'/'show120'/a.who/(key+'.npz'))['mat'][::9])
    m.append(helper_rotations(a,hinges(a,[50,82,90,112,132,145]),a.profile))
    m=np.concatenate(m)
    i=a.first[ids]
    co=tensor(a.P[i],'cpu')
    j=torch.as_tensor(a.J[i].astype('int64'))
    w=tensor(a.W[i],'cpu')
    q=tensor(quat(m[:,:,:3,:3]),'cpu')
    m=tensor(m[:,:,:3],'cpu')
    ax=dual_skin(m,q,j,w,torch.ones(len(i)))-dual_skin(m,q,j,w,None)
    benefit=torch.linalg.norm(mul3(ax[...,:3],co)+ax[...,3],dim=-1).max(0).values.numpy()*1.e3
    effect=benefit[rev].reshape(-1,2).mean(1)
    band=a.p[l[sel]]
    x,y,z=band.T
    for part,test in [('heel',y<.19),('shin',(y>=.19)&(y<a.hy-.2)),
                      ('ham',(y>=a.hy-.2)&(y<1.27)),('elbow',(y>=1.27)&(abs(x)<a.hand-.077)),
                      ('wrist',(y>=1.27)&(abs(x)>=a.hand-.077))]:
        if not test.any():continue
        old=effect*jump[sel]
        new=effect*abs(d[l[sel]]-d[r[sel]])
        print(a.who,part,test.sum(),'edges. Induced step 95/100 pct mm',
            np.round(np.quantile(old[test],[.95,1.]),2),'to',np.round(np.quantile(new[test],[.95,1.]),2),flush=True)

def set_dqs(a,d,folder):
    a.D=d[a.welded]
    for i,pr in enumerate(a.ps):
        old=pr['attributes']['_DQS']
        v=a.g.accessor(old)
        src=a.D[a.slice(i)].reshape(v.shape).astype(v.dtype)
        if not np.array_equal(v,src):
            pr['attributes']['_DQS']=put(a.g,src,a.g.gltf['accessors'][old]['componentType'],False)
    (W/folder).mkdir(parents=True,exist_ok=True)
    print(a.who,folder,a.g.save(W/folder/(a.who+'.glb')),flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    src,out,*opts=sys.argv[1:]
    for who in PAIR:
        a=Model(who,src)
        hip,band=channels(a)
        new=other(a,hip)
        scan(a,new)
        print('range',a.D[a.first[band]].min(),a.D[a.first[band]].max(),flush=True)
        if 'sample' not in opts:
            set_dqs(a,new if 'all' in opts else hip,out)
        del a

