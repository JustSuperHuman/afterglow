"""Comparison against an intact crease on the earlier stable skeleton.
Blend residuals in material space so opposed surfaces never exchange data.
"""
from hinge_local import *
from scipy.sparse.csgraph import dijkstra

def rescue(o):
    torch.set_num_threads(3);set_num_threads(5)
    a,folder=start(o.who,o.src,o.dest)
    b=ready(o.who,o.ref)
    p=Patch(a,'Elbow',o.side)
    raw=a.first[p.ix]
    assert np.array_equal(raw,b.first[b.welded[raw]])
    assert a.names==b.names and a.joints==b.joints
    seed=np.where(np.isin(raw,o.sites))[0]
    x,y=p.edges.T
    graph=sparse.csr_matrix((p.rest,(x,y)),shape=(p.n,p.n))
    r=dijkstra(graph+graph.T,indices=seed,min_only=True,limit=o.outer+3.)
    strength=step((o.outer-r)/(o.outer-o.inner))*o.amount
    keep=strength>0.
    ix=p.ix[keep];raw=raw[keep]
    obj=b.welded[raw]
    S=strength[keep,None]
    dp=(b.morphs('POSITION')[:,obj]-a.morphs('POSITION')[:,ix])*S
    dn=(b.morphs('NORMAL')[:,obj]-a.morphs('NORMAL')[:,ix])*S
    base=(b.P[raw]-a.P[raw])*S
    normal=(b.N[raw]-a.N[raw])*S
    cols=np.flatnonzero(np.maximum(abs(dp).max((1,2)),abs(dn).max((1,2)))>1.e-8)
    print('restoration range',len(raw),'verts',len(cols),'controls','max mm',np.round([np.linalg.norm(arr,axis=-1).max()*1000. for arr in [base,dp]],3),flush=True)
    f=folder/(o.dest+'-restore.npz')
    np.savez(f,ix=ix,rawIndex=raw,names=np.asarray(a.names)[cols],p=dp[cols].astype('f'),n=dn[cols].astype('f'),baseP=base.astype('f'),baseN=normal.astype('f'))
    apply_patch(a,f)
    del b
    gc.collect()
    p=Patch(a,'Elbow',o.side)
    material(a,p,o.sites,o.outer)
    M,w,labels=bank(a,'sweep38')
    study(a,p,M,w,labels,o)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src');p.add_argument('dest');p.add_argument('--who',default='mr-color')
    p.add_argument('--side',default='Right')
    p.add_argument('--ref',default='scapula21')
    p.add_argument('--sites',nargs='+',type=int,default=[133868,161857,125315,134050,189016])
    p.add_argument('--step',type=int,default=160)
    for k,v in [('inner',6.),('outer',26.),('area',.06),('length',.31),('amount',1.)]:
        p.add_argument('--'+k,type=float,default=v)
    with threadpool_limits(limits=1,user_api='blas'):rescue(p.parse_args())

