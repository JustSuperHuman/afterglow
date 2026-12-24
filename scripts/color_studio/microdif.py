"""Fair micro-folds using local differentials of the skinned surface.

For each affected vertex predict its motion from a slightly wider ring in
material space. Regress the high frequency residual against the existing
pose basis. The rest geometry, master controls and UVs remain exact.
"""
from elastic import *
from tailor import reduce_patch
from scipy.sparse.csgraph import dijkstra
from spectrum import independent

def material(a,p,sites,radius):
    seeds=np.where(np.isin(a.first[p.ix],sites))[0]
    assert len(seeds)==len(sites)
    i,j=p.edges.T
    G=sparse.csr_matrix((p.rest,(i,j)),shape=(p.n,p.n))
    near=dijkstra(G+G.T,indices=seeds,min_only=True,limit=3*radius)
    p.mask*=step((radius-near)/(.91*radius))
    reduce_patch(p,near<radius*1.7)
    return np.flatnonzero(p.mask>1.e-6)

def stencils(p,keep,scale):
    valid=p.p[keep]
    P=p.p
    out=np.zeros((len(keep),len(P)))
    for k,j in enumerate(keep):
        D=P-P[j]
        n=p.ref[j]
        x=np.cross(n,np.eye(3)[np.argmin(abs(n))])
        x=norm(x)
        y=norm(np.cross(n,x))
        X=np.c_[np.ones(len(D)),D@x/scale,D@y/scale,D@n/scale]
        # A differential fit reproduces rigid rotation and affine stretch.
        # Stabilize the off-surface dimension in a nearly planar ring.
        r=np.sum(D*D,1)/scale**2
        w=np.exp(-.5*r)*step((10.-r)/3.)*step((p.ref@n-.18)/.57)
        L=X.T*w[None]
        out[k]=np.linalg.solve(L@X+np.diag([0.,.0004,.0004,.29]),L)[0]
    return out

def correction(a,p,m,w,keep,width,amount,ridge):
    L=stencils(p,keep,width)
    ids=np.flatnonzero((L!=0.).any(0))
    col=np.searchsorted(ids,keep)
    assert np.array_equal(ids[col],keep)
    D=L[:,ids].copy()
    D[np.arange(len(col)),col]-=1.
    K=D.T.copy().astype('f')
    F=w[:,p.cols].astype(float)
    muscle=Skin(a,p.ix[ids],normals=False)
    rhs=np.zeros((len(p.cols),len(keep)*3))
    rest=D@p.p[ids]
    print(p.id,'sites',len(keep),'read',len(ids),'samples',len(m),flush=True)
    for j in range(0,len(m),128):
        b=slice(j,j+128)
        q=to_np(muscle.evaluate(m[b],w[b],False)[0])*1000.
        raw=q.transpose(0,2,1)@K
        X=maps(a,m[b],p.ix[keep])
        r=to_np(X)
        rt=r.swapaxes(-1,-2)
        inv=np.linalg.inv(rt@r+np.eye(3,dtype='f')*.018)@rt
        y=(inv@raw.transpose(0,2,1)[...,None])[...,0]
        delta=(y-rest[None])*p.mask[None,keep,None]
        rhs+=F[b].T@delta.reshape(len(q),-1)
    j=np.linalg.solve(F.T@F+np.eye(F.shape[1])*len(F)*ridge,rhs)
    correction=np.zeros((len(j),p.n,3),'f')
    correction[:,keep]=j.reshape(len(j),-1,3)*amount
    return correction

def check(a,p,m,w,keep):
    i,j,k=p.faces.T
    surf=Surface(p.p,p.faces)
    skin=Skin(a,p.ix,normals=True)
    ids=p.ix[keep]
    rest=np.linalg.norm(np.cross(p.p[j]-p.p[i],p.p[k]-p.p[i]),axis=1)
    valid=(rest>.04)&((p.mask[i]+p.mask[j]+p.mask[k])>.05)
    i,j,k=i[valid],j[valid],k[valid]
    seen=[];all_hits=[];runs=[]
    for b in range(0,len(m),128):
        s=slice(b,b+128)
        q,n=skin.evaluate(m[s],w[s],True)
        q=to_np(q)*1000.;n=to_np(n)
        v=np.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
        axis=norm(n[:,i]+n[:,j]+n[:,k])
        area=np.sum(v*axis,-1)/rest[valid][None,:]
        hit,_=scan(q,surf,np.arange(len(q)))
        all_hits.extend(hit+b)
        seen.append(area.min(1))
        runs.append(np.sum(area<0,axis=1))
    r=np.concatenate(seen)
    print(p.id,'min oriented area',np.round(np.percentile(r,[0,1,50]),3),'inverted',sum(np.concatenate(runs)),
          'crossings',len(all_hits),'poses',len(np.unique(all_hits)),flush=True)

def poses(a,opt):
    if getattr(opt,'cap',None):return bank(a,opt.cap)[:2]
    m,w,l=bank(a,'broad1')
    M=[m];V=[w]
    g,h,k=bank(a,'edgeplay')
    M.append(g[5503:]);V.append(h[5503:])
    for order,seed,width in ((12,71363,1.),(12,882700,.98)):
        q,x,lab=independent(a,order,seed,width)
        M.append(q);V.append(x)
    return np.concatenate(M),np.concatenate(V)

def solve(opt):
    set_num_threads(6);torch.set_num_threads(3)
    a,folder=start(opt.who,opt.src,opt.dest)
    p=Patch(a,opt.group,opt.side)
    keep=material(a,p,opt.sites,opt.radius)
    m,w=poses(a,opt)
    M=a.canonical(m,p.bones[1]).astype('f')
    always=np.array(opt.hits,int) if opt.hits else (np.array([],int) if opt.cap else 19839+np.array([1835,3512,3909,3961]))
    sel=np.unique(np.r_[np.arange(0,len(M),opt.skip),always])
    check(a,p,M[sel],w[sel],keep)
    F=w[:,p.cols].astype(float)
    with threadpool_limits(limits=1,user_api='blas'):
        d=correction(a,p,M[sel],w[sel],keep,opt.width,opt.amount,opt.ridge)
        if opt.contour:
            from contour import refine
            d=refine(a,p,keep,M[sel],w[sel],d)
        K=diverse(F,120)
        N=normal(a,p.ix,p.faces,M[K],w[K],F[K],d)
    used=(abs(d).max((0,2))>.00012)|(abs(N).max((0,2))>.00012)
    data=dict(ix=p.ix[used],rawIndex=a.first[p.ix[used]],names=p.names,p=d[:,used]*.001,n=N[:,used])
    file=folder/(opt.dest+'-'+p.id+'.npz')
    np.savez(file,**data)
    apply_patch(a,file)
    check(a,p,M[sel],w[sel],keep)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dest')
    ap.add_argument('--who',default='mr-color')
    ap.add_argument('--side',default='Right')
    ap.add_argument('--group',default='Elbow')
    ap.add_argument('--sites',nargs='+',type=int,default=[188194,161855,133868,161857,125315,134050,189019,189016])
    ap.add_argument('--radius',type=float,default=5.8)
    ap.add_argument('--width',type=float,default=2.3)
    ap.add_argument('--amount',type=float,default=.88)
    ap.add_argument('--ridge',type=float,default=.00021)
    ap.add_argument('--skip',type=int,default=6)
    ap.add_argument('--cap')
    ap.add_argument('--hits',nargs='+',type=int)
    ap.add_argument('--contour',action='store_true')
    solve(ap.parse_args())
