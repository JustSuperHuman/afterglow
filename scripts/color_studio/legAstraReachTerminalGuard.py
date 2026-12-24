"""Bound incidental strain under extreme flexion, using sparse local half spaces."""
from legAstraReachTerminalCheck import *
from scipy.optimize import minimize
from scipy import sparse


def prep(a,p,v,n,opt):
    # Poses are already assembled on figure177. Only the active vertices
    # and their direct neighbors enter this local stress fit.
    active=(norm1(v)>0.)|(norm1(n)>0.)
    tr=active[p.f].any(1)&(p.area>.47)
    ed=active[p.edges].any(1)&(p.length>.72)
    f=p.f[tr];e=p.edges[ed]
    length=p.length[ed];area=p.area[tr]
    ids=np.unique(np.r_[e.ravel(),f.ravel()])
    lut=np.full(len(active),-1)
    lut[ids]=np.arange(len(ids))
    sk=Live(a,p.ids[ids])
    normal=p.nm[:,ids]
    e0=lut[e];f0=lut[f]
    cases=np.array([[theta,pole,roll,upper,0.]for theta in (154.8,155.,155.3,155.8,156.,156.5,157.,157.5,158.)
        for pole in (-27.,0.,27.)for roll in (-35.,0.,35.)for upper in (-25.,0.,25.)])
    m=helper_rotations(a,np.concatenate([stress_bends(a,cases),hinges(a,np.arange(155.,158.51,.125),'Knee')]),a.profile)
    c=np.stack([a.weights(q)for q in m])
    weights=knee_pressure(a,m)[:,SIDES.index(p.leg)]
    stored=[[]for j in range(5)]
    for i in range(0,len(m),opt.chunk):
        sl=slice(i,i+opt.chunk)
        q,R=sk.pose(m[sl],c[sl],maps=True)
        q*=1.e3
        nn=p.n[ids]+np.einsum('ij,jvk->ivk',c[sl],normal,optimize=True)
        nn=np.einsum('bvij,bvj->bvi',R,nn)
        R=R*weights[sl,None,None,None]
        x=q+np.einsum('bvij,vj->bvi',R,v[ids])
        ns=nn+np.einsum('bvij,vj->bvi',R,n[ids])
        def measure(x,n):
            d=norm1(x[:,e0[:,1]]-x[:,e0[:,0]])/length
            a,b,c=x[:,f0].transpose(2,0,1,3)
            surf=np.cross(b-a,c-a)
            G=norm1(surf)
            d0=diag(surf,norm(norm(n)[:,f0].sum(2)))
            return [d,-d,d0/G.clip(.0001),d0/area,G/area]
        baseline=measure(q,nn);trial=measure(x,ns)
        for j,(x0,x1)in enumerate(zip(baseline,trial)):
            mask=x1<[.397,-1.92,.74,.197,.154][j]
            local,face=np.nonzero(mask)
            if not len(face):continue
            idx=(e if j<2 else f)[face]
            use=lut[idx]
            sel=local[:,None],use
            ref=x0[local,face]
            stored[j].append([idx,ref,(length if j<2 else area)[face],q[sel],nn[sel],R[sel]])
    return [(j,*map(np.concatenate,zip(*u)))for j,u in enumerate(stored)if u]


def inequality(rows,v,n,debug=False):
    pieces=[]
    scale=np.array([.056]*3+[.026]*3)
    for j,idx,ref,sz,q,nn,R in rows:
        cast=lambda x:torch.as_tensor(x,dtype=torch.float64)
        vn=cast(np.c_[v,n][idx]).requires_grad_(True)
        pos=cast(q)+torch.einsum('bvij,bvj->bvi',cast(R),vn[...,:3])
        nor=cast(nn)+torch.einsum('bvij,bvj->bvi',cast(R),vn[...,3:])
        dnorm=lambda x:torch.linalg.vector_norm(x,dim=-1)
        unit=lambda x:x/dnorm(x).clamp(min=.0001)[...,None]
        if j<2:score=dnorm(pos[:,0]-pos[:,1])/cast(sz)*(1. if j==0 else -1.)
        else:
            surface=torch.linalg.cross(pos[:,1]-pos[:,0],pos[:,2]-pos[:,0])
            raw=(surface*unit(unit(nor).sum(1))).sum(1)
            if j==2:score=raw/dnorm(surface).clamp(min=.0001)
            elif j==3:score=raw/cast(sz)
            else:score=dnorm(surface)/cast(sz)
        limit=[.35,-2.,.60,.13,.10][j]
        margin=[.0016,.003,.006,.0013,.001][j]
        target=np.where(ref>limit,limit+np.minimum(.36*(ref-limit),margin),np.minimum(limit,ref)-margin)
        gap=target-score.detach().numpy()
        take=gap>margin*.055
        if not take.any():continue
        if debug:
            print('   condition',j,'worst',round(float(gap.max()),6),'active',int(take.sum()),
                  'new',int(np.sum((ref>=limit)&(score.detach().numpy()<limit))),flush=True)
        raw=torch.autograd.grad(score.sum(),vn)[0].detach().numpy()*scale
        cols=idx[take,:,None]*6+np.arange(6)
        grad=raw[take]
        size=norm1(grad.reshape(len(grad),-1)).clip(.002)
        row=np.broadcast_to(np.arange(len(grad))[:,None,None],cols.shape)
        A=sparse.coo_matrix(((grad/size[:,None,None]).ravel(),(row.ravel(),cols.ravel())),shape=(len(grad),len(v)*6)).tocsr()
        pieces.append((A,gap[take]/size))
    if not pieces:return None
    A=sparse.vstack([t[0]for t in pieces]).tocsr()
    residual=np.concatenate([t[1]for t in pieces])
    return A,residual,scale


def force(p,rows,v0,n0):
    v=v0.copy();n=n0.copy()
    edge=p.edges
    N=len(v)
    g=sparse.coo_matrix((np.ones(len(edge)),(edge[:,0],edge[:,1])),shape=(N,N)).tocsr()
    g+=g.T.tocsr()
    g=sparse.diags(1./np.maximum(1.,np.asarray(g.sum(1)).ravel()))@g
    state=.63*sparse.eye(N)+.37*g
    blur=sparse.kron(state,sparse.eye(6),format='csr')
    for it in range(10):
        terms=inequality(rows,v,n,it in (0,4,9))
        if terms is None:break
        A,b,scale=terms
        M=(A@blur).tocsr();G=(M@M.T).tocsr()
        G+=sparse.eye(len(b),format='csr')*.006
        def costs(x):
            y=G@x
            return .5*x@y-b@x,y-b
        u=minimize(costs,np.zeros(len(b)),jac=True,method='L-BFGS-B',bounds=[(0.,None)]*len(b),
               options=dict(maxiter=150,ftol=1.e-11)).x
        update=(blur.T@(M.T@u)).reshape(-1,6)*scale
        v+=update[:,:3]
        n+=update[:,3:]
        if np.max(abs(update))<1.e-6:break
    print('   repair peak in mm and normal',np.round([norm1(v-v0).max(),norm1(n-n0).max()],6),'iterations',it+1,flush=True)
    return v,n


def guarded(a,p,opt):
    v,n,stats=pressure(a,p,opt)
    rows=prep(a,p,v,n,opt)
    result=force(p,rows,v,n)
    u,h=result
    stats['guardMm']=norm1(u-v).max()
    stats['guardNormal']=norm1(h-n).max()
    return u,h,stats


def candidate(a,p,opt):
    out=path(opt.out,a.who)
    if opt.ref:
        source=path(opt.ref,a.who)/f'legAstraReachTrial{p.leg}.npz'
        z=np.load(source)
        assert np.array_equal(z['rawIndex'],p.raw)
        v=z['p'].astype(float);n=z['n'].astype(float)
        stats=json.loads(str(z['metrics']))
    else:
        v,n,stats=guarded(a,p,opt)
        dest=out/f'legAstraReachTrial{p.leg}.npz'
        assert not dest.exists()
        np.savez_compressed(dest,rawIndex=p.raw,p=v.astype('f'),n=n.astype('f'),metrics=json.dumps(stats,default=float))
    return v,n,stats


def run_tests(a,r,opt):
    patches={}
    for side in opt.side:
        p=legmask(a,side)
        v,n,stats=candidate(a,p,opt)
        patches[side]=p,v,n,dict(source=stats,base=opt.base,curve=opt.curve,tests={})
    for name,m,c,rows,total,gate in builds(a,r,opt):
        print(a.who,name,total,len(rows),'coefficient maxima',np.max(gate,axis=0,initial=0.),flush=True)
        for side,(p,v,n,stats)in patches.items():
            k=gate[:,SIDES.index(side)]
            stats['tests'][name]=dict(total=int(total),active=int(np.count_nonzero(k)))
            result=evaluate(a,p,v,n,name,rows,m,c,k,opt)
            if result is not None:stats['tests'][name].update(result)
            out=path(opt.out,a.who)
            (out/f'legAstraReachDetails{side}.json').write_text(json.dumps(stats,indent=2,default=float))
    return patches


def guard_options():
    t=check_parser()
    t.add_argument('--ref')
    t.set_defaults(check=['set178','staged34','sweep38','pathTrialJ','hinge','oblique'],base='figure177',bank='set178',
       sigma=8.8,target=158.5,curve=[.903,.035],out='Pressure4',chunk=17)
    return t


if __name__=='__main__':
    opt=guard_options().parse_args()
    for who in opt.who:
        a=model(who,opt)
        r=Reader(a,opt.bank)
        run_tests(a,r,opt)
        del a,r
        gc.collect()
