"""Tiny tangential correction for the nine pinched medial knee edges on Ms."""
from astraleg_fold import *
from astraleg_sculpt import surface,inverse,submesh
from motion import hinges,helper_rotations
from studio import tensor,mul3,step


def prepare(a,m,w,labels):
    e,f=freeze(a)
    rows=np.where([s.split('/')[1]=='squat' for s in labels])[0]
    m=m[rows]
    w=w[rows]
    ratios,length=short_edges(a,e,m,w)
    ids=np.unique(e[ratios.min(0)<.35])
    assert np.all(a.p[ids,0]<0.) and len(ids)
    level=np.full(len(a.p),100)
    level[ids]=0
    for j in range(1,8):
        near=np.unique(e[(level[e]<j).any(1)])
        level[near]=np.minimum(level[near],j)
    mask=level<=7
    ix,tri=submesh(mask,f)
    lut=mapping(ix,len(a.p))
    edges=lut[e[mask[e].all(1)]]
    support=step((5.-level[ix])/4.5)*step((a.knee+.106-a.p[ix,1])/.03)
    assert np.all(a.p[ix[support>0],1]<a.knee+.112)
    keys=['BendRightKnee'+str(k) for k in (65,85,115,135)]
    cols=[a.names.index(k)for k in keys]
    keep=w[:,cols].max(1)>.015
    m=m[keep]
    w=w[keep]
    hips=a.canonical(m,SIDE+'Leg')
    R,q=pose_map(a,ix,hips,w)
    normals=Skin(a,ix).evaluate(hips,w)[1]
    print('short',len(ids),'region',len(ix),'movable',int((support>0).sum()),'samples',len(m),flush=True)
    return ix,tri,edges,support,keys,w[:,cols],R,q,normals


def optimize(a,data,opt):
    ix,tri,edges,support,keys,W0,R,q,N=data
    F=tensor(W0)
    support=tensor(support[None,:,None])
    R=tensor(R);q=tensor(q)
    p=tensor(a.p[ix]*1000.)
    l,r=torch.as_tensor(edges,dtype=torch.int64).T
    length=(p[l]-p[r]).norm(dim=-1)
    i,j,k=torch.as_tensor(tri,dtype=torch.int64).T
    base=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
    face=unit(base)
    area=base.norm(dim=-1).clamp_min(.01)
    old=(q[:,l]-q[:,r]).norm(dim=-1)/length
    low=old<.43
    high=old>1.33
    params=torch.zeros((len(keys),len(ix),3),requires_grad=True)
    def state():
        d=params*support
        delta=(F@d.reshape(len(d),-1)).reshape(q.shape)
        dx=mul3(R,delta)
        v=q+dx
        ratio=(v[:,l]-v[:,r]).norm(dim=-1)/length
        return d,dx,v,ratio
    def loss():
        d,dx,v,ratio=state()
        cross=torch.linalg.cross(v[:,j]-v[:,i],v[:,k]-v[:,i])
        signed=(cross*face).sum(dim=-1)/area
        angle=(unit(cross)-face).square().sum(dim=-1)
        stiff=.22*dx.square().sum()+opt.anchor*((dx*N).sum(dim=-1)).square().sum()
        stiff+=.036*d.square().sum()+14.*(d.norm(dim=-1)-.78).relu().square().sum()
        smooth=.27*(d[:,l]-d[:,r]).square().sum()
        smooth+=.019*(dx[:,l]-dx[:,r]).square().sum()
        fold=1.17*angle.sum()+4.*(.8-signed).relu().square().sum()
        severe=175.*((opt.threshold-ratio)*length).relu().square().sum()
        preserve=1.65*((old-ratio).relu()*length)[low].square().sum()
        preserve+=2.5*((ratio-old).relu()*length)[high].square().sum()
        mild=1.2*((.69-ratio).relu().square()+(ratio-1.3).relu().square()).sum()
        return stiff+smooth+fold+severe+preserve+mild
    solver=torch.optim.LBFGS([params],lr=1.,max_iter=opt.iters,line_search_fn='strong_wolfe',
                           history_size=12,tolerance_change=1.e-6)
    def step_loss():
        solver.zero_grad(set_to_none=True)
        y=loss()
        y.backward()
        return y
    start=float(solver.step(step_loss).detach())
    with torch.no_grad():
        d,dx,v,ratio=state()
        result=dict(before=float(old.min()),after=float(ratio.min()),
            oldCount=int((old<.35).sum()),newCount=int((ratio<.35).sum()),
            oldTight=int((old<.50).sum()),newTight=int((ratio<.50).sum()),
            peak=float(dx.norm(dim=-1).max()),maxNormalMove=float((dx*N).sum(-1).abs().max()),
            maxKey=float(d.norm(dim=-1).max()),initialLoss=start,finalLoss=float(loss()))
        print(result,flush=True)
        return to_np(d),result


def normal_correction(a,data,d):
    ix,tri,edges,support,keys,W0,R,q,N=data
    m=helper_rotations(a,hinges(a,list(range(51,159,5)),'Knee'),a.profile)
    w=np.stack([a.weights(row)for row in m])
    s,r=pose_map(a,ix,m,w)
    R=np.concatenate([R,s]);q=np.concatenate([q,r])
    F=np.concatenate([W0,w[:,[a.names.index(k)for k in keys]]])
    dx=(F@d.reshape(len(d),-1)).reshape(q.shape)
    v=q+transform(R,dx)
    M=inverse(R)
    y=norm(transform(M,surface(v,tri)))-norm(transform(M,surface(q,tri)))
    delta=np.linalg.solve(F.T@F+np.eye(len(keys))*.032,F.T@y.reshape(len(q),-1))
    return delta.reshape(d.shape).astype('f')


def run(opt):
    torch.set_num_threads(3)
    set_num_threads(3)
    a=ready(WHO,opt.src)
    labels,m,w=motions(a,[opt.take])
    data=prepare(a,m,w,labels)
    ix,tri,edges,support,keys,W0,R,q,N=data
    d,metrics=optimize(a,data,opt)
    d[np.max(np.abs(d),axis=-1)<.00007]=0.
    n=normal_correction(a,data,d)*opt.normals
    n[np.max(abs(n),axis=-1)<.00008]=0.
    keep=np.any((d!=0)|(n!=0),axis=(0,2))
    ids=ix[keep]
    assert (a.p[ids,1]<a.knee+.112).all()
    metrics.update(vertices=len(ids),normalCorrection=float(np.linalg.norm(n,axis=-1).max()))
    parameters=dict(ix=ids,rawIndex=a.first[ids],names=keys,p=d[:,keep]*.001,n=n[:,keep])
    folder=BASE/opt.tag/WHO
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'legAstraGlide-Right.npz',**parameters)
    (folder/'legAstraGlide.json').write_text(json.dumps(dict(options=vars(opt),metrics=metrics),indent=2))
    print('saved',opt.tag,metrics['vertices'],metrics['normalCorrection'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--src',default='joint19')
    p.add_argument('--take',default='staged19')
    p.add_argument('--threshold',type=float,default=.368)
    p.add_argument('--anchor',type=float,default=4.5)
    p.add_argument('--iters',type=int,default=82)
    p.add_argument('--normals',type=float,default=.83)
    opt=p.parse_args()
    assert opt.tag.isalnum()and opt.tag.startswith('legAstra')
    run(opt)
