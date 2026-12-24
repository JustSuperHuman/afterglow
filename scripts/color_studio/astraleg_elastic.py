"""Distribute tangential strain around the sculpt without changing the rig."""
import numpy as np
import torch
from scipy import sparse
from motion import helper_rotations,hinges
from studio import step,tensor,to_np,mul3
from astraleg_views import clips


class Linear(torch.autograd.Function):
    """CPU sparse operator and its exact adjoint, with no CUDA dependency."""
    @staticmethod
    def forward(ctx,x,L,LT):
        ctx.LT=LT
        return torch.from_numpy(L@x.detach().numpy())

    @staticmethod
    def backward(ctx,g):
        return torch.from_numpy(ctx.LT@g.detach().numpy()),None,None


def schedule(a,b,part,fine=False):
    mats=[];rows=[]
    for slug,m,w in clips(a):
        if part=='toes' and slug!=('lunge' if b.side=='Left' else 'switch'):continue
        use=[0,14,20,25,30,36,45,52,59] if slug=='squat' else (
             [0,22,29,39,59] if slug in ('switch','lunge') else [14])
        mats.append(m[use]);rows.append(w[use])
    if part=='hinge':
        angles=sorted(set(b.stops+[39.,73.,102.,126.,145.]))
        m=helper_rotations(a,hinges(a,angles,'Knee'),a.profile)
        mats.append(m);rows.append(np.stack([a.weights(t) for t in m]))
    if part=='toes':
        from pose_bank import bank
        from elastic import diverse
        m,w,_=bank(a,'pathTrialJ')
        grid=w[:,[i for i,n in enumerate(a.names) if b.side+'Toes' in n]]
        use=diverse(grid,14)
        if fine:
            score=-grid[:,0]*np.linalg.norm(grid[:,1:3],axis=1)
            hard=np.argsort(-score)[:12]
            use=np.unique(np.r_[use,hard[diverse(grid[hard],5)]])
        mats.append(m[use]);rows.append(w[use])
    return a.canonical(np.concatenate(mats),b.side+'Leg'),np.concatenate(rows)


def relax(a,b,delta,part,iters,fine=False):
    from astraleg_sculpt import submesh, bounded, surface, pose_map
    knee=part=='hinge'
    toes=part=='toes'
    y=b.p[:,1]
    if knee:
        support=bounded(b.d,-164.,108.,52.)*step((b.z-(-36. if not b.male else 6.))/31.)
        names=[b.hinge(n) for n in b.stops]
    elif toes:
        support=bounded(b.dz,-46.,56.,17.)*step((85.-y)/28.)
        names=[b.gain('Toes'+s) for s in ('Bend','Press','Side','Roll')]
    else:
        # Preserve sole contacts, nail beds and the metatarsophalangeal crease.
        support=bounded(y,24.,174.,36.)*step((117.-b.z)/36.)
        names=[b.gain('Ankle'+s) for s in ('Flex','Lift','Side','Roll')]
    support*=b.fade
    mask=support>0.
    for _ in range(2):mask[np.unique(b.f[mask[b.f].any(1)])]=True
    ix,f=submesh(mask,b.f)
    p=b.p[ix]+delta[0,ix]
    e=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[0,2]],f[:,[1,2]]]),axis=1),axis=0)
    i,j=e.T
    length=np.linalg.norm(p[i]-p[j],axis=1)
    wt=1./length.clip(1.)
    A=sparse.csr_matrix((wt,(i,j)),shape=(len(ix),len(ix)))
    A=A+A.T
    A=(sparse.diags(1./A.sum(1).A1.clip(.001))@A).astype('f').tocsr()
    At=A.T.tocsr()
    def average(x):
        mat=x.transpose(0,1).reshape(len(ix),-1)
        nxt=Linear.apply(mat,A,At)
        return nxt.reshape(len(ix),-1,3).transpose(0,1)
    m,w=schedule(a,b,part,fine)
    rot,original=pose_map(a,b.ids[ix],m,w)
    drivers=tensor(w[:,b.cols])
    d0=tensor(delta[0,ix])+(drivers@tensor(delta[1:,ix].reshape(len(b.names),-1))).reshape(original.shape)
    R=tensor(rot)
    q0=tensor(original)+mul3(R,d0)
    N=tensor(surface(to_np(q0),f))
    if toes:
        from domain import Patch
        from elastic import relax as reduced_pose
        # Transport an unfolded reference through a smaller version of each
        # twist. Near a sharp crease the original normal may already be flipped.
        relaxed=reduced_pose(a,Patch(a,'Toes',b.side),m,.74)
        wr=np.stack([a.weights(t)for t in relaxed])
        _,safe=pose_map(a,b.ids[ix],relaxed,wr)
        safe=tensor(safe)
        l,r,s=torch.as_tensor(f,dtype=torch.int64).T
        area=torch.linalg.cross(tensor(p)[r]-tensor(p)[l],tensor(p)[s]-tensor(p)[l]).norm(dim=-1)
        good=area>.84
        l,r,s=l[good],r[good],s[good]
        ref=torch.nn.functional.normalize(torch.linalg.cross(safe[:,r]-safe[:,l],safe[:,s]-safe[:,l]),dim=-1)
        ref=ref/area[good][None,:,None]
    channels=np.array([b.names.index(n) for n in names])
    F=drivers[:,channels]
    ev,U=torch.linalg.eigh(F.T@F)
    W=(U*torch.rsqrt(ev.clamp_min(0.)[None]+.31))@U.T
    keep=length>1.32
    i,j=torch.as_tensor(e[keep],dtype=torch.int64).T
    inv=tensor(1./length[keep])
    valid=tensor(support[ix][None,:,None])
    params=torch.zeros((len(names),len(ix),3),requires_grad=True)
    def response():
        regular=.47*params+.53*average(params)
        return (W@regular.reshape(len(W),-1)).reshape(params.shape)*valid
    def loss():
        d=response()
        dx=(F@d.reshape(len(d),-1)).reshape(q0.shape)
        change=mul3(R,dx)
        q=q0+change
        ratio=(q[:,i]-q[:,j]).norm(dim=-1)*inv
        strain=(ratio-1.295).relu().square()+(.71-ratio).relu().square()
        hard=(ratio-1.65).relu().square()+(.43-ratio).relu().square()*4.
        along=(change*N).sum(dim=-1)
        lateral=change.square().sum()
        # The silhouette is much stiffer than motion within its tangent plane.
        anchor=.31*along.square().sum()+.0032*lateral
        smooth=(dx-average(dx)).square().sum()*.21
        dcost=d.square().sum()*(.0011 if knee else .0039)
        fold=0.
        if toes:
            area=torch.linalg.cross(q[:,r]-q[:,l],q[:,s]-q[:,l])
            signed=(ref*area).sum(-1)
            fold=2.8*(.22-signed).relu().square().sum()
            anchor*=.52
            if fine:
                fold+=4.2*(.28-signed).relu().square().sum()
                fold+=1.7*((ratio-1.61).relu().square()+(.46-ratio).relu().square()).sum()
                anchor*=.70
        return strain.sum()+hard.sum()*1.37+anchor+smooth+dcost+fold
    solver=torch.optim.LBFGS([params],lr=1.,max_iter=iters,history_size=9,
        tolerance_change=1.e-6,line_search_fn='strong_wolfe')
    def closure():
        solver.zero_grad(set_to_none=True)
        v=loss();v.backward()
        return v
    start=float(solver.step(closure).detach())
    with torch.no_grad():
        d=response()
        total=float(loss())
        peak=float((F@d.reshape(len(d),-1)).reshape(q0.shape).norm(dim=-1).max())
        if not np.isfinite(total) or total>start+.01:raise ArithmeticError(total)
        limit=2.8 if knee else (3.75 if fine else 2.3) if toes else 1.6
        gain=min(1.,limit/max(peak,1.e-5))
        delta[np.ix_(1+channels,ix)]+=to_np(d)*gain
    print(a.who,b.side,part,'strain energy',round(start,2),round(total,2),
          'tangential correction mm',round(peak*gain,3),flush=True)
