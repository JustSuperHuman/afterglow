"""Fit skinned normal directions to the new surface while retaining artist normals.

Use angle-weighted corner normals with a small area bias. Parallel transport
the bind-space shading offset to the new geometry before solving for a direction.
A linear fit to normalized vectors alone introduces flicker and pinching under
large rotations. Let scale vary inside a bounded interval and weight remaining
off-axis errors more on subsequent iterations.
"""
from elastic import *
from fit import apply_patch
from scipy.spatial import cKDTree

def face_normal(v,f):
    a,b,c=f.T
    x,y,z=v[:,a],v[:,b],v[:,c]
    ab,bc,ca=y-x,z-y,x-z
    n=torch.linalg.cross(ab,bc)
    area=n.norm(dim=-1)
    d=unit(n)
    out=torch.zeros_like(v)
    weight=(area.clamp(min=.015,max=11.)**.195)[...,None]
    for i,u,k in [(a,ab,-ca),(b,bc,-ab),(c,ca,-bc)]:
        angle=torch.atan2(area,(u*k).sum(-1))
        out.index_add_(1,i,d*weight*angle[...,None])
    return unit(out)

def targets(a,p,m,w):
    ids=p.ix
    skin=Skin(a,ids)
    faces=torch.as_tensor(p.faces.astype('int64'),device=DEFAULT_DEVICE)
    q0=face_normal(skin.p[None]*1000.,faces)
    # Closely follow custom normals on broad skin and preserve the little
    # highlights already painted at seams and crests.
    bind=skin.n[None]
    offset=bind-q0
    keep=1./(1.+(offset.norm(dim=-1,keepdim=True)/.24)**2)
    outward=keep*(bind-q0*(q0*bind).sum(-1,keepdim=True))
    all_maps=[]
    for j in range(0,len(m),14):
        sel=slice(j,j+14)
        q=skin.evaluate(m[sel],w[sel],False)[0]*1000.
        R=maps(a,m[sel],ids)
        N=face_normal(q,faces)
        H=R.transpose(-1,-2)
        # Approximate inverse when a near-half turn has made a pure LBS
        # map singular. DQS regions remain very close to orthogonal.
        A=H@R+torch.eye(3,device=DEFAULT_DEVICE)*.002
        raw=unit(torch.linalg.solve(A,mul3(H,N)[...,None])[...,0])
        add=outward-raw*(raw*outward).sum(-1,keepdim=True)
        goal=unit(raw+add)
        initial=bind+(tensor(w[sel])@skin.fields[1]).view(len(q),-1,3)
        fade=torch.clamp(((q0*bind).sum(-1,keepdim=True)+.3)/1.12,.2,1.)
        goal=unit(goal*fade+unit(initial)*(1.-fade))
        all_maps.append(torch.cat((initial,goal),-1))
    return torch.cat(all_maps,0)

def stats(g,v):
    error=(1.-(g*unit(v)).sum(-1)).clamp_min(0.)
    return np.array([float(error.mean())*1.e3,int((error>.28).sum()),int((error>1.).sum()),float(v.norm(dim=-1).min())])

def solve(a,p,m,w,which,rate,opt):
    F=tensor(w[which][:,p.cols])
    dim=len(p.cols)
    W=tensor(rate).view(1,-1,1)
    M=targets(a,p,m[which],w[which])
    base,target=M[...,:3],M[...,3:]
    active=tensor(p.mask).view(-1,1,1)
    initial=stats(target,base)
    solution=torch.zeros((p.n,dim,3),device=DEFAULT_DEVICE)
    I=torch.eye(dim,device=DEFAULT_DEVICE)
    # Solve several small full-rank systems per vertex. The matrices can
    # be shared only in the first iteration, before the robust reweighting.
    for l in range(0,p.n,1088):
        sel=slice(l,l+1088)
        a0=base[:,sel].transpose(0,1).contiguous()
        goal=target[:,sel].transpose(0,1).contiguous()
        slope=goal-a0
        x=a0
        for k in range(opt.rounds):
            align=(goal*x).sum(-1,keepdim=True)
            scale=(.12+.88*align).clamp(.644,1.50)
            residual=(1.-(goal*unit(x)).sum(-1,keepdim=True)).clamp(0.,1.)
            little=(.61-align).clamp(0.,.53)
            weight=W*(1.0+torch.minimum(residual*4.,residual.sqrt()*2.85)+4.2*little)
            lhs=F.T@(F*weight)+opt.ridge*I
            rhs=F.T@(weight*(goal*scale-a0))
            dr=torch.linalg.solve(lhs,rhs)
            x=a0+F@dr
        # Feather the change in material space and prevent a single very
        # sharp corner driving implausibly large normal deltas in other poses.
        max_key=dr.norm(dim=-1).amax(1,keepdim=True)[...,None]
        amount=active[sel]*torch.clamp(1.65/max_key.clamp_min(.001),max=1.)
        solution[sel]=dr*amount
    updated=base+(F@solution).transpose(0,1)
    last=stats(target,updated)
    print(p.id,p.n,'angle loss, large errors, reversals, min normal',initial.round(4),'->',last.round(4),flush=True)
    return to_np(solution.transpose(0,1).contiguous())

def run(opt):
    set_num_threads(8);torch.set_num_threads(4)
    for who in ([opt.who] if opt.who else PAIR):
        a,folder=start(who,opt.src,opt.dest)
        m,w,labels=bank(a,opt.movie)
        movie=np.flatnonzero([key.startswith(opt.movie+'/')for key in labels])
        base=time.monotonic()
        for k in opt.groups:
            for side in ([''] if k in ('Pelvis','Waist')else opt.sides):
                p=Patch(a,k,side)
                F=w[:,p.cols].astype(float)
                # Keep the strength of a support crease when its two poses
                # differ mostly by twist. Pose-space descriptors include
                # effective rotation in addition to the existing driver keys.
                bones=[a.idx[i]for i in p.bones]
                rot=np.concatenate([relative(m,i,a.parents[i]).reshape(len(m),-1)for i in bones],1)
                X=np.c_[F,.17*rot]
                pick=np.unique(np.r_[movie[::opt.stride],diverse(X,opt.extreme)])
                rate=np.where(np.isin(pick,movie),1.12,.44)
                if not len(p.cols):continue
                dn=solve(a,p,m,w,pick,rate,opt)
                ok=(np.abs(dn).max((0,2))>opt.threshold)
                if not ok.any():continue
                # Minimize the footprint of changes whose effect is below the
                # angular resolution of the normal map.
                dn[np.abs(dn).max(-1)<opt.threshold]=0.
                q=dn[:,ok].copy()
                dst=folder/(opt.dest+'-'+p.id+'.npz')
                np.savez(dst,ix=p.ix[ok],rawIndex=a.first[p.ix[ok]],names=p.names,p=np.zeros_like(q),n=q)
                apply_patch(a,dst)
                print(who,p.id,'n',len(p.ix[ok]),'elapsed',round(time.monotonic()-base,2),flush=True)
        del a

if __name__=='__main__':
    ag=argparse.ArgumentParser()
    ag.add_argument('src')
    ag.add_argument('dest')
    ag.add_argument('--who',choices=PAIR)
    ag.add_argument('--sides',nargs='+',default=SIDES)
    ag.add_argument('--groups',nargs='+',default=['Pelvis','Waist','Shoulder','Elbow','Knee','Ankle','Toes','Wrist','Digits'])
    ag.add_argument('--movie',default='palm2')
    ag.add_argument('--extreme',type=int,default=105)
    ag.add_argument('--stride',type=int,default=9)
    ag.add_argument('--rounds',type=int,default=4)
    ag.add_argument('--ridge',type=float,default=.112)
    ag.add_argument('--threshold',type=float,default=.0018)
    run(ag.parse_args())

