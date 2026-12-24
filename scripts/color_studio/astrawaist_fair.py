"""Fair the lighting of tight seam folds subject to posed face constraints.

Blend the measured angle-weighted corner field over material edges. Only
the folded garment and a very small surrounding band take part. Fit back
into the existing control basis and explicitly enforce consistent facing.
"""
import argparse
import gc
import time

import numpy as np
from scipy import sparse
import torch

from astrawaist_flow import (
    BASE,PAIR,W,Patch,Skin,Linear,apply_patch,boundary,controls,diverse,dot,
    indices,maps,mul3,norm,poses,reduce_patch,start,step,tensor,
    threadpool_limits,to_np,unit)
from critical import region_values
from smooth_light import face_normal


def patch(a,part):
    p=Patch(a,'Waist' if part=='abs' else 'Pelvis','')
    p.id=part
    controls(a,p,part in ('rear','front','saddle','inner'))
    x,y,z=p.p.T
    mr=a.who==PAIR[0]
    dy=y-1000.*a.hy
    dz=z-1000.*a.head('LeftUpLeg')[2]
    h=x+3.8 if mr else x
    def fade(x,y,z,t=.5):
        d=np.sqrt(x*x+y*y+z*z)
        return step((1.-d)/t)
    if part=='rear':
        mask=fade(h/27.,(dy+51.)/71.,(dz+110.)/46.)
    elif part=='roll':
        mask=fade((abs(h)-109.)/36.,(dy-51.)/22.,(dz-84.)/32.)
    elif part=='front':
        mask=fade(h/83.,(dy+72.)/49.,(dz-82.)/45.)
    elif part=='inner':
        mask=fade(h/42.,(dy+107.)/40.,(dz-3.)/58.)
    elif part=='saddle':
        mask=fade(h/60.,(dy+124.)/55.,(dz+46.)/52.)
    elif part=='line':
        mask=fade(h/55.,(dy-42.)/32.,(dz+113.)/45.)
    elif part=='abs':
        mask=fade(h/84.,(dy-181.)/143.,(dz-128.)/42.)
    elif part=='outer':
        mask=fade((abs(h)-176.)/44.,(dy-25.)/50.,(dz-82.)/55.)
    else:raise ValueError(part)
    p.mask=mask*boundary(a)[p.ix]
    reduce_patch(p,p.mask>1.e-5)
    return p


def selection(a,p,m,w,opt):
    F=w[:,p.cols]
    movie=np.arange(5503,6223)
    chosen=[diverse(F,opt.fit),movie[diverse(F[movie],opt.anchor)]]
    risks=np.zeros(len(m))
    for tag in (opt.src,*(opt.prior or [])):
        prior=W/'metrics'/f'{tag}-{a.who}-strain.npz'
        if not prior.exists():continue
        with np.load(prior) as d:
            lut=np.zeros(len(a.p))
            lut[p.ix]=p.mask
            for key,rate in [('foreshortened',1.),('normal',.4),('flip',2.)]:
                r,f,c=d[key].T
                iv=d['faces'][f.astype(int)]
                np.add.at(risks,r.astype(int),rate*lut[iv].max(1)*np.maximum(.61-c,.01))
    chosen.append(np.argsort(-risks)[:min(opt.rare,(risks>0).sum())])
    hard=np.flatnonzero(risks>.19)
    if len(hard)>opt.rare:
        chosen.append(hard[diverse(F[hard],opt.rare//2)])
    return np.unique(np.concatenate(chosen))


def average(p,geo,rounds,alpha=.74):
    i,j=p.edges.T
    weights=1./p.rest.clip(.45,8.)**.58
    G=sparse.csr_matrix((weights,(i,j)),shape=(p.n,p.n))
    G=G+G.T
    M=sparse.diags(1./G.sum(1).A1.clip(1.e-5))@G
    A=Linear(M)
    S=geo
    for _ in range(rounds):
        v=A(S.transpose(0,1).reshape(p.n,-1)).view(p.n,-1,3).transpose(0,1)
        S=unit((1.-alpha)*S+alpha*v)
    return S


def fair(a,p,m,w,sel,opt):
    # Include the zero pose to keep the neutral lighting consistent.
    m0=np.concatenate((a.bind(),m[sel]))
    w0=np.vstack((np.zeros(len(a.names)),w[sel]))
    rows=len(m0)
    F=tensor(w0[:,p.cols])
    X=tensor(w[:,p.cols])
    v,u=torch.linalg.eigh(.77*(X.T@X)/len(X)+.23*(F.T@F)/len(F))
    H=u@torch.diag(torch.rsqrt(v.clamp_min(0.)+opt.ridge))
    G=F@H
    l,r,i,j,k,L,A,ew,fw=region_values(p)
    skin=Skin(a,p.ix)
    q=[];R=[]
    for n in range(0,rows,35):
        sl=slice(n,n+35)
        q.append(skin.evaluate(m0[sl],w0[sl],False)[0]*1.e3)
        R.append(maps(a,m0[sl],p.ix))
    q=torch.cat(q)
    R=torch.cat(R)
    bind=skin.n
    N=(tensor(w0)@skin.fields[1]).view(rows,p.n,3)
    v0=mul3(R,bind+N)
    N0=unit(v0)
    face=indices(p.faces)
    geo=torch.cat([face_normal(q[n:n+32],face) for n in range(0,len(q),32)])
    smooth=average(p,geo,opt.rounds)
    target=unit((1.-opt.blend-opt.geo)*N0+opt.blend*smooth+opt.geo*geo)
    tri=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
    ratio=tri.norm(dim=-1)/A
    tri=unit(tri)
    warm=tensor(np.r_[opt.rest,np.where(sel>=5503,opt.movie,1.)])[:,None]
    mask=tensor(p.mask)[:,None]
    static=torch.nn.Parameter(torch.zeros((p.n,3),device=F.device))
    roles=torch.nn.Parameter(torch.zeros((len(p.cols),p.n,3),device=F.device))
    watch=(fw>.00001)*(A>.41)
    quality=watch*(.12+.88*fw)
    edge=(ew>.00001)*(L>.34)
    edge=opt.seam*edge*(.15+.85*ew)
    bound=(.01+.125*L).clamp(.22,.83)
    def cost(report=False,final=False):
        b=unit(bind+mask*static)
        if final:
            return to_np(b-bind),to_np((H@roles.flatten(1)).view(roles.shape)*mask)
        field=mask*(G@roles.flatten(1)).view(rows,p.n,3)
        v=mul3(R,b+N+field)
        T=unit(v)
        agreement=dot(tri,unit(T[:,i]+T[:,j]+T[:,k]))
        facing=ratio*agreement
        angular=dot(T-target,T-target)
        radius=(.74*v0.norm(dim=-1).clamp(.75,1.)-dot(v,N0)).relu()
        diff=dot(T-N0,T-N0)
        limits=opt.bias*(.637-agreement).relu().square()*quality
        limits+=2.3*watch*(.31-agreement).relu().square()
        limits+=3.5*watch*(.151-facing).relu().square()
        err=opt.light*(angular+.021*diff)+.52*radius.square()
        err+=.35*(diff-opt.drift**2).relu().square()
        slope=(T[:,l]-T[:,r]).norm(dim=-1)
        seam=edge*(slope-bound).relu().square()
        loss=[(warm*err).sum(),(warm*limits).sum(),(warm*seam).sum(),
              .016*roles.square().sum()+.031*static.square().sum()]
        if report:
            ang=torch.rad2deg(torch.acos(dot(T,N0).clamp(-1.,1.)))
            return [round(float(c),4)for c in loss]+[int(((agreement<.60)&watch).sum()),
                 int(((agreement<.0)&watch).sum()),round(float(ang.max()),2)]
        return sum(loss)
    optimizer=torch.optim.LBFGS([static,roles],lr=.88,max_iter=opt.iters,history_size=17,
        line_search_fn='strong_wolfe',tolerance_grad=1.e-7,tolerance_change=1.e-8)
    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss=cost()
        loss.backward()
        return loss
    with torch.no_grad():before=cost(report=True)
    optimizer.step(closure)
    with torch.no_grad():
        print(p.id,p.n,len(sel),before,'to',cost(report=True),flush=True)
        return cost(final=True)


def run(a,folder,m,w,opt):
    for part in opt.parts:
        t=time.monotonic()
        p=patch(a,part)
        sel=selection(a,p,m,w,opt)
        dN,dn=fair(a,p,m,w,sel,opt)
        dn[np.abs(dn).max(-1)<.00014]=0.
        dN[np.abs(dN).max(-1)<.00003]=0.
        active=(np.abs(dn).max((0,2))>0.)|(np.abs(dN).max(1)>0.)
        active&=p.mask>.00001
        assert np.isfinite(dn).all() and np.isfinite(dN).all()
        file=folder/(opt.dest+'-'+part+'.npz')
        data=dict(ix=p.ix[active],rawIndex=a.first[p.ix[active]],names=p.names,
                  p=np.zeros_like(dn[:,active]),n=dn[:,active],baseP=np.zeros_like(dN[active]),baseN=dN[active])
        np.savez_compressed(file,**data)
        apply_patch(a,file)
        print('saved',part,active.sum(),'time',round(time.monotonic()-t,2),
              'peak GB',round(torch.cuda.max_memory_reserved()/1e9,3),flush=True)
        torch.cuda.empty_cache()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('src');ap.add_argument('dest')
    ap.add_argument('--who',choices=PAIR)
    ap.add_argument('--prior',nargs='+')
    ap.add_argument('--parts',nargs='+',default=['rear','roll','front'])
    for k,v in [('ridge',.0036),('blend',.52),('geo',.21),('light',.049),('bias',.38),('movie',3.4),
                ('rest',9.),('seam',.015),('drift',.45)]:
        ap.add_argument('--'+k,type=float,default=v)
    for k,v in [('fit',152),('anchor',31),('rare',124),('rounds',3),('iters',110)]:
        ap.add_argument('--'+k,type=int,default=v)
    opt=ap.parse_args()
    assert opt.dest.startswith('waistAstra')
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.176)
    with threadpool_limits(limits=1,user_api='blas'):
        for who in ([opt.who]if opt.who else PAIR):
            a,folder=start(who,BASE[who]if opt.src=='base'else opt.src,opt.dest)
            m,w,l=poses(a)
            m=a.canonical(m.astype(float),'Hips').astype('f')
            run(a,folder,m,w,opt)
            del a,m,w,l
            gc.collect()
            torch.cuda.empty_cache()
