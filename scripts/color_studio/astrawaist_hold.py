"""Adaptive active-set correction of near-flat triangles on a moving material patch."""
import argparse
import gc
import time

import numpy as np
import torch
from scipy import sparse

from astrawaist_flow import (
    BASE, PAIR, Skin, W, boundary, diverse, dot, indices, Linear, make_patch,
    mul3, poses, reduce_patch, sample_skin, soft, start, step, store, tensor,
    threadpool_limits, to_np, unit)
from critical import measure,region_values


def inspect(a,p,m,w,opt):
    skin=Skin(a,p.ix)
    S=region_values(p)
    le,ar,me,mf=S[5:]
    live=(le>.69)&(me>.0001)
    wall=(ar>.425)&(mf>.0001)
    ev=torch.zeros_like(le);fv=torch.zeros_like(ar)
    ie,ig=[torch.zeros_like(v,dtype=torch.int64)for v in (le,ar)]
    ranking=[]
    sums=torch.zeros((2,8),device=le.device)
    for n in range(0,len(w),96):
        sl=slice(n,n+96)
        q,N=skin.evaluate(m[sl],w[sl])
        e,b,c,v=measure(1000.*q,N,S)
        x=((e-opt.high).relu()+1.20*(opt.low-e).relu())*live
        y=((opt.under-b).relu()+.21*(opt.align-c).relu()+.50*(opt.raw-v).relu())*wall
        peakE,rE=x.max(0);peakF,rF=y.max(0)
        ie=torch.where(peakE>ev,rE+n,ie)
        ig=torch.where(peakF>fv,rF+n,ig)
        ev=torch.maximum(ev,peakE);fv=torch.maximum(fv,peakF)
        ranking.append(x.square().sum(1)+2.*y.square().sum(1))
        k=max(0,min(len(q),5503-n))
        for j,t in enumerate([e>2.,e<.35,c<0.,v<.10,b<.1,c<.5,e>opt.high,e<opt.low]):
            count=t&(live if j in (0,1,6,7) else wall)
            sums[0,j]+=count[:k].sum()
            sums[1,j]+=count[k:].sum()
    risk=to_np(torch.cat(ranking));ev=to_np(ev);fv=to_np(fv)
    er=to_np(ie);fr=to_np(ig)
    r=np.bincount(np.r_[er,fr],weights=np.r_[ev,fv],minlength=len(w))
    hot=np.unique(np.r_[p.edges[ev>0].ravel(),p.faces[fv>0].ravel()])
    print(p.id,'bank + film / long short flip collapse proj shading h l',to_np(sums).astype(int).tolist(),
          'hot',len(hot),'peak',np.round([ev.max(),fv.max()],3),flush=True)
    if opt.stop_clean and not torch.any(sums[:,:4]):
        hot=hot[:0]
    return risk,r,hot


def shrink(p,hot,rings):
    x=np.zeros(p.n)
    x[hot]=1.
    for factor in (1.,.88,.56,.31,.16,.078)[:rings]:
        v=np.unique(p.edges[(x[p.edges]>0).any(1)])
        x[v]=np.maximum(x[v],factor)
    p.mask*=x
    reduce_patch(p,p.mask>.00001)


def choose(F,risk,r,opt):
    rank=risk**.42*(r+.011)**.55
    rank[5503:]*=2.7
    hot=np.flatnonzero(rank>0)
    key=np.r_[diverse(F,opt.free),diverse(F[5503:6223],opt.anchor)+5503]
    if len(hot)>opt.sample:
        Y=F[hot]
        chosen=[]
        dist=np.full(len(Y),1.)
        R=rank[hot]
        for _ in range(opt.sample):
            k=int(np.argmax((.00001+dist)**.31*R))
            if R[k]<=0:break
            chosen.append(hot[k]);R[k]=0.
            dist=np.minimum(dist,((Y-Y[k])**2).sum(1))
        hot=np.asarray(chosen,int)
    return np.unique(np.r_[key,hot])


def optimize(a,p,m,w,sel,opt,planes=None):
    Q,N,R=sample_skin(a,p,m,w,sel)
    S=region_values(p)
    l,r,i,j,k,L,A,ew,fw=S
    et=(ew>.0)*soft((L-.34)/.34)
    ft=(fw>.0)*soft((A-.20)/.23)
    scale=tensor(p.mask)[:,None]
    X=tensor(w[:,p.cols])
    F=X[indices(sel)]
    v,u=torch.linalg.eigh(.71*(X.T@X)/len(X)+.29*(F.T@F)/len(F))
    H=u@torch.diag(torch.rsqrt(v.clamp_min(0.)+opt.ridge))
    G=F@H
    roles=torch.nn.Parameter(torch.zeros((len(H),p.n,3),device=Q.device))
    cells=unit(N[:,i]+N[:,j]+N[:,k])
    D=Linear(sparse.eye(p.n)-p.smooth_operator())
    wgt=tensor(np.where(sel>=5503,opt.movie,1.))[:,None]
    print('batch',len(sel),p.n,len(H),flush=True)
    def cost(parts=False):
        v=(G@roles.flatten(1)).view(len(sel),p.n,3)*scale
        dx=mul3(R,v)
        q=Q+dx
        e=(q[:,l]-q[:,r]).norm(dim=-1)/L
        anchor=q[:,i]
        face=torch.linalg.cross(q[:,j]-anchor,q[:,k]-anchor)
        d=dot(face,cells)
        B=d/A
        area=face.norm(dim=-1).clamp_min(.00001)
        cos=d/area
        raw=area/A
        edge=2.5*(e-opt.high+.015).relu().square()+4.2*(opt.low+.009-e).relu().square()
        edge+=.032*((e-opt.high+.063).relu().square()+(.059+opt.low-e).relu().square())
        edge+=6.*(e-1.985).relu().square()+8.*(.354-e).relu().square()
        if opt.energy>0.:
            edge+=opt.energy*((e-1.30).relu().square()+(.69-e).relu().square())
        tri=4.2*(opt.under+.011-B).relu().square()+2.4*(opt.raw+.011-raw).relu().square()
        tri+=.20*(opt.align+.072-cos).relu().square()+.005*(.71-cos).relu().square()
        tri+=6.3*(.016-B).relu().square()+.19*(.04-cos).relu().square()
        E=(edge*wgt*et).sum()
        T=(tri*wgt*ft).sum()
        sq=dx.square().sum(-1)
        lap=D(dx.transpose(0,1).reshape(p.n,-1)).view(p.n,-1,3).transpose(0,1)
        pos=.00031*sq+.00115*dot(dx,N).square()
        pos+=.0075*lap.square().sum(-1)+.006*(sq-opt.limit**2).relu()
        if opt.movie_bound>0.:
            pos+=.067*(sq-opt.movie_bound**2).relu()*(wgt>1.)
        reg=opt.scale*((pos*wgt).sum()+.023*roles.square().sum()
                       +.004*(roles[:,l]-roles[:,r]).square().sum())
        terms=[E,T,reg]
        if planes is not None:
            contact=planes(q)
            terms.append(contact)
        if parts:
            return np.round([float(x) for x in [*terms,sq.max().sqrt(),dot(dx,N).abs().max()]],4).tolist()
        return sum(terms)
    optimizer=torch.optim.LBFGS([roles],lr=.88,max_iter=opt.iters,history_size=18,
               line_search_fn='strong_wolfe',tolerance_grad=1.e-7,tolerance_change=1.e-8)
    def closure():
        optimizer.zero_grad(set_to_none=True)
        val=cost()
        val.backward()
        return val
    with torch.no_grad():before=cost(True)
    optimizer.step(closure)
    with torch.no_grad():
        print('fit',before,'to',cost(True),flush=True)
        d=to_np((H@roles.flatten(1)).view(roles.shape)*scale)
        assert np.isfinite(d).all()
        return d


def solve(a,folder,m,w,opt):
    for group in opt.groups:
        t=time.monotonic()
        history=np.empty(0,int)
        for rnd in range(opt.rounds+1):
            p=make_patch(a,group,opt.knee and group in ('front','rear'))
            if opt.knee and not opt.first_bend:
                p.names=[name for name in p.names if not name.endswith(('Knee45','Knee48'))]
                p.cols=[a.names.index(name) for name in p.names]
            risk,rank,hot=inspect(a,p,m,w,opt)
            if rnd==opt.rounds or not len(hot):break
            shrink(p,hot,opt.rings)
            sel=choose(w[:,p.cols],risk,rank,opt)
            if opt.history:
                sel=np.unique(np.r_[history,sel])
                if len(sel)<opt.history:history=sel
            planes=None
            if opt.guard or opt.guard_rows:
                from astrawaist_contact import guard, cost
                keep=guard(a,p,m,w,opt)
                if keep is not None:
                    sel=np.unique(np.r_[sel,keep[0]])
                    planes=cost(p,sel,[keep],opt,weight=opt.guard_weight)
            d=optimize(a,p,m,w,sel,opt,planes)
            torch.cuda.empty_cache()
            store(a,p,d,m,w,sel,folder,opt.dest+f'-{rnd}',opt.shade)
            torch.cuda.empty_cache()
            print('time',round(time.monotonic()-t,2),'peak GB',round(torch.cuda.max_memory_reserved()/1e9,3),flush=True)


def parse():
    parser=argparse.ArgumentParser()
    parser.add_argument('src');parser.add_argument('dest')
    parser.add_argument('--who',choices=PAIR)
    parser.add_argument('--groups',nargs='+',default=['front','rear','belt','upper'])
    parser.add_argument('--knee',action='store_true')
    parser.add_argument('--first-bend',action='store_true')
    parser.add_argument('--guard',nargs='+')
    parser.add_argument('--guard-rows',type=int,nargs='+',default=[])
    parser.add_argument('--guard-weight',type=float,default=.5)
    parser.add_argument('--movie-bound',type=float,default=0.)
    parser.add_argument('--energy',type=float,default=0.)
    parser.add_argument('--shade',choices=['adjust','refit','fixed'],default='adjust')
    parser.add_argument('--stop-clean',action='store_true')
    for name,value in [('scale',1.),('low',.365),('high',1.962),('under',.132),('align',.258),
                        ('raw',.132),('ridge',.0018),('movie',2.6),('limit',2.3)]:
        parser.add_argument('--'+name,type=float,default=value)
    for name,value in [('sample',273),('free',65),('anchor',21),('iters',212),('rings',3),('rounds',3),('history',0)]:
        parser.add_argument('--'+name,type=int,default=value)
    return parser


def run(opt,action=solve):
    assert opt.dest.startswith('waistAstra')
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.176)
    for who in ([opt.who] if opt.who else PAIR):
        a,folder=start(who,BASE[who] if opt.src=='base'else opt.src,opt.dest)
        m,w,l=poses(a)
        m=a.canonical(m.astype(float),'Hips').astype('f')
        action(a,folder,m,w,opt)
        del a,m,w,l
        gc.collect()
        torch.cuda.empty_cache()


if __name__=='__main__':
    with threadpool_limits(limits=1,user_api='blas'):
        run(parse().parse_args())
