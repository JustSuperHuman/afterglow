"""Repair isolated custom normals left pointing through the skin.

Keep the surface fixed. Only vertices whose old bind normal diverges from
the incident area-weighted geometric normal are touched. Fit control
residuals using the full solved and test-pose library, including the
submillimetre triangles inside the navel and front seam.
"""
import argparse
import gc
import time

import numpy as np
import torch

from astrawaist_flow import (PAIR,W,Patch,apply_patch,boundary,controls,dot,indices,
    mul3,norm,poses,reduce_patch,sample_skin,start,tensor,threadpool_limits,to_np,unit)
from clay import vertex_normals
from types import SimpleNamespace


def region(a,part,opt):
    p=Patch(a,'Pelvis','')
    p.id=part
    controls(a,p,part=='front')
    v=vertex_normals(p.p,p.faces)
    x,y,z=p.p.T
    front=(z>46.)&(abs(x)<65.)
    wall=front&(y>1000.*a.hy+90.) if part=='navel' else front&(y<1000.*a.hy+30.)
    if part=='navel':wall&=(abs(x)<18.)&(abs(y-1095.)<15.)
    else:wall&=(abs(y-885.)<40.)
    threshold=opt.navel if part=='navel' else opt.threshold
    p.mask=(((p.ref*v).sum(1)<threshold)&boundary(a)[p.ix]&wall).astype(float)
    if not p.mask.any():return None
    reduce_patch(p,p.mask>.5)
    return p


def dynamic(a,prior,opt):
    """Partition the occasional extreme fold by material location, with
    neighboring triangles left in the fit as continuity constraints."""
    with np.load(W/'metrics'/f'{prior}-{a.who}-strain.npz') as d:
        r,j,c=d['normal'].T
        ids=np.unique(d['faces'][j[c<opt.adaptive].astype(int)])
    x,y,z=a.p[ids].T
    dy=y-a.hy
    dz=z-a.head('LeftUpLeg')[2]
    group=np.where(dy>.075,0,np.where(abs(x)>.125,1,np.where(dz>.035,2,3)))
    for k in np.unique(group):
        members=ids[group==k]
        # The ordering is material-local in x. Limit the working set for
        # the complete pose bank to a few hundred incident triangles.
        order=members[np.argsort(a.p[members,0])]
        for j,subset in enumerate(np.array_split(order,int(np.ceil(len(order)/opt.batch)))):
            p=Patch(a,'Pelvis','')
            controls(a,p,True)
            p.id=f'field{k}-{j}'
            p.mask=(np.isin(p.ix,subset)&boundary(a)[p.ix]).astype(float)
            if not p.mask.any():continue
            reduce_patch(p,p.mask>.5)
            yield p


def adjust(a,p,m,w,opt):
    rows=np.arange(len(m))
    face=p.faces[(p.mask[p.faces]>.5).any(1)]
    ids=np.flatnonzero(p.mask>.5)
    near=np.unique(face)
    local=np.full(p.n,-1)
    local[near]=np.arange(len(near))
    Q,N,R=sample_skin(a,SimpleNamespace(ix=p.ix[near]),m,w,rows)
    lut=np.zeros(p.n,int)
    lut[ids]=np.arange(len(ids))+1
    i,j,k=indices(local[face].T)
    a0,b0,c0=indices(lut[face].T)
    n=len(ids)
    # Recompute the complete geometric fan for every changed normal.
    triangles=torch.linalg.cross(Q[:,j]-Q[:,i],Q[:,k]-Q[:,i])
    device=Q.device
    physical=torch.zeros((len(Q),n+1,3),device=device)
    for l in (a0,b0,c0):physical.index_add_(1,l,triangles)
    geom=unit(physical[:,1:])
    face_unit=unit(triangles)
    P=tensor(p.p[near])
    radius=torch.linalg.cross(P[j]-P[i],P[k]-P[i]).norm(dim=-1)
    ratio=triangles.norm(dim=-1)/radius.clamp_min(.0001)
    valid=(radius>.47)
    normals=N[:,i]+N[:,j]+N[:,k]
    ix=indices(local[ids])
    old=N[:,ix]
    nb=len(face)
    def neighbors(v):
        buf=torch.cat((torch.zeros_like(v[:,:1]),v),dim=1)
        return buf[:,a0]+buf[:,b0]+buf[:,c0]
    static=normals-neighbors(old)
    coef=tensor(w[:,p.cols])
    oldctrl=tensor(a.morphs('NORMAL')[:,p.ix[ids]]).flatten(1)
    pre=(tensor(w)@oldctrl).view(len(w),n,3)
    V=R[:,ix]
    del Q,N,R,triangles,physical
    origin=tensor(p.ref[ids])
    target=tensor(vertex_normals(p.p,p.faces)[ids])
    alpha=torch.nn.Parameter(torch.zeros((n,3),device=device))
    W=coef.T@coef/len(coef)
    v,u=torch.linalg.eigh(W)
    H=u@torch.diag(torch.rsqrt(v.clamp_min(0.)+opt.ridge))
    G=coef@H
    roles=torch.nn.Parameter(torch.zeros((len(p.cols),n,3),device=device))
    # The first row always represents the exact bind pose.
    gamma=tensor(np.r_[86.,np.ones(5503),np.full(len(m)-5504,opt.movie)])[:,None]
    weight=torch.where(valid,1.,.23)
    goal=unit(.17*geom+.83*old) if opt.adaptive else unit(.91*geom+.09*old)
    def cost(report=False,old_only=False,save=False):
        root=origin if old_only or opt.adaptive else unit(target+alpha)
        if save:
            return to_np(root-origin),to_np((H@roles.flatten(1)).view(roles.shape))
        delta=(G@roles.flatten(1)).view(len(w),n,3)
        v=mul3(V,root+pre+delta)
        T=unit(v)
        C=dot(face_unit,unit(static+neighbors(T)))
        projected=C*ratio
        dev=dot(geom,T)
        surf=opt.bias*((.625 if opt.adaptive else .654)-C).relu().square()+3.3*(.27-C).relu().square()
        surf+=7.1*(.152-projected).relu().square()
        pose_gap=(.64-v.norm(dim=-1)).relu().square()
        shape=.061*(1.-dot(goal,T))+.28*(.81-dev).relu().square()+pose_gap
        if opt.adaptive:
            drift=dot(T,old)
            shape=.034*(1.-dot(goal,T))+.037*(.70-dev).relu().square()+.16*pose_gap
            shape+=1.7*(.867-drift).relu().square()
        basic=.044*dot(alpha,alpha).sum()+.0028*roles.square().sum()
        basic+=.00018*(H@roles.flatten(1)).square().sum()
        reg=basic*len(w)
        loss=[(gamma*weight*surf).sum(),(gamma*shape).sum(),reg]
        if report:
            return dict(cos=round(float(C.min()),4),flip=int((C<0.).sum()),
                normal=int((C<.6).sum()),marked=int((C[:,valid]<.6).sum()),
                projected=int((projected[:,valid]<.13).sum()),shortest=round(float(v.norm(dim=-1).min()),4),
                alignBind=round(float(dev[0].min()),4),loss=[round(float(c),3)for c in loss])
        return sum(loss)
    optimizer=torch.optim.LBFGS([alpha,roles],lr=.86,max_iter=opt.iters,history_size=15,
                 line_search_fn='strong_wolfe',tolerance_grad=1.e-7,tolerance_change=1.e-7)
    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss=cost()
        loss.backward()
        return loss
    with torch.no_grad():
        print(p.id,n,'vertices',nb,'faces. before',cost(report=True,old_only=True),flush=True)
    optimizer.step(closure)
    with torch.no_grad():
        print(p.id,'after',cost(report=True),flush=True)
        b,d=cost(save=True)
    d[np.abs(d).max(-1)<.00012]=0.
    assert np.isfinite(d).all() and np.isfinite(b).all()
    result=dict(ix=p.ix[ids],rawIndex=p.vertices[ids],names=p.names,p=np.zeros_like(d),n=d)
    if not opt.adaptive:result.update(baseP=np.zeros_like(b),baseN=b)
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('src');ap.add_argument('dest')
    ap.add_argument('--who',choices=PAIR,default=PAIR[0])
    ap.add_argument('--adaptive',type=float,default=0.)
    ap.add_argument('--batch',type=int,default=55)
    ap.add_argument('--prior')
    ap.add_argument('--parts',nargs='+',default=['navel','front'])
    ap.add_argument('--threshold',type=float,default=.91)
    ap.add_argument('--navel',type=float,default=.91)
    ap.add_argument('--movie',type=float,default=2.3)
    ap.add_argument('--bias',type=float,default=.56)
    ap.add_argument('--ridge',type=float,default=.0025)
    ap.add_argument('--iters',type=int,default=137)
    opt=ap.parse_args()
    assert opt.dest.startswith('waistAstra')
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.176)
    with threadpool_limits(limits=1,user_api='blas'):
        a,folder=start(opt.who,opt.src,opt.dest)
        m,w,l=poses(a)
        m=np.concatenate((a.bind(),a.canonical(m.astype(float),'Hips'))).astype('f')
        w=np.vstack((np.zeros(len(a.names)),w))
        patches=dynamic(a,opt.prior or opt.src,opt) if opt.adaptive else (region(a,part,opt)for part in opt.parts)
        for p in patches:
            t=time.monotonic()
            if p is None:continue
            part=p.id
            data=adjust(a,p,m,w,opt)
            file=folder/(opt.dest+'-'+part+'.npz')
            np.savez_compressed(file,**data)
            apply_patch(a,file)
            print('saved',part,'key',round(float(np.abs(data['n']).max()),3),
                'base',round(float(np.abs(data.get('baseN',0.)).max()),3),
                'time',round(time.monotonic()-t,2),'peak GB',round(torch.cuda.max_memory_reserved()/1e9,3),flush=True)
            gc.collect()
            torch.cuda.empty_cache()
