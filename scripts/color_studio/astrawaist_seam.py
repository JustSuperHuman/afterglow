"""Re-space tightly bunched material loops over a small patch and its pose field.

The same positive stencil acts in neutral and in posed space. Regress the
difference through the exact inverse of the blended skin map. The seam
keeps moving with the cloth as fabric compresses, including between keys.
"""
import argparse
import gc
import time
import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

from astrawaist_flow import (BASE,PAIR,Patch,apply_patch,boundary,controls,diverse,
    maps,mul3,norm,poses,reduce_patch,Skin,start,step,tensor,threadpool_limits,to_np,unit)
from clay import vertex_normals
from fit import Linear
from smooth_light import solve
from types import SimpleNamespace


def zone(a,part):
    p=Patch(a,'Pelvis','')
    controls(a,p)
    p.id=part
    x,y,z=p.p.T
    if part=='rear':
        dist=np.sqrt(((x+3.4)/21.)**2+((y-909.)/59.)**2+((z+91.)/27.)**2)
    elif part=='front':
        dist=np.sqrt(((x+3.)/65.)**2+((y-880.)/32.)**2+((z-95.)/30.)**2)
    elif part=='navel':
        dist=np.sqrt(((x+4.)/5.)**2+((y-1095.6)/6.)**2+((z-157.5)/6.)**2)
    elif part=='roll':
        dist=np.sqrt(((abs(x+4.)-109.)/24.)**2+((y-1006.)/16.)**2+((z-101.)/24.)**2)
    elif part=='seat':
        dist=np.sqrt(((x+2.9)/20.)**2+((y-916.)/49.)**2+((z+91.)/35.)**2)
        controls(a,p,True)
    elif part=='hem':
        # The inner cuff turns inward through two 2 mm rings between
        # adjacent 5 mm loops. Re-space only this short run on each leg.
        dist=np.sqrt(((abs(x+4.65)-31.)/28.)**2+((y-808.5)/24.)**2+((z+37.)/32.)**2)
        controls(a,p,True)
        p.names=[name for name in p.names if not name.endswith(('Knee45','Knee48'))]
        p.cols=[a.names.index(k) for k in p.names]
    else:raise ValueError(part)
    p.mask=step((1.-dist)/.66)*boundary(a)[p.ix]
    reduce_patch(p,p.mask>1.e-6)
    return p


def stencil(p,opt):
    if opt.width and p.id=='seat':
        # Use a horizontal fabric coordinate on the rear panel. The inner
        # row is extremely dense so area weighting prevents oversampling it.
        i,j=p.edges.T
        D=sparse.csr_matrix((p.rest,(i,j)),shape=(p.n,p.n))
        D+=D.T
        u,v,w=p.faces.T
        area=np.linalg.norm(np.cross(p.p[v]-p.p[u],p.p[w]-p.p[u]),axis=1)
        weight=np.bincount(p.faces.ravel(),np.repeat(area,3),minlength=p.n).clip(.22,82.)
        width=opt.width
        groups=[]
        active=np.flatnonzero(p.mask>1.e-6)
        for n in range(0,len(active),96):
            which=active[n:n+96]
            d=dijkstra(D,indices=which,limit=3.5*width)
            for k,dist in zip(which,d):
                v=np.where(np.isfinite(dist))[0]
                delta=(p.p[v]-p.p[k])/width
                X=np.c_[np.ones(len(v)),delta[:,:2]]
                r=np.sqrt((dist[v]/width)**2+delta[:,1]**2)
                W=weight[v]*np.exp(-.5*r*r)*step((3.5-r)/.68)
                L=X.T*W
                kernel=np.linalg.solve(L@X+np.diag([0.,.001,.001]),L)[0]
                kernel[v==k]-=1.
                groups.append(np.c_[np.full(len(v),k),v,opt.alpha*p.mask[k]*kernel])
        a,b,c=np.concatenate(groups).T
        return sparse.csr_matrix((c,(a.astype(int),b.astype(int))),shape=(p.n,p.n))
    i,j=p.edges.T
    wt=1./p.rest.clip(.9 if p.id!='navel' else .12,12.)**opt.power
    G=sparse.csr_matrix((wt,(i,j)),shape=(p.n,p.n))
    G=G+G.T
    M=sparse.diags(1./np.maximum(G.sum(1).A1,1.e-6))@G
    I=sparse.eye(p.n)
    step_matrix=I+sparse.diags(opt.alpha*p.mask)@(M-I)
    return step_matrix.tocsr()**opt.steps-I


def field(a,p,m,w,rows,op,P,opt):
    T=Linear(op)
    skin=Skin(a,p.ix,normals=False)
    rhs=[]
    for k in range(0,len(rows),48):
        ix=rows[k:k+48]
        Q=skin.evaluate(m[ix],w[ix],False)[0]*1000.
        R=maps(a,m[ix],p.ix)
        D=T(Q.transpose(0,1).reshape(p.n,-1)).view(p.n,-1,3).transpose(0,1)
        inv=R.transpose(-1,-2)
        A=inv@R+torch.eye(3,device=R.device)*.001
        bind=torch.linalg.solve(A,mul3(inv,D)[...,None])[...,0]
        rhs.append((bind-tensor(P)).flatten(1))
    rhs=torch.cat(rhs)
    X=tensor(w[rows][:,p.cols])
    gamma=tensor(np.where(rows>=5503,2.,1.))[:,None]
    left=X.T*gamma.T
    fit=torch.linalg.solve(left@X+torch.eye(len(p.cols),device=X.device)*opt.ridge,left)
    d=to_np((fit@rhs).view(len(p.cols),p.n,3))
    return d


def patch(a,folder,part,m,w,opt):
    p=zone(a,part)
    F=w[:,p.cols]
    rows=np.unique(np.r_[diverse(F,331),np.arange(5503,5503+720,13)])
    D=stencil(p,opt)
    P=D@p.p
    d=field(a,p,m,w,rows,D,P,opt)
    keep=p.mask>1.e-6
    d[:,~keep]=0.
    P[~keep]=0.
    n0=vertex_normals(p.p,p.faces)
    n1=vertex_normals(p.p+P,p.faces)
    # A handful of original custom normals point across the loop into the
    # far panel. Do not preserve those offsets when the loop is opened.
    clean=step((.996-(p.ref*n0).sum(1))/.032)*step(p.mask/.25)
    dN=norm(n1+(p.ref-n0)*(1.-clean[:,None]))-p.ref
    follow=keep.copy()
    for _ in range(1):follow[np.unique(p.faces[follow[p.faces].any(1)])]=True
    dN[~follow]=0.
    angle=np.rad2deg(np.arccos(np.clip(np.sum(p.ref*(p.ref+dN),1),-1.,1.)))
    print(part,'core',keep.sum(),'base mm',np.round(np.linalg.norm(P,axis=1).max(),3),
          'normal',np.round(angle.max(),2),'key mm',round(float(np.abs(d).max()),3),flush=True)
    side=np.ix_(p.cols,p.ix)
    oldP=a.p[p.ix].copy()
    oldN=a.N[a.first[p.ix]].copy()
    oldD=a.morphs()[side].copy()
    a.p[p.ix]=oldP+P*.001
    a.N[a.first[p.ix]]=norm(oldN+dN)
    a.morphs()[side]=oldD+d*.001
    weight=np.where(rows>=5503,1.5,1.)
    active=p.mask.copy()
    active[np.unique(p.faces[(active[p.faces]>.7).any(1)])]=1.
    p.mask=active
    dn=solve(a,p,m,w,rows,weight,SimpleNamespace(rounds=5,ridge=.035))
    a.p[p.ix]=oldP
    a.N[a.first[p.ix]]=oldN
    a.morphs()[side]=oldD
    assert np.isfinite(dn).all()
    dn[np.abs(dn).max(-1)<.00010]=0.
    d[np.abs(d).max(-1)<.00012]=0.
    live=(np.abs(d).max((0,2))>.00012)|(np.abs(dn).max((0,2))>.0001)
    live|=(np.abs(P).max(1)>.00001)|(np.abs(dN).max(1)>.00002)
    live&=boundary(a)[p.ix]
    file=folder/(opt.dest+'-'+p.id+'.npz')
    np.savez_compressed(file,ix=p.ix[live],rawIndex=p.vertices[live],names=p.names,
        p=d[:,live]*.001,n=dn[:,live],baseP=P[live].astype('f')*.001,baseN=dN[live].astype('f'))
    apply_patch(a,file)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('src');ap.add_argument('dest')
    ap.add_argument('--parts',nargs='+',default=['rear','front'])
    ap.add_argument('--steps',type=int,default=7)
    ap.add_argument('--alpha',type=float,default=.45)
    ap.add_argument('--ridge',type=float,default=.043)
    ap.add_argument('--power',type=float,default=.36)
    ap.add_argument('--width',type=float,default=0.)
    opt=ap.parse_args()
    assert opt.dest.startswith('waistAstra')
    torch.set_num_threads(4)
    with threadpool_limits(limits=1,user_api='blas'):
        who=PAIR[0]
        a,folder=start(who,BASE[who] if opt.src=='base'else opt.src,opt.dest)
        m,w,l=poses(a)
        m=a.canonical(m.astype(float),'Hips').astype('f')
        for part in opt.parts:
            patch(a,folder,part,m,w,opt)
            torch.cuda.empty_cache()
