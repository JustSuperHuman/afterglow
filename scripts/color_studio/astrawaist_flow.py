"""Pose-space fairing of compressed shorts and the surrounding skin.

Use resting geodesic support for a local tangent fit so folds on one leg
cannot attract the other leg. Minimize the high-frequency change in
curvature while allowing the fabric to redistribute along the flexing hip.
"""
import argparse
import gc
from types import SimpleNamespace
import time

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

from astrawaist_plate import BASE
from astrawaist_probe import poses
from domain import Patch
from elastic import diverse, maps, normal, threadpool_limits
from fit import apply_patch, dot, Linear, soft, indices
from rig import control_names
from studio import PAIR, SIDES, W, Skin, unit, mul3, tensor, to_np, step, norm
from tailor import reduce_patch
from touch_up import start


def boundary(a):
    x,y,z=a.p.T
    midplane=a.head('LeftUpLeg')[2]
    wall=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(y>a.knee+.116)
    core=(y<a.hh-.330)
    lumbar=(y<a.hh+.008)&(abs(x)<.065)&(z<midplane)
    rectus=(y<a.hh-.148)&(abs(x)<.088)&(z>midplane)
    return wall&(core|lumbar|rectus)


def controls(a,p,knee=False):
    names=control_names(a,'Pelvis','')+control_names(a,'Waist','')
    if knee:
        for s in SIDES:
            names.extend(control_names(a,'Knee',s))
    p.names=names
    p.cols=[a.names.index(k) for k in p.names]


def make_patch(a,group,knee=False):
    p=Patch(a,'Waist' if group in ('upper','center') else 'Pelvis','')
    p.id=group
    controls(a,p,knee)
    x,y,z=p.p.T
    y=y-1000.*a.hy
    z=z-1000.*a.head('LeftUpLeg')[2]
    u=abs(x)
    mr=a.who==PAIR[0]
    if group=='front':
        mask=step((101.-u)/38.)*step((z+17.)/39.)*step((y+187.)/43.)*step((62.-y)/38.)
    elif group=='rear':
        mask=step((74.-u)/33.)*step((-z+23.)/39.)*step((y+218.)/45.)*step((36.-y)/37.)
    elif group=='belt':
        mask=step((105.-u)/39.)*step((z-36.)/39.)*step((y+25.)/48.)*step((181.-y)/31.)
    elif group=='upper':
        mask=step((81.-u)/28.)*step((z-59.)/32.)*step((y-193.)/32.)*step((355.-y)/31.)
    elif group=='center':
        mask=step((85.-u)/31.)*step((z-44.)/42.)*step((y-13.)/42.)*step((346.-y)/38.)
        navel=np.hypot(x+4.,y-(139. if mr else 188.))
        mask*=.19+.81*step((navel-4.)/13.)
    elif group=='side':
        mask=step((u-87.)/44.)*step((z-1.)/40.)*step((y+117.)/56.)*step((136.-y)/39.)
    elif group=='roll':
        mask=step((u-57.)/28.)*step((162.-u)/26.)*step((z-20.)/27.)*step((y-3.)/28.)*step((107.-y)/30.)
    else:raise KeyError(group)
    p.mask=mask*boundary(a)[p.ix]
    reduce_patch(p,p.mask>1.e-5)
    return p


def selection(a,p,F,l,n,legacy):
    # Retain poses from each real motion, including the mid-repetition hip
    # break, and sample the rest of the angle bank by maximum distance.
    movie=np.arange(5503,5503+720)
    selected=np.unique(np.r_[movie[diverse(F[movie],max(13,n//6))],diverse(F,int(.65*n))])
    score=np.zeros(len(F))
    path=W/'metrics'/f'waistAstraInitial-{a.who}-strain.npz'
    if path.is_file():
        with np.load(path) as d:
            lut=np.zeros(len(a.p))
            lut[p.ix]=p.mask
            for key,weight in [('wide',3.),('tight',2.),('flip',8.),('collapsed',4.),('foreshortened',.55),('normal',.10)]:
                rows,cols,_=d[key].T
                idx=d['edges' if key in ('wide','tight') else 'faces'][cols.astype(int)]
                np.add.at(score,rows.astype(int),weight*lut[idx].mean(1))
    path=W/'metrics'/f'waistAstraInitial-{a.who}-contacts.npz'
    if path.is_file():
        with np.load(path) as d:
            rows=d['rows'];gx=d['geod'];iv=d['iv']
            np.add.at(score,rows,.64*lut[iv].mean(1)*(gx<32.))
    if legacy:
        return np.unique(np.r_[selected,np.argsort(-score)[:n//4]])
    delta=np.full(len(F),np.inf)
    for r in selected:
        delta=np.minimum(delta,((F-F[r])**2).sum(1))
    extra=[]
    for _ in range(max(n-len(selected),0)):
        row=int(np.argmax(delta**.45*(score+.013)**.47))
        extra.append(row)
        delta=np.minimum(delta,((F-F[row])**2).sum(1))
    return np.unique(np.r_[selected,np.array(extra,int)])


def tangent_operator(p,width):
    """A sparse MLS predictor that reproduces rigid and affine tangential motion."""
    i,j=p.edges.T
    D=sparse.csr_matrix((p.rest,(i,j)),shape=(p.n,p.n))
    D+=D.T
    a,b,c=p.faces.T
    area=np.linalg.norm(np.cross(p.p[b]-p.p[a],p.p[c]-p.p[a]),axis=1)
    measure=np.bincount(p.faces.ravel(),weights=np.repeat(area,3),minlength=p.n).clip(.5,250.)
    rows=[];cols=[];data=[]
    limit=3.2*width
    axes=np.eye(3)
    for n in range(0,p.n,128):
        indices=np.arange(n,min(n+128,p.n))
        paths=dijkstra(D,indices=indices,limit=limit)
        for k,d in zip(indices,paths):
            live=np.where(d<limit)[0]
            if len(live)<4:continue
            vec=p.p[live]-p.p[k]
            N=norm(p.ref[k])
            x=norm(np.cross(N,axes[np.argmin(abs(N))]))
            y=norm(np.cross(N,x))
            X=np.c_[np.ones(len(live)),vec@x/width,vec@y/width]
            r=d[live]/width
            weight=np.exp(-.5*r*r)*step((3.2-r)/.72)*measure[live]
            # Steeply opposed rest normals often lie on either side of a seam.
            weight*=.13+.87*step((p.ref[live]@N+.35)/.98)
            rule=X.T*weight
            stencil=np.linalg.solve(rule@X+np.diag([0.,.001,.001]),rule)[0]
            rows.append(np.full(len(live),k))
            cols.append(live)
            data.append(stencil)
    return sparse.csr_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),
                             shape=(p.n,p.n))


def sample_skin(a,p,m,w,rows):
    s=Skin(a,p.ix)
    val=[];rot=[]
    for n in range(0,len(rows),36):
        ix=rows[n:n+36]
        val.append(s.evaluate(m[ix],w[ix]))
        rot.append(maps(a,m[ix],p.ix))
    return torch.cat([h[0]for h in val])*1000.,torch.cat([h[1]for h in val]),torch.cat(rot)


def flow(a,p,m,w,sel,opt):
    Q,N,R=sample_skin(a,p,m,w,sel)
    l,r=indices(p.edges.T)
    i,j,k=indices(p.faces.T)
    P=tensor(p.p);mask=tensor(p.mask)
    length=(P[l]-P[r]).norm(dim=1).clamp_min(.08)
    A=torch.linalg.cross(P[j]-P[i],P[k]-P[i]).norm(dim=1).clamp_min(.03)
    edgewt=soft((length-.27)/.78)
    facewt=soft((A-.19)/.75)
    reg=mask[:,None]
    F=tensor(w[:,p.cols])
    X=F[indices(sel)]
    U=torch.linalg.eigh(.62*(F.T@F)/len(F)+.38*(X.T@X)/len(X))
    H=U.eigenvectors@torch.diag(torch.rsqrt(U.eigenvalues.clamp_min(0.)+opt.ridge))
    G=X@H
    M=tangent_operator(p,opt.width)
    S=Linear(sparse.eye(p.n)-M)
    def highpass(v):
        return S(v.transpose(0,1).reshape(p.n,-1)).view(p.n,-1,3).transpose(0,1)
    residue=highpass(Q)-mul3(R,S(P))
    # Predict a smoothed posed tangent plane. Keep the authored tangent where
    # the least-squares fit is ill-conditioned on a very sharp crease.
    smooth=Q-residue
    guide=unit(torch.linalg.cross(smooth[:,j]-smooth[:,i],smooth[:,k]-smooth[:,i]))
    axis=unit(N[:,i]+N[:,j]+N[:,k])
    guide=unit(.68*guide+.32*axis)
    base=(Q[:,l]-Q[:,r]).norm(dim=2)/length
    roles=torch.nn.Parameter(torch.zeros((len(H),p.n,3),device=Q.device))
    pose=tensor(np.where(sel>=5503,opt.movie,1.))[:,None]
    weight=torch.sqrt(mask)
    # Delicate, high-density seam loops can slide, but the atomised navel
    # and the top binding have a low deformation allowance.
    scale=torch.ones_like(mask)
    if p.id=='belt':
        x,y,z=P.T
        scale-=.65*soft((18.-x.abs())/9.)*soft((31.-(y-a.hy*1000.-112.).abs())/16.)
    def cost(parts=False):
        d=(G@roles.flatten(1)).view(len(sel),p.n,3)*reg
        shift=mul3(R,d)
        q=Q+shift
        v=shift.square().sum(-1)
        dn=dot(shift,N)
        pos=.0013*v+.0027*dn.square()+.025*(v.clamp_min(1.e-8).sqrt()-opt.limit).relu().square()
        diff=residue+highpass(shift)
        smooth=(diff.square().sum(-1)*weight*scale).mul(pose).sum()*opt.flow
        e=(q[:,l]-q[:,r]).norm(dim=2)/length
        edge=.045*(e-base).square()+.033*((e-1.45).relu().square()+(.59-e).relu().square())
        edge+=.48*((e-1.71).relu().square()+(.48-e).relu().square())
        edge+=opt.edge*((e-1.89).relu().square()+(.381-e).relu().square())
        face=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
        proj=dot(face,guide)
        area=face.norm(dim=2).clamp_min(.001)
        under=(.22-proj/A).relu()
        alignment=(.68-proj/area).relu()
        tri=.63*under.square()+.064*alignment.square()+3.4*(.12-area/A).relu().square()
        tri+=.16*(area/A-2.34).relu().square()
        tri+=opt.tri*((.144-dot(face,axis)/A).relu().square()+(.136-proj/A).relu().square())
        parts_=[smooth,(pos*pose).sum()*opt.anchor,(edge*edgewt*pose).sum(),(tri*facewt*pose).sum(),
                opt.shrink*(.017*roles.square().sum()+.005*(roles[:,l]-roles[:,r]).square().sum())]
        if parts:
            return np.round([float(x) for x in [*parts_,v.max().sqrt(),dn.abs().max()]],3).tolist()
        return sum(parts_)
    # Use a defined derivative at zero for the radial travel bound.
    opti=torch.optim.LBFGS([roles],lr=.94,max_iter=opt.iters,history_size=15,
                           line_search_fn='strong_wolfe',tolerance_change=1.e-6)
    def closure():
        opti.zero_grad(set_to_none=True)
        loss=cost()
        loss.backward()
        return loss
    with torch.no_grad():print('before',cost(True),flush=True)
    opti.step(closure)
    with torch.no_grad():
        print('after',cost(True),flush=True)
        d=to_np((H@roles.flatten(1)).view(roles.shape)*reg)
    assert np.isfinite(d).all()
    return d


def store(a,p,d,m,w,sel,folder,stamp,shade='refit'):
    F=w[:,p.cols]
    use=np.unique(np.r_[sel,diverse(F,123),np.arange(5503,5503+720,18)])
    use=use[use<len(m)]
    if shade=='fixed':
        dn=np.zeros_like(d)
    elif shade=='refit':
        from smooth_light import solve
        shape=np.ix_(p.cols,p.ix)
        baseline=a.morphs('POSITION')[shape].copy()
        a.morphs('POSITION')[shape]+=d*.001
        weight=np.where(use>=5503,2.1,1.)
        opt=SimpleNamespace(rounds=4,ridge=.092)
        dn=solve(a,p,m,w,use,weight,opt)
        a.morphs('POSITION')[shape]=baseline
    else:
        dn=normal(a,p.ix,p.faces,m[use],w[use],F[use],d,weights=np.where(use>=5503,3.,1.))
    dn[np.abs(dn).max(-1)<.00011]=0.
    d[np.abs(d).max(-1)<.00018]=0.
    valid=((np.abs(d).max((0,2))>.00018)|(np.abs(dn).max((0,2))>.00011))
    valid&=boundary(a)[p.ix]
    path=folder/(stamp+'-'+p.id+'.npz')
    np.savez_compressed(path,ix=p.ix[valid],rawIndex=a.first[p.ix[valid]],names=p.names,
                        p=d[:,valid]*.001,n=dn[:,valid])
    apply_patch(a,path)
    print('saved',path.name,valid.sum(),'max key',round(float(np.max(np.abs(d))),3),
          'max normal',round(float(np.max(np.abs(dn))),3),flush=True)


def run(opt):
    assert opt.dest.startswith('waistAstra')
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.176)
    for who in ([opt.who] if opt.who else PAIR):
        a,folder=start(who,BASE[who] if opt.src=='base'else opt.src,opt.dest)
        m,w,l=poses(a)
        m=a.canonical(m.astype(float),'Hips').astype('f')
        for group in opt.groups:
            t=time.monotonic()
            p=make_patch(a,group,opt.knee)
            F=w[:,p.cols]
            sel=selection(a,p,F,l,opt.samples,False)
            print(who,p.id,p.n,len(sel),'poses',flush=True)
            d=flow(a,p,m,w,sel,opt)
            torch.cuda.empty_cache()
            store(a,p,d,m,w,sel,folder,opt.dest,opt.shade)
            print('time',round(time.monotonic()-t,1),'peak GB',round(torch.cuda.max_memory_reserved()/1e9,3),flush=True)
            torch.cuda.empty_cache()
        del a,m,w,p
        gc.collect()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('src');parser.add_argument('dest')
    parser.add_argument('--who',choices=PAIR)
    parser.add_argument('--groups',nargs='+',default=['front'])
    parser.add_argument('--knee',action='store_true')
    parser.add_argument('--samples',type=int,default=110)
    parser.add_argument('--iters',type=int,default=143)
    parser.add_argument('--shade',choices=['refit','adjust'],default='refit')
    for name,value in [('ridge',.00085),('movie',3.),('width',8.6),('anchor',1.),('limit',6.1),('flow',.041),('edge',5.2),('tri',.16),('shrink',1.)]:
        parser.add_argument('--'+name,type=float,default=value)
    with threadpool_limits(limits=1,user_api='blas'):
        run(parser.parse_args())
