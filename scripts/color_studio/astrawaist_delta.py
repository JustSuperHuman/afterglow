"""Read-only checks restricted to the moving fans and a material border."""
import argparse
import gc
import json
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from bend_view import ready
from collision import Surface,set_num_threads
from fit import apply_patch
from film_check import motions
from pose_bank import bank,between
from setlist import programs
from studio import PAIR,W,Skin,to_np,unit


def read(a,ids,path,current):
    m,w,l=bank(a,'pathTrialJ')
    L,M,F=motions(a,['staged19'])
    wanted={v.slug for v in programs[a.who]}|{'switch','release'}
    use=np.array([k.split('/')[1] in wanted for k in L])
    labels=[label for label,test in zip(L,use)if test]
    if not current:
        m=np.concatenate([m,M[use]])
        w=np.concatenate([w,F[use]])
        l=l+labels
    else:
        mids=[]
        for slug in sorted(wanted):
            rows=np.flatnonzero([name.startswith('staged19/'+slug+'/')for name in L])
            mids.append(between(a,M[rows].astype(float)))
        middle=np.concatenate(mids)
        m=np.concatenate([M[use],middle])
        w=np.concatenate([F[use],np.stack([a.weights(q)for q in middle])])
        l=labels+['interpolated/'+str(i)for i in range(len(middle))]
    m=a.canonical(m.astype(float),'Hips').astype('f')
    return m,w,l


def assess(who,opt):
    t=time.monotonic()
    a=ready(who,opt.tag)
    path=W/'work'/opt.tag/who/(opt.tag+'-Side.npz')
    with np.load(path)as d:
        ids=d['ix']
    m,w,l=read(a,ids,path,opt.current)
    if opt.wide:m=m[:5503];w=w[:5503];l=l[:5503]
    active=np.zeros(len(a.p),bool);active[ids]=True
    edges=a.edges[active[a.edges].any(1)]
    f=a.f[active[a.f].any(1)]
    near=np.zeros(len(active),bool)
    if opt.halo:
        near=cKDTree(a.p[ids]).query(a.p,distance_upper_bound=opt.halo*.001)[0]<np.inf
        near&=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
    if opt.current or opt.wide:
        x,y,z=a.p.T
        near=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(y>a.hy-.421)&(y<a.hy+.35)
    near[f.ravel()]=True
    verts=np.flatnonzero(near)
    lookup=np.full(len(a.p),-1)
    lookup[verts]=np.arange(len(verts))
    e=lookup[edges]
    faces=lookup[f]
    full=a.f[near[a.f].all(1)]
    allfaces=lookup[full]
    skin=Skin(a,verts,device='cpu')
    # Only count edge/face intersections touching the changed fans.
    if opt.halo:
        wall=Surface(a.p[verts],allfaces,e)
        ring=Surface(a.p[verts],faces)
        allsurf=Surface(a.p[verts],allfaces)
        source=allsurf.edges[~active[verts][allsurf.edges].any(1)]
        shell=Surface(a.p[verts],faces,source)
    u,v=e.T
    i,j,k=faces.T
    P=skin.p*1000.
    L=(P[u]-P[v]).norm(dim=-1)
    A=torch.linalg.cross(P[j]-P[i],P[k]-P[i]).norm(dim=-1)
    live=(L>.72)
    print(who,len(verts),'vertices',len(faces),'faces',len(e),'edges',flush=True)
    totals=[];worst=[];hits=[]
    for n in range(0,len(m),48):
        sl=slice(n,n+48)
        q,N=skin.evaluate(m[sl],w[sl])
        q*=1000.
        length=(q[:,u]-q[:,v]).norm(dim=-1)/L
        E=length[:,live]
        face=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
        r=face.norm(dim=-1).clamp_min(.000001)
        proj=(face*unit(N[:,i]+N[:,j]+N[:,k])).sum(-1)
        B=proj/A
        C=proj/r
        D=r/A
        count=torch.stack([(E<.35).sum(1),(E>2.).sum(1),(B<.13).sum(1),(C<0.).sum(1),(D<.10).sum(1),
                           (E<.395).sum(1),(E>1.92).sum(1),(C<.6).sum(1)],dim=1)
        totals.append(to_np(count))
        worst.append(to_np(torch.stack([E.min(1).values,E.max(1).values,B.min(1).values,C.min(1).values],dim=1)))
        if opt.halo:
            hits.extend((wall.count(to_np(q))+shell.count(to_np(q))).tolist())
        if n%1344==0:print(who,n,round(time.monotonic()-t,1),flush=True)
    totals=np.concatenate(totals);worst=np.concatenate(worst)
    result={}
    groups=[('library',0,5503),('film',5503,len(m))]
    if opt.wide:groups=groups[:1]
    if opt.current:groups=[('film',0,840),('midpoints',840,len(m))]
    for key,start,end in groups:
        counts=totals[start:end]
        peaks=worst[start:end]
        rows=(np.flatnonzero(counts[:,:5].any(1))+start)
        record=dict(strain=counts.sum(0).tolist(),worst=np.round([peaks[:,0].min(),peaks[:,1].max(),peaks[:,2].min(),peaks[:,3].min()],4).tolist(),
                   hard=len(rows),rows=rows.tolist(),frames=len(counts))
        print(who,key,record['strain'],record['worst'],'hard',len(rows),'at',rows[:8],flush=True)
        if opt.halo:
            with np.load(W/'metrics'/f'waistAstraJoint19-{who}-contacts.npz')as d:
                known=np.unique(d['rows']) if not opt.current else np.empty(0,int)
                idx=np.flatnonzero(hits[start:end])+start
                missed=np.setdiff1d(idx,known)
                print(who,key,'touch',len(idx),'new',len(missed),'at',missed[:8],flush=True)
                record.update(contacts=idx.tolist(),additional=missed.tolist())
        result[key]=record
    suffix='motion'if opt.current else 'delta'
    if opt.wide:suffix='wide'
    (W/'metrics'/f'{opt.tag}-{who}-{suffix}.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--halo',type=float,default=0.)
    p.add_argument('--current',action='store_true')
    p.add_argument('--wide',action='store_true')
    opt=p.parse_args()
    assert not (opt.current and opt.wide)
    if opt.current or opt.wide:opt.halo=1.
    torch.set_num_threads(opt.threads)
    set_num_threads(opt.threads)
    for who in ([opt.who]if opt.who else PAIR):
        assess(who,opt)
        gc.collect()
