"""Inspect cloth strain, corner orientation and intrinsic distance of contact pairs."""
import argparse
from collections import Counter
import gc
import json
import time

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
import torch

from astrawaist_plate import BASE
from barrier import record
from bend_view import ready
from collision import Surface,set_num_threads
from cloth_quality import select
from film_check import motions
from fit import dot,indices
from pose_bank import bank
from pressure import whole
from setlist import programs
from studio import W, PAIR, Skin, tensor, to_np, unit


def poses(a,extra=False):
    m,w,l=bank(a,'pathTrialJ')
    labels,film,coefs=motions(a,['stage120','formMr7'] if a.who==PAIR[0] else ['stage120'])
    if not extra:
        chosen={move.slug for move in programs[a.who]}|{'switch'}
        keep=np.array([s.split('/')[1] in chosen for s in labels])
        film=film[keep];coefs=coefs[keep]
        labels=[s for s,k in zip(labels,keep)if k]
    return np.concatenate((m,film)),np.concatenate((w,coefs)),l+labels


def diagnose(a,m,w,l,stamp):
    ids,e,f,ze,zf,names,_ = select(a)
    skin=Skin(a,ids)
    left,right=indices(e.T)
    i,j,k=indices(f.T)
    p=skin.p*1e3
    L=(p[left]-p[right]).norm(dim=1)
    A=torch.linalg.cross(p[j]-p[i],p[k]-p[i]).norm(dim=1)
    tests=['wide','tight','flip','collapsed','foreshortened','high','compressed','normal','loss']
    issues={name:[] for name in tests[:-1]}
    totals=[]
    for n in range(0,len(m),48):
        sl=slice(n,n+48)
        q,N=skin.evaluate(m[sl],w[sl])
        q=q*1e3
        E=(q[:,left]-q[:,right]).norm(dim=2)/L
        face=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
        raw=face.norm(dim=2).clamp_min(.0001)
        val=dot(face,unit(N[:,i]+N[:,j]+N[:,k]))
        cos=val/raw
        B=val/A
        D=raw/A
        score=(E-1.3).relu().square()+(.69-E).relu().square()
        sample=[]
        for key,term,active in zip(tests,[E,E,cos,D,B,E,E,cos],
                [E>2.,E<.35,cos<0.,D<.10,B<.13,E>1.92,E<.395,cos<.60]):
            rows,col=torch.nonzero(active,as_tuple=True)
            if len(rows):
                issues[key].append(np.c_[to_np(rows)+n,to_np(col),to_np(term[rows,col])])
            sample.append(active.float().sum(1))
        totals.append(to_np(torch.stack([*sample,score.sum(1)],dim=1)))
    out={key:np.concatenate(seq) if seq else np.empty((0,3)) for key,seq in issues.items()}
    totals=np.concatenate(totals)
    report={}
    for which in sorted(set(name.split('/')[0] for name in l)):
        sel=np.array([s.startswith(which+'/') for s in l])
        report[which]=np.rint(totals[sel].sum(0)).astype(int).tolist()
    report['pathTrialJ']=np.rint(totals[:5503].sum(0)).astype(int).tolist()
    print(stamp,tests,report,flush=True)
    for k,key in enumerate(tests[:-1]):
        live=out[key]
        if not len(live): continue
        index=live[:,1].astype(int)
        pts=a.p[ids[(e if k in (0,1,5,6) else f)[index]]].mean(1)*1000.
        out[key+'_points']=pts.astype('f')
        clusters=Counter(map(tuple,(np.rint(pts/20.)*20.).astype(int).tolist()))
        print(key,len(live),len(np.unique(index)),np.round(np.percentile(live[:,2],[0,50,100]),3),
              clusters.most_common(6),flush=True)
    np.savez_compressed(W/'metrics'/(stamp+'-strain.npz'),labels=l,tests=tests,totals=totals,
                        edges=ids[e],faces=ids[f],**out)


def intrinsic(p,edges,iv,limit):
    """Upper bound on geodesic distance along material edges between a segment and face."""
    d=np.full(len(iv),np.inf)
    if not len(d):return d
    r,s=edges.T
    w=np.linalg.norm(p[r]-p[s],axis=1)
    G=sparse.csr_matrix((w,(r,s)),shape=(len(p),len(p)))
    G+=G.T
    vtx=iv[:,:2]
    piv=p[iv].astype(float)
    near=np.linalg.norm(piv[:,:2].mean(1)-piv[:,2:].mean(1),axis=1)<limit+16.
    padA=np.linalg.norm(piv[:,:2]-piv[:,:2].mean(1)[:,None],axis=2)
    padB=np.linalg.norm(piv[:,2:]-piv[:,2:].mean(1)[:,None],axis=2)
    ids=np.unique(vtx[near])
    for n in range(0,len(ids),32):
        sub=ids[n:n+32]
        buf=dijkstra(G,indices=sub,limit=limit)
        rr,jj=np.where((vtx>=sub[0])&(vtx<=sub[-1])&near[:,None])
        ix=np.searchsorted(sub,vtx[rr,jj])
        d0=buf[ix[:,None],iv[rr,2:]]
        np.minimum.at(d,rr,(d0+padB[rr]).min(1)+padA[rr,jj])
    return d


def contact(a,m,w,l,stamp,style):
    t=time.monotonic()
    ids,f=whole(a,'Pelvis','')
    p=a.p[ids]*1000.
    surf=Surface(p,f)
    skin=Skin(a,ids,normals=False)
    rows=np.arange(len(m))
    if style=='prior':
        index=json.loads((W/'metrics'/f'{a.who}-{BASE[a.who]}-pathTrialJ-Pelvis-depth1.json').read_text())
        rows=np.r_[[int(k) for k in index],rows[5503:]]
    elif style=='film':
        rows=rows[5503:]
    elif style=='historic':
        index=json.loads((W/'metrics'/f'{a.who}-{BASE[a.who]}-pathTrialJ-Pelvis-depth1.json').read_text())
        rows=np.array([int(k) for k in index])
    groups=[]
    for j in range(0,len(rows),40):
        sel=rows[j:j+40]
        q=to_np(skin.evaluate(m[sel],w[sel],False)[0])*1000.
        hits,pairs=record(q,surf.edges,surf.f,surf.nodes,4000)
        assert hits.max()<=4000
        r,c=np.where(np.arange(4000)<hits[:,None])
        if len(r):
            ix,jx=pairs[r,c].T
            groups.append(np.c_[sel[r],surf.edges[ix],surf.f[jx]])
        if j%800==0:print('scan',j,len(rows),round(time.monotonic()-t,2),flush=True)
    groups=np.concatenate(groups) if groups else np.empty((0,6),int)
    r=groups[:,0]
    iv=groups[:,1:]
    geod=intrinsic(p,surf.edges,iv,82.)
    means=p[iv].mean(1)
    gap=np.linalg.norm(p[iv[:,:2]].mean(1)-p[iv[:,2:]].mean(1),axis=1)
    np.savez_compressed(W/'metrics'/(stamp+'-contacts.npz'),labels=l,checked=rows,rows=r,
                        iv=ids[iv],geod=geod,means=means,gap=gap)
    for key in ['pathTrialJ','stage120','formMr7']:
        keep=r<5503 if key=='pathTrialJ' else np.array([l[i].startswith(key+'/') for i in r],bool)
        if not keep.any(): continue
        print(key,'all',int(keep.sum()),len(np.unique(r[keep])),
              Counter(l[i].rsplit('/',1)[0] for i in np.unique(r[keep])),flush=True)
        for step in [14.,26.,42.,65.]:
            active=keep&(geod<step)
            ctr=Counter(map(tuple,(np.rint(means[active]/20.)*20.).astype(int).tolist()))
            print('intrinsic',step,'pairs',int(active.sum()),'poses',len(np.unique(r[active])),
                  'sites',ctr.most_common(6),flush=True)
    print('contact sec',round(time.monotonic()-t,2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stamp')
    parser.add_argument('--who',choices=PAIR)
    parser.add_argument('--tag',default='base')
    parser.add_argument('--contacts',choices=['all','prior','film','historic'])
    parser.add_argument('--only-contact',action='store_true')
    parser.add_argument('--quantize',action='store_true')
    opt=parser.parse_args()
    assert opt.stamp.startswith('waistAstra')
    torch.set_num_threads(4);set_num_threads(5)
    for who in ([opt.who] if opt.who else PAIR):
        stamp=opt.stamp+'-'+who
        a=ready(who,BASE[who] if opt.tag=='base' else opt.tag)
        if opt.quantize:
            # Mirror the sparse target thresholds applied by rig.write.
            # Work only in memory and leave every source model unchanged.
            for kind,eps in [('POSITION',2.e-7),('NORMAL',.00012)]:
                values=a.morphs(kind)
                for h,key in enumerate(a.names):
                    if key.startswith(('Bend','ArmPose','Response')):
                        data=values[h]
                        data[np.abs(data).max(1)<eps]=0.
        m,w,l=poses(a)
        if not opt.only_contact:diagnose(a,m,w,l,stamp)
        if opt.contacts:contact(a,m,w,l,stamp,opt.contacts)
        print('peak GB',torch.cuda.max_memory_reserved()/1e9,flush=True)
        del a,m,w,l
        gc.collect();torch.cuda.empty_cache()
