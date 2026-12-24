"""Check changed areas above the garment and the newly skinned film midpoints."""
import argparse
import gc
import json
import time

import numpy as np
import torch

from astrawaist_flow import (BASE,PAIR,W,Skin,apply_patch,boundary,dot,indices,
    maps,mul3,norm,poses,tensor,to_np,unit)
from astrawaist_probe import contact,diagnose
from bend_view import ready
from collision import set_num_threads,Surface
from pose_bank import between
from setlist import programs


def covered(a,data,merged):
    within=boundary(a)[data['ix']]
    if not within.all():
        # Only the pre-existing corsage / inseam motion can extend beyond
        # the current sculpt. No new rest or normal edits belong there.
        assert merged
        assert not np.any(data['baseP'][~within]) and not np.any(data['baseN'][~within])
        old=W/'work'/BASE[a.who]/a.who
        raw=[]
        for file in old.glob('*.npz'):
            if file.stem.startswith(('corsage','waist','inseam')):
                with np.load(file)as h:
                    raw.append(h['rawIndex'])
        assert np.isin(data['rawIndex'][~within],np.concatenate(raw)).all()
    return int((~within).sum())


def midpoints(a,film):
    m=[];w=[];l=[]
    for slug in [move.slug for move in programs[a.who]]+['switch']:
        with np.load(W/'perform'/film/a.who/(slug+'.npz')) as data:
            q=between(a,data['mat'].astype(float))
        m.append(q)
        w.append(np.stack([a.weights(v)for v in q]))
        l.extend(f'{film}/{slug}/{i}half'for i in range(len(q)))
    return np.concatenate(m),np.concatenate(w),l


def vitals(a,data,m,w,l,stamp):
    ix=data['ix']
    x,y,z=a.p.T
    use=np.zeros(len(x),bool)
    use[ix]=True
    center=a.head('LeftUpLeg')[2]
    dorsal=use&(z<center)&(y>a.hy+.068)
    trunk=use&(z>center)&(y>a.hy+.175)
    report={}
    for name,active in [('back',dorsal),('abs',trunk)]:
        if not np.any(active):continue
        edges0=a.edges[active[a.edges].any(1)]
        faces0=a.f[active[a.f].any(1)]
        ids=np.unique(np.r_[edges0.ravel(),faces0.ravel()])
        lut=np.full(len(a.p),-1)
        lut[ids]=np.arange(len(ids))
        skin=Skin(a,ids)
        e=lut[edges0]
        f=lut[faces0]
        L,R=indices(e.T)
        i,j,k=indices(f.T)
        P=skin.p*1000.
        base=skin.n
        cols=[a.names.index(h)for h in data['names']]
        table=np.zeros(len(a.p),int)
        table[ix]=np.arange(1,len(ix)+1)
        key=table[ids]
        def extend(src):
            return np.take(np.concatenate((np.zeros_like(src[...,0:1,:]),src),axis=-2),key,axis=-2)
        dp=tensor(extend(data['baseP'])*1000.)
        dn=tensor(extend(data['baseN']))
        d=tensor(extend(data['p'])*1000.).flatten(1)
        v=tensor(extend(data['n'])).flatten(1)
        p1=P+dp
        stat={}
        for stage,pp in [('old',P),('new',p1)]:
            length=(pp[L]-pp[R]).norm(dim=-1)
            area=torch.linalg.cross(pp[j]-pp[i],pp[k]-pp[i]).norm(dim=-1)
            live=length>.72
            wall=area>.47
            totals=[]
            extrema=[]
            hits=[]
            surf=Surface(to_np(pp),f)
            for n in range(0,len(m),40):
                sub=slice(n,n+40)
                q,N=skin.evaluate(m[sub],w[sub])
                q=q*1000.
                if stage=='new':
                    F=tensor(w[sub][:,cols])
                    t=maps(a,m[sub],ids)
                    q=q+mul3(t,dp+(F@d).view(len(q),len(ids),3))
                    N0=unit(base+dn)+(tensor(w[sub])@skin.fields[1]).view(len(q),len(ids),3)
                    N=unit(mul3(t,N0+(F@v).view(len(q),len(ids),3)))
                E=(q[:,L]-q[:,R]).norm(dim=-1)/length.clamp_min(.00001)
                face=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
                raw=face.norm(dim=-1).clamp_min(.00001)
                projected=dot(face,unit(N[:,i]+N[:,j]+N[:,k]))
                A=projected/area.clamp_min(.00001)
                B=projected/raw
                E=E[:,live];A=A[:,wall];B=B[:,wall]
                hit=surf.count(to_np(q))
                hits.extend(hit.tolist())
                extrema.append(torch.stack([E.min(),E.max(),A.min(),B.min()]))
                totals.append(torch.stack([(E<.35).sum(),(E>2.).sum(),(A<.13).sum(),(B<.6).sum(),(B<0.).sum()]))
            need=to_np(torch.stack(totals)).sum(0)
            low=to_np(torch.stack(extrema))
            stat[stage]=dict(edges=int(live.sum()),faces=int(wall.sum()),shortLongProjectedCosineFlip=need.tolist(),
                             minLength=round(float(low[:,0].min()),5),maxLength=round(float(low[:,1].max()),5),
                             minProjected=round(float(low[:,2].min()),5),minCosine=round(float(low[:,3].min()),5),
                             hits=int(sum(hits)),contactFrames=[l[k]for k in np.flatnonzero(hits)][:5])
            print(a.who,name,stage,stat[stage],flush=True)
        report[name]=stat
    return report


def represent(a,data,m,w,l,merged=False):
    names=data['names'].tolist()
    ids=data['ix']
    cols=[a.names.index(k)for k in names]
    neutral=a.weights(a.bind()[0])[cols]
    flat=data['p'].reshape(len(names),-1)
    hold=data['n'].reshape(len(names),-1)
    mm=lambda d:float(np.linalg.norm(d.reshape(-1,3),axis=1).max()*1000.)
    inherited=covered(a,data,merged)
    assert np.array_equal(a.first[ids],data['rawIndex'])
    assert all('Hip30' not in k for k in names)
    assert np.isfinite(flat).all()and np.isfinite(hold).all()
    stat=dict(vertices=len(ids),keys=len(names),neutralMM=mm(neutral@flat),neutralN=mm(neutral@hold)/1000.,
              peakKeyMM=mm(flat),highestKey=names[np.argmax(np.linalg.norm(data['p'],axis=-1).max(1))],
              peakBaseMM=mm(data['baseP']),peakBaseN=mm(data['baseN'])/1000.,
              inheritedBeyondBoundary=inherited)
    print(a.who,'representation',stat,flush=True)
    return stat


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--film')
    ap.add_argument('--who',choices=PAIR)
    ap.add_argument('--half',action='store_true')
    ap.add_argument('--merged',action='store_true')
    ap.add_argument('--only-half',action='store_true')
    opt=ap.parse_args()
    assert opt.tag.startswith('waistAstra')
    torch.set_num_threads(4);set_num_threads(5)
    torch.cuda.set_per_process_memory_fraction(.176)
    for who in ([opt.who]if opt.who else PAIR):
        t=time.monotonic()
        base=BASE[who]
        if opt.merged:
            base=json.loads((W/'metrics'/f'{opt.tag}-{who}-merged.json').read_text())['parent']
        a=ready(who,base)
        file=W/'work'/opt.tag/who/(opt.tag+'-Waist.npz')
        data=dict(np.load(file))
        m,w,l=poses(a)
        film=opt.film or ('formMr7'if who==PAIR[0]else 'stage120')
        stamp=opt.tag+'-'+who
        report={'basis':represent(a,data,m,w,l,opt.merged)}
        if not opt.only_half:
            report.update(vitals(a,data,m,w,l,stamp))
        if opt.half or opt.only_half:
            apply_patch(a,file)
            M,F,L=midpoints(a,film)
            diagnose(a,M,F,L,stamp+'-half')
            contact(a,M,F,L,stamp+'-half','all')
        (W/'metrics'/(stamp+'-quality.json')).write_text(json.dumps(report,indent=2))
        print(who,'elapsed',round(time.monotonic()-t,2),flush=True)
        del a,m,w,l
        gc.collect()
        torch.cuda.empty_cache()
