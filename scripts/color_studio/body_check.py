"""Inspect arm-to-torso and leg-to-leg interaction in addition to local folds."""
from studio import *
from bend_view import ready
from collision import Surface,set_num_threads
from barrier import record
from setlist import programs
from collections import Counter
import argparse,time,torch

def classify(a,ids):
    x,y,z=a.p[ids].T
    tags=np.full(len(x),'trunk',dtype='U20')
    for s,sign in zip(['L','R'],[1,-1]):
        b=x*sign
        u=(b>.092)&(y>a.hh-.206)
        tags[u]=s+'shoulder'
        tags[u&(b>.302)]=s+'upper'
        tags[u&(b>a.elbow-.076)]=s+'elbow'
        tags[u&(b>a.elbow+.071)]=s+'forearm'
        tags[u&(b>a.hand-.020)]=s+'hand'
        v=(b>0)&(y<a.hy+.094)
        tags[v]=s+'hip'
        tags[v&(y<a.hy-.103)]=s+'thigh'
        tags[v&(y<a.knee+.125)]=s+'knee'
        tags[v&(y<a.knee-.126)]=s+'shin'
        tags[v&(y<.157)]=s+'ankle'
        tags[v&(y<.081)&(z>.055)]=s+'toes'
    return np.unique(tags,return_inverse=True)

def inspect(a,cap,slugs,step,tag,fast=False):
    t=time.monotonic()
    mask=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
    ids=np.flatnonzero(mask)
    lut=np.full(len(mask),-1)
    lut[ids]=np.arange(len(ids))
    f=lut[a.f[mask[a.f].all(1)]]
    surf=Surface(a.p[ids],f)
    if fast:
        from gpu_crossings import FastSurface
        audit=FastSurface(surf)
    use=Skin(a,ids,normals=False)
    names,map_=classify(a,ids)
    stats={}
    print('Body',a.who,len(ids),len(f),'seconds',round(time.monotonic()-t,1),flush=True)
    for slug in slugs:
        clip=dict(np.load(W/'perform'/cap/a.who/(slug+'.npz')))
        frames=np.arange(0,len(clip['w']),step)
        total=Counter();peak=Counter();phase={}
        for offset in range(0,len(frames),10):
            ix=frames[offset:offset+10]
            q=use.evaluate(clip['mat'][ix],clip['w'][ix],False)[0]
            if fast:
                hits,ids=audit.record(q)
            else:
                q=to_np(q)
                hits,ids=record(q,surf.edges,surf.f,surf.nodes,12000)
            for j,h in enumerate(hits):
                if not h:continue
                if not fast and h>12000:l,r=surf.pairs(q[j])
                else:
                    e,tidx=ids[j,:h].T
                    l,r=surf.edges[e],surf.f[tidx]
                group=np.sort(np.c_[map_[l[:,0]],map_[r[:,0]]],axis=1)
                where,count=np.unique(group,axis=0,return_counts=True)
                sub={names[x]+'-'+names[y]:int(c)for (x,y),c in zip(where,count)}
                total.update(sub)
                phase[str(int(ix[j]))]=sub
                for key in sub:peak[key]=max(sub[key],peak[key])
        stats[slug]=dict(frames=len(frames),sum=dict(total),peak=dict(peak),hits=phase)
        print(slug,len(phase),'/',len(frames),'peaks',dict(peak.most_common(12)),'time',round(time.monotonic()-t,1),flush=True)
        dst=W/'metrics'/f'{a.who}-{tag}-{cap}-body.json'
        dst.write_text(json.dumps(stats,indent=2))

if __name__=='__main__':
    torch.set_num_threads(5);set_num_threads(9)
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('cap')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--only',nargs='+')
    p.add_argument('--step',type=int,default=10)
    p.add_argument('--fast',action='store_true')
    opt=p.parse_args()
    for who in ([opt.who]if opt.who else PAIR):
        a=ready(who,opt.tag)
        inspect(a,opt.cap,opt.only or [t.slug for t in programs[a.who]]+['switch'],opt.step,opt.tag,opt.fast)
        del a
