"""Classify global intersections by bind-space region.
Use exact triangle hits, including distant interactions beyond the local sweeps.
Reports sufficient raw vertex identities to make paired regression checks easy.
"""
from body_check import *
from pose_bank import bank
from collections import defaultdict
def scan(opt,who):
    a=ready(who,opt.tag)
    if opt.dense:
        from cycle_eval import Reader
        if getattr(opt,'motion_layer',None):
            from motion_replay import Preview
            clock=Preview(who,opt.cap,opt.motion_layer)
        else:clock=Reader(a,opt.cap)
        l=[clock.name(i)for i in range(len(clock.store))]
        def fetch(s):
            y=clock.matrices(s)
            return y,complete_weights(a,y,clock.coefs(s),clock.spec['shapes'])
    else:
        m,w,l=bank(a,opt.cap)
        def fetch(s):return m[s],w[s]
    x,y,z=a.p.T
    mask=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
    if opt.head:mask|=(a.first<a.offsets[1])
    ids=np.flatnonzero(mask)
    lut=np.full(len(mask),-1);lut[ids]=np.arange(len(ids))
    f=lut[a.f[mask[a.f].all(1)]]
    surf=Surface(a.p[ids],f)
    fast=None
    if opt.fast:
        from gpu_crossings import FastSurface
        fast=FastSurface(surf)
    use=Skin(a,ids,normals=False)
    names,fields=classify(a,ids)
    if opt.head:
        fields[a.first[ids]<a.offsets[1]]=len(names)
        names=np.append(names,'head')
    where=W/'metrics'/f'{who}-{opt.tag}-{opt.cap}-{opt.id}.npz'
    rows=[];pairs=[];types=[]
    sel=np.arange(opt.start,len(l),opt.stride)
    if opt.limit:sel=sel[:opt.limit]
    if opt.risk:sel=np.unique(np.load(opt.risk)['rows'])
    if opt.dense and opt.motion_layer and len(sel) and len(sel)<=12000:
        clock.gather(sel)
    if opt.verify:
        if not fast:raise ValueError('verify requires --fast')
        for s in [np.linspace(0,len(l)-1,12,dtype=int),np.array([1888,1891,1900,2921,4072,4131,4144,4164,4183,4380,4392,4820])%len(l)]:
            q=use.evaluate(*fetch(s),False)[0]
            fast.verify(q)
    t=time.monotonic()
    def report(ok):
        r=np.concatenate(rows) if rows else np.zeros(0,int)
        g=np.concatenate(types) if types else np.zeros((0,2),int)
        v=np.concatenate(pairs) if pairs else np.zeros((0,5),int)
        raw=a.first[ids[v]]
        spans=1000.*np.linalg.norm(a.p[ids[v[:,:2]]].mean(1)-a.p[ids[v[:,2:]]].mean(1),axis=1)
        np.savez(where,rows=r,iv=raw,parts=names,pair=g,span=spans,indices=sel[:ok],labels=np.array(l))
        if len(r):
            freq,count=np.unique(np.unique(np.c_[r,g],axis=0)[:,1:],axis=0,return_counts=True)
            summary={names[i]+'-'+names[j]:int(count[k])for k,(i,j)in enumerate(freq)}
            summary=Counter(summary).most_common(12)
        else:summary={}
        print(who,ok,'/',len(sel),'frames',len(np.unique(r)),'hits',len(r),'sec',round(time.monotonic()-t,1),summary,flush=True)
    for i in range(0,len(sel),12):
        s=sel[i:i+12]
        q=use.evaluate(*fetch(s),False)[0]
        if fast:
            hits,data=fast.record(q)
        else:
            q=to_np(q)
            hits,data=record(q,surf.edges,surf.f,surf.nodes,18000)
        for j in np.flatnonzero(hits):
            if not fast and hits[j]>18000:x1,x2=surf.pairs(q[j])
            else:
                E,T=data[j,:hits[j]].T
                x1,x2=surf.edges[E],surf.f[T]
            if opt.head:
                keep=(fields[x1[:,0]]!=len(names)-1)|(fields[x2[:,0]]!=len(names)-1)
                x1,x2=x1[keep],x2[keep]
            if not len(x1):continue
            rows.append(np.full(len(x1),s[j]))
            pairs.append(np.c_[x1,x2])
            types.append(np.sort(np.column_stack([fields[x1[:,0]],fields[x2[:,0]]]),1))
        if (i+12)%(6000 if opt.dense else 300)==0:report(i+12)
    report(len(sel))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('cap');p.add_argument('--who',choices=PAIR)
    p.add_argument('--stride',type=int,default=1);p.add_argument('--id',default='whole')
    p.add_argument('--threads',type=int,default=8);p.add_argument('--head',action='store_true')
    p.add_argument('--start',type=int,default=0);p.add_argument('--limit',type=int,default=0)
    p.add_argument('--risk')
    p.add_argument('--motion-layer')
    p.add_argument('--fast',action='store_true')
    p.add_argument('--dense',action='store_true')
    p.add_argument('--verify',action='store_true')
    opt=p.parse_args()
    torch.set_num_threads(4);set_num_threads(opt.threads)
    for who in ([opt.who] if opt.who else PAIR):
        scan(opt,who)
        torch.cuda.empty_cache()
