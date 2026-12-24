"""Check leg payload independence against the integrated arm bases by raw ID."""
import argparse
import gc
import json
import numpy as np
import torch
from astraleg_views import BASE,PAIR,SOURCES,W,ready
from astraleg_audit import load

TARGET=dict(zip(PAIR,('proportionM15','proportionF15')))


def changes(a,b,raw):
    report={}
    for key in ('P','N','J','W','D'):
        c,d=getattr(a,key)[raw],getattr(b,key)[raw]
        v=np.max(np.abs(c.astype(float)-d),axis=tuple(range(1,c.ndim)))
        report[key]={'different':int(np.count_nonzero(v)),'max':float(v.max())}
    va,vb=a.welded[raw],b.welded[raw]
    keys=sorted(set(a.names)|set(b.names))
    xyz=a.P[raw]
    for kind in ['POSITION','NORMAL']:
        ma,mb=a.morphs(kind),b.morphs(kind)
        stats={}
        for name in keys:
            u=ma[a.names.index(name),va]if name in a.names else 0.
            v=mb[b.names.index(name),vb]if name in b.names else 0.
            delta=np.abs(u-v).max(axis=-1)
            use=delta!=0
            if not use.any():continue
            r=xyz[use]
            stats[name]=dict(count=int(use.sum()),maximum=float(delta.max()),
                minHeight=float(r[:,1].min()),maxHeight=float(r[:,1].max()),
                firstRaw=int(raw[np.argmax(delta)]))
        report[kind]=stats
    return report


def run(who,opt):
    src=SOURCES[who];dst=TARGET[who]
    a=ready(who,src)
    b=ready(who,dst)
    tag=opt.tag
    assert np.array_equal(a.offsets,b.offsets)and a.joints==b.joints
    report=dict(source=src,target=dst,sameParents=np.array_equal(a.parents,b.parents),
          sameRestJointLocations=np.array_equal(a.jp,b.jp),jointDifference=float(np.max(np.abs(a.jp-b.jp))),
          sameKeyPrefix=a.names==b.names[:len(a.names)],sourceCount=len(a.names),targetCount=len(b.names))
    patch=np.concatenate([np.load(W/'work'/tag/who/f'legAstra-{side}.npz')['rawIndex']
                          for side in ('Left','Right')])
    h=a.P[:,1]
    lo=np.flatnonzero(h<a.knee+.112)
    hi=np.flatnonzero((h>=a.knee+.112)&(h<a.knee+.254))
    assert np.isin(patch,lo).all()
    for area,raw in [('lower',lo),('thighOverlap',hi)]:
        r=changes(a,b,raw)
        report[area]=r
        print(who,area,'raw',len(raw),{k:v['different']for k,v in r.items()if len(k)==1},flush=True)
        for key in ('POSITION','NORMAL'):
            print(key,len(r[key]),sorted(r[key].items(),key=lambda x:-x[1]['maximum'])[:4],flush=True)
    if opt.applied:
        for side in ('Left','Right'):
            load(a,tag,side)
            load(b,opt.applied,side)
        r=changes(a,b,lo)
        report['applied']=r
        print(who,'applied',{k:v['different']for k,v in r.items()if len(k)==1},
            'P',len(r['POSITION']),'N',len(r['NORMAL']),flush=True)
    out=BASE/tag/f'{who}-proportion.json'
    out.write_text(json.dumps(report,indent=2))
    del a,b
    gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--applied')
    p.add_argument('--who',choices=PAIR)
    opt=p.parse_args()
    torch.set_num_threads(1)
    for who in ([opt.who]if opt.who else PAIR):run(who,opt)
