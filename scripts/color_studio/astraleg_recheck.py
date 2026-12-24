"""Complete the knee proof on a rebased stack by rescanning all changed pairs.

The previous broad tests included every edge / non-incident triangle pair.
A pair can change only if at least one of its five input vertices changes.
Re-evaluate affected edges against all faces, and the remaining edges against
affected faces. Both subsets use the original collision predicate and pose bank.
"""
import argparse
import gc
import json
import time
import numpy as np
import torch
from astraleg_compare import TARGET
from astraleg_audit import BASE,PAIR,SIDES,SOURCES,ready,load,captures,region,Skin,to_np
from astraleg_bundle import file_sha
from collision import Surface,set_num_threads
from barrier import record


def compare(who,opt):
    old=ready(who,SOURCES[who])
    new=ready(who,TARGET[who])
    for side in opt.sides:
        load(old,opt.src,side)
        load(new,opt.dest,side)
    assert old.names==new.names and old.joints==new.joints
    assert old.features==new.features
    assert np.array_equal(old.parents,new.parents) and np.array_equal(old.jp,new.jp)
    domains=[]
    for side in opt.sides:
        sign=1 if side=='Left'else -1
        before,f0=region(old,'Knee',sign)
        after,f1=region(new,'Knee',sign)
        x,y=old.first[before],new.first[after]
        assert np.array_equal(x[f0],y[f1])
        assert np.array_equal(np.sort(x),np.sort(y))
        previous=old.welded[y]
        changed=np.any(old.p[previous]!=new.p[after],axis=-1)
        for k in ('J','W','D'):
            left,right=getattr(old,k)[y],getattr(new,k)[y]
            changed|=np.any(left.reshape(len(y),-1)!=right.reshape(len(y),-1),axis=1)
        d0=old.morphs('POSITION')
        d1=new.morphs('POSITION')
        changed|=np.any(d0[:,previous]!=d1[:,after],axis=(0,2))
        print(who,side,'altered inputs',int(changed.sum()),'of',len(y),flush=True)
        domains.append((side,after,f1,changed))
    del old,d0,d1
    gc.collect()
    return new,domains


def recheck(a,domain,m,w,labels,opt):
    side,ids,f,changed=domain
    name=f'{a.who}-sweep38-{side}Knee.json'
    proof=BASE/opt.src/name
    src=json.loads(proof.read_text())
    assert src['samples']==len(m)==38830 and not src['intersections']
    assert src['vertices']==len(ids) and src['faces']==len(f)
    actor=Skin(a,ids,normals=False)
    surf=Surface(a.p[ids],f)
    edges=surf.edges
    me=changed[edges].any(1)
    mf=changed[f].any(1)
    clean=edges[~me]
    part=Surface(a.p[ids],f[mf],clean) if mf.any()else None
    surf.edges=edges[me]
    out={}
    t0=time.monotonic()
    for j in range(0,len(m),64):
        batch=slice(j,j+64)
        pts=to_np(actor.evaluate(m[batch],w[batch],False)[0])*1.e3
        assert np.isfinite(pts).all()
        n=record(pts,surf.edges,surf.f,surf.nodes,32)[0]
        if part is not None:
            n+=record(pts,part.edges,part.f,part.nodes,32)[0]
        for k in np.flatnonzero(n):
            out[labels[j+k]]=dict(row=int(j+k),count=int(n[k]))
        if j and j%8192==0:
            print(a.who,side,j,'hits',len(out),'sec',round(time.monotonic()-t0,1),flush=True)
    result=dict(samples=len(m),vertices=len(ids),faces=len(f),frames=len(out),
            intersections=sum(v['count']for v in out.values()),contacts=out,
            seconds=round(time.monotonic()-t0,3),changedVertices=int(changed.sum()),
            changedEdges=int(me.sum()),changedFaces=int(mf.sum()),testedTag=opt.dest,
            proof={'parent':opt.src,'sha256':file_sha(proof),
              'method':'The parent all-pairs run covered 38,830 poses. Retested every pair involving a changed vertex over the same poses.'})
    print(a.who,side,result['intersections'],'intersections',result['seconds'],'sec',flush=True)
    (BASE/opt.dest/name).write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('dest')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--sides',nargs='+',choices=SIDES,default=SIDES)
    p.add_argument('--threads',type=int,default=3,choices=[1,2,3])
    opt=p.parse_args()
    set_num_threads(opt.threads)
    torch.set_num_threads(opt.threads)
    for who in ([opt.who]if opt.who else PAIR):
        a,domains=compare(who,opt)
        m,w,L=captures(a,'sweep38')
        for domain in domains:recheck(a,domain,m,w,L,opt)
        del a,m,w,L
        gc.collect()
