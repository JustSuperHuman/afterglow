"""Measure positional impact of re-serialized skin weights at every affected site."""
import argparse
import gc
import json
import numpy as np
import torch
from astraleg_compare import TARGET,BASE,PAIR,SOURCES,ready
from astraleg_audit import load,captures,Skin,to_np


def run(who,opt):
    src=ready(who,SOURCES[who])
    dst=ready(who,TARGET[who])
    for side in ('Left','Right'):
        load(src,opt.src,side)
        load(dst,opt.merged,side)
    assert src.names==dst.names and src.joints==dst.joints
    raw=np.where((src.P[:,1]<src.knee+.112)&np.any(src.W!=dst.W,1))[0]
    a=Skin(src,src.welded[raw])
    b=Skin(dst,dst.welded[raw])
    assert torch.equal(a.j,b.j) and torch.equal(a.d,b.d)
    for actor,skin in [(src,a),(dst,b)]:
        assert np.array_equal(actor.W[raw].astype('f'),to_np(skin.w))
    # Skin.evaluate uses only the indexed joint rows when complete weights
    # are supplied. Calculate the exact same transforms on that subset.
    joints,inv=np.unique(to_np(a.j),return_inverse=True)
    a.j=b.j=torch.from_numpy(inv.reshape(tuple(a.j.shape)))
    assert all(torch.equal(x,y)for x,y in zip(a.fields,b.fields))
    info=dict(transfer=opt.merged,source=opt.src,vertices=len(raw),
              minHeight=float(1000.*src.P[raw,1].min()),maxHeight=float(1000.*src.P[raw,1].max()),
              clips={},sameDescriptors=src.features==dst.features)
    for take in ['stage120',*(['formMr7']if who==PAIR[0]else []),'pathTrialJ','sweep38']:
        M,W,_=captures(src,take)
        assert W.shape[-1]==len(src.names)
        peak=0.;angular=0.;events=0
        for j in range(0,len(M),384):
            m=M[j:j+384,joints]
            w=W[j:j+384]
            x,n=a.evaluate(m,w)
            y,r=b.evaluate(m,w)
            diff=(x-y).norm(dim=-1)*1000.
            peak=max(peak,float(diff.max()))
            angular=max(angular,float((n-r).norm(dim=-1).max()))
            events+=int((diff>0.).sum())
        info['clips'][take]=dict(samples=len(M),vertexFrameDifferences=events,
                         peakPositionMM=peak,peakNormalDifference=angular)
        print(who,take,info['clips'][take],flush=True)
        del M,W
    (BASE/opt.release/(who+'-weights.json')).write_text(json.dumps(info,indent=2))
    del a,b,src,dst
    gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('release')
    p.add_argument('merged')
    p.add_argument('--who',choices=PAIR)
    opt=p.parse_args()
    torch.set_num_threads(1)
    for who in ([opt.who]if opt.who else PAIR):run(who,opt)
