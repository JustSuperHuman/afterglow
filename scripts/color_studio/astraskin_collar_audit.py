"""Check a right-neck addition against the complete collision region."""
import argparse
import json
import re

import numpy as np
import torch
from numba import set_num_threads

from bend_view import ready
from elastic import threadpool_limits
from film_check import motions
from fit import apply_patch
from pose_bank import bank, between
from pressure import identify, whole
from studio import W

WHO = 'ms-color'


def audit(tag,src):
    assert re.fullmatch(r'skinAstra[A-Za-z0-9]+',tag)
    a = ready(WHO,src)
    folder = W/'work'/tag/WHO
    assert (folder/'base.txt').read_text().strip()==a.tag
    patch = folder/(tag+'-RightNeck.npz')
    d = dict(np.load(patch))
    assert set(d)=={'ix','rawIndex','p','n','names'}
    raw = np.flatnonzero(np.isin(a.welded,d['ix']))
    mat = np.digitize(raw,a.offsets[1:])
    counts = {a.ps[j]['material']:int(np.sum(mat==j)) for j in np.unique(mat)}
    m,w,labels = bank(a,'pathTrialJ')
    key = labels.index('test/holdout/1412')
    assert key==3950
    info = json.loads((W/'baseline/ms-color-holdout.json').read_text())
    num = info['frames']
    first = key-1412%num
    clip = m[first:first+num]
    assert labels[first]=='test/holdout/1392'
    # Include 15 new intermediate poses inside each adjacent sample interval.
    for i in range(4):
        mid = between(a,clip)
        dense = np.empty((2*len(clip)-1,*clip.shape[1:]),clip.dtype)
        dense[::2] = clip
        dense[1::2] = mid
        clip = dense
    clip = clip[np.arange(len(clip))%16!=0]
    controls = np.stack([a.weights(q) for q in clip])
    ids,f = whole(a,'Collar','')
    print('head and upper trunk',len(ids),'vertices',len(f),'faces',flush=True)
    original = identify(a,'Collar','',m,w,[key])
    assert original[key]['count']==4
    apply_patch(a,patch)
    movie,film,keys = motions(a,['staged19'])
    result = dict(src=src,layer=tag,raw=len(raw),welded=len(d['ix']),slots=counts,
                  vertices=len(ids),faces=len(f),before=original)
    data = [('dense',clip,controls,[f'dense/{i}' for i in range(len(clip))]),
            ('pathTrialJ',m,w,labels),('staged19',film,keys,movie)]
    for name,poses,weights,names in data:
        events = identify(a,'Collar','',poses,weights,np.arange(len(poses)))
        result[name] = dict(poses=len(poses),crossings={names[k]:v for k,v in events.items()})
        print(name,'poses',len(poses),'crossing frames',len(events),list(events)[:12],flush=True)
        (folder/'pressure.json').write_text(json.dumps(result,indent=2))
    assert not result['pathTrialJ']['crossings']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--src',default='joint19')
    opt = p.parse_args()
    torch.set_num_threads(3)
    set_num_threads(3)
    with threadpool_limits(limits=1,user_api='blas'):
        audit(opt.tag,opt.src)
