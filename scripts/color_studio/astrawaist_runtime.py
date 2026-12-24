"""Read-only pelvic validation on a combined rig, including revised takes."""
import argparse
import gc
import json
import time

import numpy as np
import torch

from astrawaist_fans import examine
from astrawaist_probe import (PAIR,W,contact,diagnose,motions,poses,ready,
                              set_num_threads)
from astrawaist_verify import hands
from pose_bank import between


def takes(a,names,half):
    m,w,l=poses(a)
    M=[m]
    F=[w]
    L=list(l)
    if names:
        lib,q,d=motions(a,names)
        M.append(q);F.append(d);L.extend(lib)
    if half:
        labels=np.array([v.rsplit('/',1)[0]for v in L])
        all_m=np.concatenate(M)
        for name in sorted(set(labels[5503:])):
            select=np.flatnonzero(labels==name)
            x=between(a,all_m[select].astype(float))
            M.append(x)
            F.append(np.stack([a.weights(v)for v in x]))
            L.extend([name.replace('/','Half/')+'/'+str(j)for j in range(len(x))])
    return np.concatenate(M),np.concatenate(F),L


def run(who,opt):
    t=time.monotonic()
    a=ready(who,opt.base)
    prefix=opt.stamp+'-'+who
    print(prefix,'model',a.tag,'loaded',round(time.monotonic()-t,1),flush=True)
    data=W/'work'/opt.base/who/'waistAstraJoined15-Waist.npz'
    with np.load(data)as d:
        ids=a.welded[d['rawIndex']]
        assert np.array_equal(a.first[ids],d['rawIndex'])
    for kind,eps in [('POSITION',2.e-7),('NORMAL',.00012)]:
        fields=a.morphs(kind)
        for h,name in enumerate(a.names):
            if name.startswith(('Bend','ArmPose','Response')):
                v=fields[h]
                v[np.abs(v).max(1)<eps]=0.
    m,w,l=takes(a,opt.takes,opt.half)
    print(prefix,'poses',len(l),flush=True)
    diagnose(a,m,w,l,prefix)
    torch.cuda.empty_cache()
    if opt.fans:
        touch=np.zeros(len(a.p),bool);touch[ids]=True
        all_faces=a.f[touch[a.f].any(1)]
        size=6943 if who==PAIR[0]else 6223
        local=a.canonical(m[:size].astype(float),'Hips').astype('f')
        report=examine(a,all_faces,local,w[:size],l[:size])
        del local
        (W/'metrics'/(prefix+'-fans.json')).write_text(json.dumps(report,indent=2))
        torch.cuda.empty_cache()
    contact(a,m,w,l,prefix,'all')
    if opt.touch:
        contact_test=hands(a,opt.touch)
        (W/'metrics'/(prefix+'-hands.json')).write_text(json.dumps(contact_test,indent=2))
    print(prefix,'total',round(time.monotonic()-t,1),'peak GB',
          round(torch.cuda.max_memory_reserved()/1.e9,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base');p.add_argument('stamp')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--takes',nargs='*')
    p.add_argument('--touch')
    p.add_argument('--half',action='store_true')
    p.add_argument('--fans',action='store_true')
    opt=p.parse_args()
    assert opt.stamp.startswith('waistAstra')
    torch.set_num_threads(4);set_num_threads(5)
    torch.cuda.set_per_process_memory_fraction(.176)
    for who in ([opt.who]if opt.who else PAIR):
        run(who,opt)
        gc.collect()
        torch.cuda.empty_cache()
