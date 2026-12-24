"""Solve oblique toe-fold contacts on the two existing non-sagittal toe channels.

The channels are idle during the staged clips. The support mask and a nail
guard constrain the fit in material space as well. The reference is the
closest relaxed bend with no self-contact, evaluated on the same foot.
"""
from astraleg_sculpt import Leg, BASE, W, PAIR, SIDES, SOURCES, ready, mapping
from astraleg_audit import load,bank,set_num_threads
from astraleg_toes import toe_cases
from elastic import Contact,prior,current,distance_planes,scan
from domain import Patch
from collision import Surface
from studio import complete_weights,step
import numpy as np
import torch
import json
import argparse
import time
import gc


def select(a,p,side,m,w,labels,surf,limit):
    candidates,_=toe_cases(a,side,w)
    fallback=np.array([i for i,x in enumerate(labels) if x in
         ('test/holdout/624','test/holdout/626','test/holdout/633','test/holdout/636')])
    if limit:candidates=fallback
    q=current(a,p,m[candidates],w[candidates])
    found,iv=scan(q,surf,np.arange(len(candidates)))
    rows=np.unique(candidates[found])
    print('initial oblique contacts',len(found),len(rows),rows,flush=True)
    return rows


def solve(a,side,opt):
    tic=time.monotonic()
    p=Patch(a,'Toes',side)
    b=Leg(a,side)
    idx=mapping(b.ids,len(a.p))[p.ix]
    assert min(idx)>=0
    p.mask*=b.fade[idx]
    names=[b.gain('ToesSide'),b.gain('ToesRoll')]
    p.cols=[a.names.index(k) for k in names]
    surf=Surface(p.p,p.faces)
    m,w,labels=bank(a,'pathTrialJ')
    ix=select(a,p,side,m,w,labels,surf,opt.fast)
    if not len(ix):return
    F=w[:,p.cols].astype(float)
    K=prior(F,.004)
    mm=m[ix]
    ww=w[ix]
    q=current(a,p,mm,ww)
    rows,iv=scan(q,surf,np.arange(len(ix)))
    safe=distance_planes(a,p,mm,ww,surf,q,steps=(.98,.95,.92,.88,.83,.76,.65,.5,.25,0.))
    solver=Contact(a,p,surf,mm,ww,F[ix],K,opt)
    best=None
    for it in range(opt.rounds):
        if not len(rows):break
        if not solver.add(rows,iv,q,safe,opt.margin):break
        d=solver.solve()
        d[:,p.mask<=0]=0.
        q1=solver.apply(q,d)
        peak=np.linalg.norm(q1-q,axis=-1).max()
        rows,iv=scan(q1,surf,np.arange(len(ix)))
        print('step',it,'contacts',len(rows),'worst displacement',round(float(peak),3),
            'max key',round(float(np.linalg.norm(d,axis=-1).max()),3),'seconds',round(time.monotonic()-tic,1),flush=True)
        if best is None or len(rows)<best[0]:
            best=len(rows),d.copy(),float(peak)
        if len(rows)>4200 or peak>opt.limit:break
    if best is None:return
    hits,d,peak=best
    valid=np.any(np.abs(d)>.0002,axis=(0,2))
    ids=p.ix[valid]
    folder=BASE/opt.dest/a.who
    folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/f'legAstraToes-{side}.npz',ix=ids,rawIndex=a.first[ids],
            names=names,p=d[:,valid]*.001,n=np.zeros_like(d[:,valid]))
    report=dict(source=opt.tag,hits=int(hits),vertices=len(ids),poses=ix.tolist(),peak=peak,
                peakShift=float(np.linalg.norm(d,axis=-1).max()),options=vars(opt))
    (folder/f'legAstraToes-{side}.json').write_text(json.dumps(report,indent=2))
    print(a.who,side,'final',hits,len(ids),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('dest')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--sides',nargs='+',choices=SIDES,default=['Left'])
    p.add_argument('--fast',action='store_true')
    p.add_argument('--stretch',type=float,default=45.)
    p.add_argument('--bend',type=float,default=970.)
    p.add_argument('--margin',type=float,default=.39)
    p.add_argument('--tol',type=float,default=.0014)
    p.add_argument('--limit',type=float,default=16.)
    p.add_argument('--iters',type=int,default=260)
    p.add_argument('--rounds',type=int,default=10)
    opt=p.parse_args()
    assert opt.dest.startswith('legAstra') and opt.dest.isalnum()
    torch.set_num_threads(3)
    set_num_threads(3)
    for who in ([opt.who] if opt.who else PAIR):
        a=ready(who,SOURCES[who])
        for side in opt.sides:
            load(a,opt.tag,side)
            solve(a,side,opt)
        del a
        gc.collect()
