"""Refine the narrow exposed edge at the rear of Ms Color's axilla.
Uses only existing shoulder and elbow controls. Store the baseline local
poses for repeated non-destructive visual and numerical comparisons.
"""
from astraskin_upper_adapter import *
import argparse, gc, json
from threadpoolctl import threadpool_limits
from numba import set_num_threads

def savecheck(dest,x):
    np.savez(dest,**vars(x))

def table(q):
    return SimpleNamespace(**dict(np.load(q)))

def obtain(side,o):
    src=W/'metrics'/f'ms-color-{o.bank}-{o.tag}-proximal-{side}.npz'
    if src.exists():
        p=table(src)
        for k in ('sign','staged','hinge','dense','allowed','n'):setattr(p,k,int(getattr(p,k)))
        for k in ('bank','actor','name','side'):setattr(p,k,str(getattr(p,k)))
        return p
    a=ready('ms-color',o.tag)
    p=capture_arm(a,side,o.bank,W/'metrics'/f'ms-color-{o.risk}.npz',span=o.span,keys='all')
    assert not src.exists()
    savecheck(src,p)
    return p

def solve(side,o):
    p=obtain(side,o)
    proof=W/'metrics'/f'ms-color-{o.bank}-{o.tag}-risk-{side}.npz'
    if proof.exists():
        base=table(proof)
    else:
        old=W/'metrics'/'ms-color-figure177-set181-mini181.npz'
        src=np.load(old)
        pairs=src['parts'][src['pair']]
        supplement=np.unique(src['rows'][(pairs==side[0]+'shoulder').any(1)])
        rows=candidate_rows(p,extra=np.unique((supplement[:,None]+np.arange(-3,4)).ravel()))
        base=evaluate_arm(p,rows=rows,span=o.span,edge_guard=.031)
        savecheck(proof,base)
    path=W/'work'/o.dest/p.actor/(o.dest+'-'+side+'Rim.npz')
    h=W/'metrics'/f'ms-color-{o.dest}-{side}.npz'
    extra=[]
    if o.resume:
        asset=patch(p,path)
    else:
        settings=tune(**json.loads(o.detail))
        settings.bound=o.span
        flags=[]
        for src in o.history:
            where=W/'metrics'/f'ms-color-{src}-{side}-full.npz'
            if not where.exists():where=where.with_name(where.name.replace('-full',''))
            d=table(where)
            extra.extend(d.rows);extra.extend(d.weak)
            flags.extend(d.iv.ravel());flags.extend(p.f[d.faces].ravel())
        F=arm_weights(p);x=p.offset[:,0]
        intensity=o.strength+(1.-o.strength)*step((F-settings.corner)/(settings.core-settings.corner))
        intensity*=step((x+110.)/42.)*step((194.-x)/35.)
        asset=solve_arm(p,base,settings,extra_ids=flags,extra_rows=extra,mobility=intensity,shade_strength=o.shade)
        assert asset is not None
        asset=write_arm(p,asset,path)
    rows=None if o.dense else np.unique(np.r_[base.samples,np.arange(0,p.dense,71),np.asarray(extra,int)])
    q=evaluate_arm(p,asset,rows=rows,span=o.span,edge_guard=.031,dense=o.dense)
    if o.dense:h=h.with_name(h.stem+'-full.npz')
    savecheck(h,q)
    hot=q.stats[:,2]>0.
    print(side,'crossing poses',np.unique(q.rows)[:19],'remaining flips',sum(hot),'rows',q.samples[hot][:23],flush=True)
if __name__=='__main__':
    import faulthandler
    faulthandler.dump_traceback_later(450,repeat=True)
    r=argparse.ArgumentParser()
    r.add_argument('dest')
    r.add_argument('--side',choices=SIDES,nargs='+',default=SIDES)
    r.add_argument('--tag',default='build203')
    r.add_argument('--bank',default='set201')
    r.add_argument('--risk',default='build203-set201-all201')
    r.add_argument('--span',type=float,default=38.)
    r.add_argument('--history',nargs='+',default=[])
    r.add_argument('--detail',default='{}')
    r.add_argument('--strength',type=float,default=.72)
    r.add_argument('--shade',type=float,default=.63)
    r.add_argument('--resume',action='store_true')
    r.add_argument('--dense',action='store_true')
    r.add_argument('--scratch',type=Path)
    o=r.parse_args()
    if o.scratch:
        W=o.scratch
        assert all((W/'metrics'/f'ms-color-{o.bank}-{o.tag}-proximal-{s}.npz').is_file()for s in o.side)
    set_num_threads(3)
    with threadpool_limits(1,user_api='blas'):
        for side in o.side:
            solve(side,o)
            gc.collect()
