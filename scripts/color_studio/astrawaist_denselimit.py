"""Smooth per-vertex upper bound on the additional response on known clear poses."""
import os
os.environ['RAYON_NUM_THREADS']='2'
from astrawaist_denseclock import *
from astrawaist_densepack import publish_trial
from clearance import Limits

torch.set_num_threads(2)
set_num_threads(2)


def measured(d):
    if 'rows' not in d:return np.empty(0,int)
    mask=(d['bound']<=75.)&(d['spread']<10.)&(~d['clipped'])&d['edited']
    return np.unique(d['rows'][mask])


def guard(a,p,cache,r,t,o,mat,rows,x):
    # The material guard is measured on the same two-ring halo as denseclock.
    if not len(rows):return x,0
    m,c=read(a,r,rows)
    s,base,trial=cache
    mats=dual_skin(tensor(m[:,:,:3,:]),tensor(quat(m[:,:,:3,:3])),s.j,s.w,s.d)
    q0,n0=pose(s,base,tensor(c),mats)
    q1,n1=pose(s,trial,tensor(c),mats)
    safe,changed=to_np(q0),to_np(q1)
    test=changed+(safe-changed)*x[None,:,None]
    ids,iv=collect(test,p.surface,np.arange(len(rows)))
    if not len(ids):return x,0
    d=classify(a,ids,p.ix[iv])
    zone,across=zones(a,d['iv'],d)
    use=(d['bound']<=75.)&(across<10.)&p.active[iv].any(1)
    if not use.any():return x,0
    added=mat.constrain(changed,safe,iv[use],ids[use],o.margin)
    if not added:return x,0
    return mat.solve(),added


def run(o):
    assert o.layer.startswith(PREFIX) and o.dest.startswith(PREFIX)
    a,folder=start(o.who,o.reference,o.dest)
    t=stacked(a,[o.layer])
    assert not t.added and not np.any(t.n)
    r=Reader(a,o.timeline)
    src=archive(path(a.who,o.audit,'library-old.npz'))
    dst=archive(path(a.who,o.audit,'library-new.npz'))
    bad=measured(dst)
    if not o.include_old:bad=np.setdiff1d(bad,measured(src))
    if o.guards:
        extra=np.unique(np.add.outer(o.guards,np.arange(-6,7)))
        extra=np.setdiff1d(extra,measured(src))
        bad=np.union1d(bad,extra)
    assert len(bad)<500
    p=measure_patch(a,t,0.,False)
    cache=target_fields(a,p,t,True)
    mat=Limits(a,p.ix,p.surface,o.scale)
    x=np.zeros(p.n,'f')
    for turn in range(o.rounds):
        count=0
        for j in range(0,len(bad),52):
            x,n=guard(a,p,cache,r,t,o,mat,bad[j:j+52],x)
            count+=n
        print('guard',turn,'rows',len(bad),'constraints',count,'sites',int((x>.015).sum()),
              'peak',round(float(x.max()),6),flush=True)
        if count==0:break
    assert x.max()>0.
    t.p*=1.-x[p.lut[t.ix]][None,:,None]
    t.p[np.max(np.abs(t.p),axis=-1)<.00000020]=0.
    live=(t.p!=0.).any((0,2))
    t.ix=t.ix[live];t.p=t.p[:,live];t.n=t.n[:,live]
    publish_trial(a,t,folder,o.dest)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dest')
    ap.add_argument('--who',default='ms-color')
    ap.add_argument('--layer',required=True)
    ap.add_argument('--reference',default='waistAstraDenseFold28')
    ap.add_argument('--timeline',default='set163')
    ap.add_argument('--audit',required=True)
    ap.add_argument('--guards',type=int,nargs='+')
    ap.add_argument('--include-old',action='store_true')
    ap.add_argument('--rounds',type=int,default=10)
    ap.add_argument('--margin',type=float,default=.27)
    ap.add_argument('--scale',type=float,default=.44)
    run(ap.parse_args())
