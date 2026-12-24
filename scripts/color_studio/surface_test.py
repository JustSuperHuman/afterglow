"""Motion-independent intersections in a fixed anatomical volume, excluding nail plates."""
import time, json, argparse
import numpy as np
import torch
from studio import W, PAIR, SIDES, Skin, to_np, Model
from domain import Patch
from collision import Surface, set_num_threads
from motion import hinges, helper_rotations
from bend_view import ready

def region(a,group,sign):
    # Use the original material coordinates to avoid changing the tested area
    # as a consequence of an edit to the rest pose.
    if not hasattr(a,'_original'):
        a._original=Model(a.who,weld=False).P
    points=a._original[a.first]
    x,y,z=points.T
    u=x*sign
    if group=='Elbow':
        m=np.abs(u-a.elbow)<.175
    elif group=='Knee':
        m=(np.abs(y-a.knee)<.254)&(u>.0001)
    elif group=='Shoulder':
        m=(u>.055)&(u<.379)&(y>a.hh-.24)&(y<a.hh+.09)
    elif group=='Hand':
        m=u>a.hand-.092
    elif group=='Foot':
        m=(u>0)&(y<.183)
    elif group=='Hip':
        m=(y>a.hy-.26)&(y<a.hy+.15)
    elif group=='Waist':
        m=(y>=a.hy+.07)&(y<a.hh-.085)&(np.abs(x)<.191)
    elif group=='Arm':
        m=(u>.099)&(u<a.hand+.13)&(y>a.hh-.189)
    elif group=='Leg':
        m=(u>.005)&(y<a.hy+.080)
    else: raise KeyError(group)
    m &= (a.first<a.offsets[4]) & (a.first>=a.offsets[1])
    ids=np.flatnonzero(m)
    lut=np.full(len(m),-1);lut[ids]=np.arange(len(ids))
    f=lut[a.f[m[a.f].all(1)]]
    return ids,f

def measure(a,tag,rows,groups,sides,mode):
    start=time.time()
    out={}
    for group in groups:
        for side in ([''] if group in ('Hip','Waist') else sides):
            ids,f=region(a,group,1 if side!='Right' else -1)
            surf=Surface(a.p[ids],f)
            body=Skin(a,ids,normals=False)
            batch=48
            counts=[]
            for k in range(0,len(rows),batch):
                sel=rows[k:k+batch]
                q,_=body.evaluate(a.m[sel],a.coefs[sel],False)
                counts.extend(surf.count(to_np(q)))
            counts=np.array(counts)
            label=a.labels[rows[np.argmax(counts)]]
            print(a.who,tag,side+group,mode,'samples',len(rows),'intersecting',int((counts>0).sum()),
                  'total',counts.sum(),'max',counts.max(),label,'sec',round(time.time()-start,1),flush=True)
            out[side+group]=dict(count=counts.tolist(),rows=rows.tolist(),worst=label,vertices=len(ids),faces=len(f))
            del body
            (W/'metrics'/f'{a.who}-{tag}-{mode}-contact.json').write_text(json.dumps(out))
    return out

def load_series(who,tag,mode):
    a=ready(who,tag)
    if mode=='sweep':
        angles=np.arange(0,159,1.)
        a.m=hinges(a,angles)
        if a.profile:
            a.m=helper_rotations(a,a.m,a.profile)
        a.labels=['hinge-'+str(d) for d in angles]
        a.set_weights()
        rows=np.arange(len(a.m))
    else:
        a.load(validation=(mode=='holdout')).set_weights()
        rows=np.arange(len(a.m))
        if mode=='sample':
            rows=np.r_[np.arange(0,a.n_dance,7),np.arange(a.n_dance,len(a.m),3)]
    return a,rows

if __name__=='__main__':
    set_num_threads(15)
    torch.set_num_threads(3)
    p=argparse.ArgumentParser()
    p.add_argument('tags',nargs='+')
    p.add_argument('--groups',nargs='+',default=['Elbow','Knee'])
    p.add_argument('--side',choices=SIDES)
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--modes',nargs='+',default=['sample','sweep'])
    args=p.parse_args()
    for who in ([args.who] if args.who else PAIR):
        for tag in args.tags:
            for mode in args.modes:
                a,rows=load_series(who,tag,mode)
                measure(a,tag,rows,args.groups,[args.side] if args.side else SIDES,mode)
                del a

