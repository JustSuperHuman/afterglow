"""Classify connected material folds separately from contact across different limbs."""
import os
os.environ.update(COLOR_DEVICE='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',
                  MKL_NUM_THREADS='2',NUMBA_NUM_THREADS='2')
import time
import json
import argparse
import gc
from collections import Counter
from types import SimpleNamespace
import torch
torch.set_num_threads(2)
from numba import set_num_threads
set_num_threads(2)
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from studio import W,PAIR,DEFAULT_DEVICE,Skin,complete_weights,to_np,unit,mul3,tensor
from rig import control_names
from bend_view import ready
from light_direction import take_data
from cycle_eval import Reader
from collision import Surface
from barrier import record
from astrawaist_probe import intrinsic
from seat_study import groups

# fit.py specifies a training default on import. Restore the CPU audit limit.
torch.set_num_threads(2)
set_num_threads(2)
assert DEFAULT_DEVICE=='cpu'
BASE={'mr-color':'sleeveM103','ms-color':'detailF91'}
SOURCE={'mr-color':'through100','ms-color':'full100b'}
PREFIX='waistAstraDense'


def path(who,stamp='Raw',ending='contact.npz'):
    return W/'metrics'/f'{PREFIX}{stamp}-{who}-{ending}'


def read_risk(a):
    with np.load(W/'metrics'/f'{a.who}-trial52-set100-{SOURCE[a.who]}.npz') as d:
        good=np.flatnonzero(np.isin(d['parts'],['Lhip','Rhip','Lthigh','Rthigh','trunk']))
        mask=np.isin(d['pair'],good).all(1)
        rows=d['rows'][mask]
        raw=d['iv'][mask]
        iv=a.welded[raw]
        assert np.array_equal(raw,a.first[iv])
        return rows,iv


def read(a,r,sel):
    source=r.matrices(sel)
    c=complete_weights(a,source,r.coefs(sel),r.spec['shapes'])
    return a.canonical(source).astype('f'),c


def controls(a):
    names=control_names(a,'Pelvis','')+control_names(a,'Waist','')
    # Airborne side-wall support is evaluated in the source rig, never edited here.
    protected={r['shape'] for r in a.features if r.get('mode')=='hipAir'}
    names=[name for name in names if name not in protected]
    return names,[a.names.index(n) for n in names]


def area(a,near):
    ids=np.flatnonzero(near)
    lut=np.full(len(a.p),-1,dtype=int)
    lut[ids]=np.arange(len(ids))
    tri=lut[a.f[near[a.f].all(1)]]
    edg=lut[a.edges[near[a.edges].all(1)]]
    return ids,lut,tri,edg


def belt(a,iv,halo):
    near=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
    near&=(a.p[:,1]>a.hy-.38)&(a.p[:,1]<a.hy+.31)
    if len(iv):
        keep=np.unique(iv.ravel())
        near&=np.isfinite(cKDTree(a.p[keep]).query(a.p,distance_upper_bound=halo*.001)[0])
    return area(a,near)


def classify(a,rows,iv,radius=129.):
    order=np.argsort(rows,kind='stable')
    cc=np.empty(len(rows),int)
    start=base=0
    for n in np.unique(rows,return_counts=True)[1]:
        ids=order[start:start+n]
        points,j=np.unique(iv[ids],return_inverse=True)
        j=j.reshape(-1,5)
        G=sparse.csr_matrix((np.ones(n*4),(j[:,0].repeat(4),j[:,1:].ravel())),shape=(len(points),)*2)
        count,components=sparse.csgraph.connected_components(G,directed=False)
        cc[ids]=base+components[j[:,0]]
        base+=count
        start+=n
    simple,span=groups(a,iv)
    ids,lut,tri,edg=belt(a,np.empty(0),0.)
    use=(lut[iv]>=0).all(1)
    d=np.full(len(iv),np.inf)
    d[use]=intrinsic(a.p[ids]*1000.,edg,lut[iv[use]],radius+1.)
    bound=np.zeros(base)
    np.maximum.at(bound,cc,d)
    bound=bound[cc]
    mass=np.bincount(cc)[cc]
    center=np.stack([np.bincount(cc,weights=x)[cc]/mass for x in a.p[iv].mean(1).T],1)*1000.
    x,y,z=center.T
    zone=np.where(z<a.head('Hips')[2]*1000.-38.,'rear',
         np.where(np.abs(x)<65.,'medial',np.where(y>a.hy*1000.+70.,'belt','side')))
    zone[bound>radius]='large'
    return dict(rows=rows,iv=iv,span=span,dist=d,bound=bound,cc=cc,xyz=center,group=zone)


def summary(a,d):
    rows,iv,cap,cc,xyz,zone=(d[k] for k in ('rows','iv','bound','cc','xyz','group'))
    print('all',len(rows),'frames',len(np.unique(rows)),'connected islands',len(np.unique(cc)),flush=True)
    for key in np.unique(zone):
        mask=zone==key
        unique=np.unique(cc[mask],return_index=True)[1]
        xyz1=xyz[mask][unique]
        print(' ',key,'cuts',mask.sum(),'poses',len(np.unique(rows[mask])),'islands',len(unique),
              'at',Counter(map(tuple,np.rint(xyz1/25.).astype(int).tolist())).most_common(5),flush=True)
        print('    cap <20,35,50,70,90,120',[(int((mask&(cap<=b)).sum()),len(np.unique(rows[mask&(cap<=b)]))) for b in [20,35,50,70,90,120]],flush=True)


def collect(q,surf,sel):
    hits,iv=record(np.ascontiguousarray(q,dtype=np.float32),surf.edges,surf.f,surf.nodes,1800)
    assert hits.max()<1800
    n,k=np.where(np.arange(1800)<hits[:,None])
    edge,tri=iv[n,k].T
    return sel[n],np.c_[surf.edges[edge],surf.f[tri]]


def raw(a,stamp='Raw',library='set100'):
    t=time.monotonic()
    r=Reader(a,library)
    old,iv0=read_risk(a)
    choose=np.unique(old)
    names,cols=controls(a)
    print(a.who,'names',len(a.names),names,flush=True)
    print('shape',a.p.shape,'hips',a.hy,a.head('Hips'),'base material',a.offsets,flush=True)
    print('old risk',len(old),len(choose),len(np.unique(iv0)),flush=True)
    ids,lut,tri,edg=belt(a,iv0,42.)
    print('near',len(ids),len(tri),len(edg),'uncovered',((lut[iv0]<0).any(1)).sum(),flush=True)
    surf=Surface(a.p[ids],tri)
    s=Skin(a,ids,normals=False)
    results=[]
    for start in range(0,len(choose),48):
        part=choose[start:start+48]
        m,c=read(a,r,part)
        q=to_np(s.evaluate(m,c,False)[0])*1000.
        hits,iv=collect(q,surf,part)
        if len(hits):
            results.append(np.c_[hits,ids[iv]])
        if start%240==0:print(start,round(time.monotonic()-t,2),flush=True)
    records=np.concatenate(results) if results else np.empty((0,6),int)
    d=classify(a,records[:,0],records[:,1:])
    summary(a,d)
    np.savez_compressed(path(a.who,stamp),checked=choose,**d)
    print('time',round(time.monotonic()-t,2),flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--who',nargs='*',choices=PAIR,default=list(PAIR)[::-1])
    arg.add_argument('--stamp',default='Raw')
    arg.add_argument('--source')
    opt=arg.parse_args()
    for who in opt.who:
        a=ready(who,opt.source or BASE[who])
        raw(a,opt.stamp)
        del a
        gc.collect()
