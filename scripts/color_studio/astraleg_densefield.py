"""Profiles of same-leg edge/face encounters in the source clock."""
import argparse
import os
for k in ('NUMBA_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='2'
os.environ['COLOR_DEVICE']='cpu'
os.environ['OPENBLAS_NUM_THREADS']='1'
import json, time, gc
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from studio import W, SIDES, Skin, complete_weights, to_np, relative, norm, step
from bend_view import ready
from light_direction import take_data
from cycle_eval import Reader
from collision import Surface,set_num_threads
from domain import Patch
from rig import control_names
from fit import apply_patch
from barrier import record
import cv2
torch.set_num_threads(2)
set_num_threads(2)
cv2.setNumThreads(1)

TAG={'mr-color':'sleeveM103','ms-color':'detailF91'}
SRC={'mr-color':'through100','ms-color':'full100b'}


def folder(name,who=None):
    path=W/('legAstraDense'+name)
    if who is not None:path=path/who
    path.mkdir(parents=True,exist_ok=True)
    return path


def asset(who,tag=None):
    a=ready(who,tag or TAG[who])
    reader=Reader(a,'set100')
    return a,reader


def motion(a,r,ids):
    m=r.matrices(ids)
    return m,complete_weights(a,m,r.coefs(ids),r.spec['shapes'])


def mask(a,side):
    return ((a.first>=a.offsets[1])&(a.first<a.offsets[4])
        &(a.p[:,0]*(1 if side=='Left'else -1)>0.))


def table(who):
    src=W/'metrics'/f'{who}-trial52-set100-{SRC[who]}.npz'
    with np.load(src)as d:
        return {k:d[k]for k in ('rows','parts','pair','iv','span')}


def groups(t,side,group):
    codes=t['parts']
    def scope(keys):
        sub=[side[0]+k for k in keys.split()]
        return np.isin(codes,sub)[t['pair']]
    if group=='Foot':
        ok=scope('ankle toes shin').all(1)&scope('ankle toes').any(1)
    else:
        ok=scope('knee shin thigh').all(1)&scope('knee shin').any(1)
    return t['rows'][ok].astype(int),t['iv'][ok].astype(int),t['span'][ok]


def graph(a,ids):
    index=np.full(len(a.p),-1,int)
    index[ids]=np.arange(len(ids))
    f=index[a.f]
    return index,f[(f>=0).all(1)]


def profile(a,r,side,group,records,film):
    rows,iv,span=records
    if not len(rows):return
    R,counts=np.unique(rows,return_counts=True)
    dates=np.split(R,np.where(np.diff(R)>1)[0]+1)
    m,w=motion(a,r,R)
    region=a.welded[np.unique(iv)]
    names=control_names(a,'Knee',side)if group=='Knee'else control_names(a,'Ankle',side)+control_names(a,'Toes',side)
    cols=[a.names.index(n)for n in names]
    F=w[:,cols]
    G=film[1][:,cols]
    print(a.who,side,group,len(R),'poses',len(rows),'hits',len(region),'verts',
          'mm range',np.round(1000.*a.p[region].min(0),1),np.round(1000.*a.p[region].max(0),1))
    print('span',np.percentile(span,[0,50,100]).round(1),'clusters',len(dates))
    for k,x in enumerate(names):
        p=F[:,k];g=G[:,k]
        print(x.replace('Response'+side,'').replace('Bend'+side,''),*(round(float(z),4)for z in [p.min(),p.max(),g.min(),g.max()]))
    bones=['Leg']if group=='Knee'else ['Foot','ToeBase']
    joints=[a.idx[side+n]for n in bones]
    v=np.column_stack([Rotation.from_matrix(relative(m,j,a.parents[j])).as_rotvec(degrees=True)for j in joints])
    for d in sorted(dates,key=lambda x:-np.sum(np.isin(rows,x)))[:13]:
        j=np.searchsorted(R,d)
        i=j[counts[j].argmax()]
        print('window',d[0],d[-1],'peak',R[i],r.name(R[i]),counts[i],v[i].round(1))
    print(flush=True)


def parse():
    p=argparse.ArgumentParser()
    p.add_argument('--who',nargs='+',choices=list(TAG),default=list(TAG))
    p.add_argument('--side',nargs='+',choices=SIDES,default=SIDES)
    p.add_argument('--group',nargs='+',choices=('Foot','Knee'),default=['Foot','Knee'])
    return p


if __name__=='__main__':
    opt=parse().parse_args()
    for who in opt.who:
        a,r=asset(who)
        t=table(who)
        film=take_data(a,'staged34')
        print('joint positions',a.knee,a.head('LeftFoot'),a.head('LeftToeBase'),'keys',len(a.names),len(r.spec['shapes']))
        for group in opt.group:
            for side in opt.side:profile(a,r,side,group,groups(t,side,group),film)
        del a,r,t,film
        gc.collect()
