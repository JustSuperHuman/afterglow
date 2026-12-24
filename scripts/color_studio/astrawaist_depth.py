"""Estimate penetration depth on the large crossing poses, not patch geometry.

Inspect both directions of a thigh pair and thigh-to-trunk. Exclude witnesses
near open clipping boundaries. Results are signed closest-point estimates
on the skinned surface in millimetres, not a required translation.
"""
import argparse
import gc
import json
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

from bend_view import ready
from closest import evaluate
from collision import Surface,set_num_threads
from pose_bank import bank
from studio import PAIR,W,Skin,to_np


class Wall:
    def __init__(self,p,faces,mask,source):
        self.ids=np.flatnonzero(mask)
        lookup=np.full(len(p),-1)
        lookup[self.ids]=np.arange(len(self.ids))
        f=lookup[faces[mask[faces].all(1)]]
        self.surface=Surface(p[self.ids],f)
        edges=np.sort(np.c_[f.ravel(),np.roll(f,1,axis=1).ravel()],axis=1)
        keys,count=np.unique(edges,return_counts=True,axis=0)
        self.border=np.unique(keys[count==1])
        self.probes=np.flatnonzero(source)

    def depth(self,P):
        target=P[:,self.ids].copy()
        probes=P[:,self.probes].copy()
        foot=evaluate(target,self.surface.f,self.surface.nodes,probes)
        result=np.zeros(len(P))
        for i in range(len(P)):
            negative=np.flatnonzero(foot[i,:,0]<-.002)
            if not len(negative):continue
            witness=probes[i,negative]-foot[i,negative,1:]*foot[i,negative,:1]
            margin=cKDTree(target[i,self.border]).query(witness)[0]
            keep=negative[margin>11.]
            if len(keep):result[i]=-foot[i,keep,0].min()
        return result


def inspect(who,opt):
    t=time.monotonic()
    a=ready(who,opt.base)
    with np.load(W/'metrics'/f'{opt.contacts}-{who}-contacts.npz')as d:
        r=d['rows']
        lib=r<5503
        rows=np.unique(r[lib]);labels=d['labels'][rows]
        available=d['iv'][lib]
        spans=d['gap'][lib]
    m,w,l=bank(a,'pathTrialJ')
    assert labels.tolist()==[l[i]for i in rows]
    M=a.canonical(m[rows].astype(float),'Hips').astype('f')
    weights=w[rows]
    x,y,z=a.p.T
    use=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
    ids=np.flatnonzero(use&(abs(x)<.29)&(y>a.knee-.080)&(y<a.hy+.432))
    lookup=np.full(len(a.p),-1);lookup[ids]=np.arange(len(ids))
    f=lookup[a.f[use[a.f].all(1)]]
    f=f[(f>=0).all(1)]
    p=a.p[ids]*1000.
    p[:,1]-=a.hy*1000.
    x,y,z=p.T
    which=a.J[a.first[ids]]
    weights0=a.W[a.first[ids]]
    joints=np.asarray([1 if 'Left'in k else -1 if 'Right'in k else 0 for k in a.joints])
    score=(joints[which]*weights0).sum(1)
    left=(score>0.)|((score==0.)&(x>0.))
    # Exclude the inner saddle and boundaries of the selected torso band.
    walls={
        'thighTrunk':Wall(p,f,y>30.,(y<-64.)&(y>=-421.)),
        'leftIntoRight':Wall(p,f,(~left)&(y<-101.),left&(y<-116.)&(y>=-421.)),
        'rightIntoLeft':Wall(p,f,left&(y<-101.),(~left)&(y<-116.)&(y>=-421.))
    }
    skin=Skin(a,ids,device='cpu',normals=False)
    distances=[]
    for start in range(0,len(rows),9):
        sl=slice(start,start+9)
        P=to_np(skin.evaluate(M[sl],weights[sl],False)[0])*1000.
        view=np.column_stack([wall.depth(P)for wall in walls.values()])
        distances.append(view)
        if not start%45:print(who,start,len(rows),round(time.monotonic()-t,1),flush=True)
    distances=np.concatenate(distances)
    values={int(k):dict(zip(walls,np.round(depth,3).tolist()))for k,depth in zip(rows,distances)}
    path=W/'metrics'/f'{opt.stamp}-{who}-depth.json'
    path.write_text(json.dumps(values,indent=2))
    for key,v in zip(walls,distances.T):
        top=np.argsort(-v)[:6]
        print(who,key,[(int(rows[j]),round(float(v[j]),2))for j in top],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('base');ap.add_argument('contacts');ap.add_argument('stamp')
    ap.add_argument('--who',choices=PAIR)
    opt=ap.parse_args()
    assert opt.stamp.startswith('waistAstra')
    torch.set_num_threads(1);set_num_threads(1)
    for who in ([opt.who]if opt.who else PAIR):
        inspect(who,opt)
        gc.collect()
