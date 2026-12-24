"""Localize and inspect short edges in the integrated squat."""
import argparse
import json
import time
from collections import Counter
import numpy as np
import torch
from astraleg_views import BASE,W,ready,Skin,to_np
from astraleg_sculpt import mapping,transform,pose_map
from quality import geometry
from film_check import motions
from rig import control_names
from fit import apply_patch
from domain import Patch
from section import project
from collision import Surface,set_num_threads
from surface_test import region
from studio import norm,unit

WHO='ms-color'
SIDE='Right'

def freeze(a):
    ids,e,f,ze,zf,names,area=geometry(a)
    knee=names.index('knee')+1
    edges=ids[e[ze==knee]]
    faces=ids[f[zf==knee]]
    return edges,faces

def short_edges(a,e,m,w):
    ids=np.unique(e)
    edge=mapping(ids,len(a.p))[e]
    l,r=torch.as_tensor(edge,dtype=torch.int64).T
    mesh=Skin(a,ids,normals=False)
    length=(mesh.p[l]-mesh.p[r]).norm(dim=-1)
    ratios=[]
    for i in range(0,len(m),24):
        x=mesh.evaluate(m[i:i+24],w[i:i+24],False)[0]
        ratios.append(to_np((x[:,l]-x[:,r]).norm(dim=-1)/length))
    return np.concatenate(ratios),to_np(length)*1000.

def inspect(a,m,w,labels,opt):
    e,f=freeze(a)
    ix=np.where(np.asarray([k.split('/')[1]==opt.slug for k in labels]))[0]
    m,w=m[ix],w[ix]
    ratio,length=short_edges(a,e,m,w)
    short=ratio.min(0)<.35
    print('edges and faces',len(e),len(f),'affected',int(short.sum()),'edge frames',int((ratio<.35).sum()))
    ids=np.unique(e[short])
    if not len(ids):return
    mesh=Skin(a,ids)
    v,n=mesh.evaluate(m,w)
    v,n=to_np(v)*1000.,to_np(n)
    p=Patch(a,'Knee',SIDE)
    B,T,ang=project(a,p,m)
    q=(v-B[:,None])@T
    loc=a.p[ids]*1000.-a.head(SIDE+'Leg')*1000.
    local=mapping(ids,len(a.p))
    worst=ratio.min(1).argmin()
    names=control_names(a,'Knee',SIDE)
    print('frame',worst,'angle',ang[worst],[(k,round(float(w[worst,a.names.index(k)]),3))
        for k in names if abs(w[worst,a.names.index(k)])>.001],flush=True)
    details=[]
    for col in np.where(short)[0]:
        r=ratio[:,col]
        frame=int(r.argmin())
        i,j=local[e[col]]
        a0,b0=q[frame,[i,j]]
        v0,v1=v[frame,[i,j]]
        d=v0-v1
        normal=norm(n[frame,i]+n[frame,j])
        row=dict(raw=a.first[e[col]].tolist(),vertices=e[col].tolist(),frame=frame,
                 count=int((r<.35).sum()),ratio=float(r[frame]),length=float(length[col]),
                 position=loc[[i,j]].mean(0).round(3).tolist(),
                 jointPosition=(.5*(a0+b0)).round(3).tolist(),
                 tangentRatio=float(np.linalg.norm(np.cross(normal,norm(d)))))
        print(row['raw'],row['count'],'at',frame,'ratio',round(row['ratio'],4),'length',round(row['length'],3),
              'local',np.round(row['position'],2),'joint',np.round(row['jointPosition'],2),
              'tangent',round(row['tangentRatio'],3))
        details.append(row)
    out=BASE/opt.tag
    out.mkdir(exist_ok=True,parents=True)
    (out/'legAstraFold.json').write_text(json.dumps(details,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag',nargs='?',default='legAstraFold')
    p.add_argument('--src',default='joint19')
    p.add_argument('--take',default='staged19')
    p.add_argument('--slug',default='squat')
    opt=p.parse_args()
    torch.set_num_threads(3)
    set_num_threads(3)
    a=ready(WHO,opt.src)
    labels,m,w=motions(a,[opt.take])
    inspect(a,m,w,labels,opt)
