"""Measure trade-offs of joint centering and twist profiles prior to shape fitting."""
import sys
import numpy as np
import torch
from studio import W,PAIR,Model, Skin, to_np, tensor
from center import align
from motion import original,design,helper_rotations,hinges
from quality import geometry


def probe(a,modes):
    ids,e,tri,ze,zf,names,_=geometry(a)
    take=np.arange(0,len(e),4)
    mask=np.isin(ze[take],np.array([1,2,3,5,6,7]))
    take=take[mask]
    ix,sub=np.unique(e[take],return_inverse=True)
    mesh=Skin(a,ids[ix],normals=False)
    l,r=torch.as_tensor(sub.reshape(-1,2).T.astype(np.int64),device='cuda')
    classes=torch.as_tensor(ze[take].astype(np.int64)-1,device='cuda')
    rest=(mesh.p[l]-mesh.p[r]).norm(dim=-1)
    poses=np.r_[np.arange(1,a.n_dance,7),np.arange(a.n_dance,len(a.m),2)]
    print(a.who,'poses',len(poses))
    print('condition   ',*[f'{v:<11}' for v in names])
    for label,(shares,blend) in modes.items():
        joints=helper_rotations(a,a.m[poses],shares)
        weights=a.coefs[poses].copy()
        for k,n in enumerate(a.names):
            if 'Elbow' in n or 'Knee' in n:weights[:,k]*=blend
        loss=[]
        for first in range(0,len(poses),12):
            s=slice(first,first+12)
            v,_=mesh.evaluate(joints[s],weights[s],False)
            ratio=(v[:,l]-v[:,r]).norm(dim=-1)/rest
            strain=(ratio-1.3).clamp_min(0).square()+(.69-ratio).clamp_min(0).square()
            loss.append(torch.zeros(len(names),device='cuda').scatter_add_(0,classes,strain.sum(0)))
        out=to_np(torch.stack(loss).sum(0))
        print(f'{label:<12}',*[f'{f:10.1f}' for f in out],flush=True)


if __name__=='__main__':
    for who in PAIR:
        a=Model(who).load().set_weights()
        probe(a,{'prior':(original,1)})
        align(a)
        modes={'center':(original,1),'center+':(original,.3),'plain':(original,0),
             'new':(design,.3), 'new0':(design,0)}
        for name in ['Upperarm','Forearm','Thigh','Calf']:
            for first,last in ([(0.,.82),(.15,.8),(.3,.8),(.6,1),(.8,1),(1,1)] if name in ('Thigh','Upperarm') else [(1.,0.),(.5,.6),(.7,.3),(.45,.3),(.8,.7),(.9,.5),(1.,.66)]):
                choices=([first,last],[0,0]) if name in ('Thigh','Upperarm') else ([first,1.],[last*.27,last])
                key=f'{name[:2]}{first}:{last}'
                modes[key]=({**design,name:choices},.3)
        probe(a,modes)
        del a
