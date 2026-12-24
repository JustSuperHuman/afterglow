"""Linear support-plane constraints on exact skinned leg surfaces."""
import numpy as np
import torch
from studio import W

class Pressure:
    def __init__(self,a,active,actor,o):
        lookup=np.full(max(66106,active.max()+1),len(active),int)
        lookup[active]=np.arange(len(active))
        records=[]
        for i,tag in enumerate(o.envelope):
            f=W/'work'/tag/(a.who+'-step-plane.npz')
            with np.load(f)as file:
                d=dict(file)
            d['weight']*=o.memory**(len(o.envelope)-i-1)
            records.append(d)
        data={k:np.concatenate([d[k]for d in records]) for k in records[0]}
        keys=lookup[data['rows']]
        idx=np.flatnonzero(keys<len(active))
        k=keys[idx]
        print('accepted',len(idx),'planes of',len(keys),'poses',len(np.unique(k)),flush=True)
        tk=lambda name:actor.to(data[name][idx])
        ix=lambda v:torch.as_tensor(v,dtype=torch.long,device=actor.device)
        self.left=(ix(k),0,ix(data['leg'][idx]))
        self.right=(ix(k),1,ix(data['other'][idx]))
        repeats=np.bincount(k)[k]
        self.cost=o.load*tk('weight')*actor.to(.36+.64/np.sqrt(repeats))
        self.u=tk('x');self.v=tk('y')
        self.goal=tk('goal')+o.rim
        self.axis=tk('axis')
    def residual(self,coords,rot):
        c=torch.stack(coords,2)
        r=torch.stack(rot,2)
        def physical(side,p):return c[side]+(r[side]@p[...,None]).squeeze(-1)
        d=physical(self.left,self.u)-physical(self.right,self.v)
        return (self.goal-(d*self.axis).sum(-1)).relu()
    def loss(self,coords,rot):
        value=self.residual(coords,rot)
        return (self.cost*value.square()).sum()

def options(p):
    p.add_argument('--envelope',nargs='+')
    p.add_argument('--load',type=float,default=6.)
    p.add_argument('--rim',type=float,default=2.96)
    p.add_argument('--memory',type=float,default=.77)
    p.add_argument('--restore')
    p.add_argument('--orient',type=float,default=0.)

