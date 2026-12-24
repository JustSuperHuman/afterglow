"""Penalize loss of cross-section area away from muscle contact.
Measure in each limb's own moving plane, including the dimension hidden in a front view.
"""
import numpy as np
import torch
from studio import tensor,position,norm,SIDES
from volume import stations,measure

class Fullness:
    def __init__(self,s):
        p=s.patch
        arm=p.group in ('Elbow','Shoulder','Wrist')
        a=s.a
        points=position(s.frame,a.jp)
        ids=[];bases=[];target=[];floor=[];weights=[]
        lut=np.full(len(a.p),-1);lut[p.ix]=np.arange(len(p.ix))
        for side in ((p.side,) if p.side else SIDES):
            i0,j0,k0=[a.idx[side+name] for name in (('Arm','ForeArm','Hand') if arm else ('UpLeg','Leg','Foot'))]
            x=norm(points[:,j0]-points[:,i0])
            y=norm(points[:,k0]-points[:,j0])
            bend=np.arccos(np.sum(x*y,axis=1).clip(-1.,1.))
            for part,c,i,j,l,index in stations(a,side,arm,dense=True):
                local=lut[index]
                if np.any(local<0) or p.mask[local].mean()<.085: continue
                r=norm(a.jp[j]-a.jp[i])
                area,ratio=measure((1000*a.p[index])[None],r[None])
                if ratio[0]<.55: continue
                axis=norm(points[:,j]-points[:,i])
                u=norm(np.cross(axis,np.where(abs(axis[:,1:2])<.9,np.array([0,1,0.]),np.array([0,0,1.]))))
                v=np.cross(axis,u)
                reach=1.15*np.sqrt(2*area[0])/np.tan(np.maximum((np.pi-bend)*.5,.05))+40
                active=np.clip((((1-c) if not part else c)*l*1000-reach+11)/20,0.,1.)
                active=np.maximum(active,np.clip((.92-bend)/.30,0.,1.))
                ids.append(local)
                bases.append(np.stack([u,v],-1))
                target.append(area[0])
                # The natural contact with the chest affects only the top of the arm.
                area_goal=(.91 if c>=.58 or part else .859) if arm else .853
                if arm and not part and c<=.4:area_goal=.786
                floor.append([area_goal,min(.695,ratio[0]*.975) if part or c>=.58 else min(.643,ratio[0]*.95)])
                weights.append(active)
        if not ids:
            self.points=None
            return
        width=max(map(len,ids))
        ix=np.array([np.pad(index,(0,width-len(index)),mode='edge') for index in ids])
        wt=(np.arange(width)[None,:]<np.array(list(map(len,ids)))[:,None]).astype(float)
        self.points=torch.as_tensor(ix.astype(np.int64),device='cuda')
        self.rot=tensor(np.stack(bases,1))
        self.normal=tensor(wt/wt.sum(1)[:,None])
        self.ref=tensor(target)
        self.bound=tensor(floor)
        self.w=tensor(np.stack(weights,1))*(1.0 if arm else .6)

    def loss(self,q):
        if self.points is None:return q.new_zeros(())
        v=(q[:,self.points]@self.rot)
        v=v-(v*self.normal[...,None]).sum(-2,keepdim=True)
        cov=v.transpose(-1,-2)@(v*self.normal[...,None])
        x,y,z=cov[...,0,0],cov[...,1,1],cov[...,0,1]
        area=(x*y-z.square()).clamp_min(1.).sqrt()/self.ref
        disc=((x-y).square()+4*z.square()+.0001).sqrt()
        ratio=((x+y-disc).clamp_min(.001)/(x+y+disc).clamp_min(.1)).sqrt()
        small=(self.bound[:,0]-area).relu().square()
        big=(area-1.21).relu().square()
        flat=(self.bound[:,1]-ratio).relu().square()
        return ((small*4600+big*440+flat*1750)*self.w).sum()

