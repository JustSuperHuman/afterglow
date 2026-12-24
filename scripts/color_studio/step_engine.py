"""Differentiable fitting copy of step_arc.lift, using the same units."""
import torch
import numpy as np

def sq(x):return (x*x).sum(-1)
def dot(x,y):return (x*y).sum(-1)
def length(x):return (sq(x)+1.e-22).sqrt()
def normal(x):return x/length(x)[...,None]
def ramp(x):
    z=x.clamp(0.,1.)
    return z*z*(3.-2.*z)
def anti(u):
    a,b,c=u.unbind(-1)
    v=torch.zeros_like(a)
    return torch.stack([v,-c,b,c,v,-a,-b,a,v],-1).reshape(*u.shape,3)
def small(x,y):
    u=normal(x);v=normal(y)
    B=anti(torch.linalg.cross(u,v))
    return torch.eye(3,dtype=u.dtype,device=u.device)+B+(B@B)/(1.+dot(u,v)).clamp(min=1.e-9)[...,None,None]
def rotation(axis,x):
    R=anti(axis)
    return torch.eye(3,dtype=axis.dtype,device=axis.device)+R*x.sin()[...,None,None]+(R@R)*(1.-x.cos())[...,None,None]
def mul(A,v):return (A@v[...,None]).squeeze(-1)
class Crossing:
    def __init__(self,B,P,Q,device='cpu'):
        self.device=device
        t=self.to
        self.B=t(B)
        self.P=t(P)
        self.Q=t(Q)
        self.sign=t([1.,-1.])[None]
        self.Y=t([0.,1.,0.])
        h,k,f=self.P.unbind(-2)
        self.h=h;self.k=k;self.f=f
        u=k-h;v=f-k
        self.u=u;self.v=v
        self.D=f-h
        self.leg=normal(self.D)
        self.m2=sq(u)
        self.diff=sq(u)-sq(v)
        self.pole=u-self.leg*dot(u,self.leg)[...,None]
        self.n=normal(self.pole)
        self.flex=ramp((length(self.pole)-4.)/34.)
        self.room=(.91*((length(u)+length(v))**2-sq(self.D))).clamp(min=.001)
        z=self.Q
        self.surfaces=[z[:,:,:7]-h[:,:,None],z[:,:,7:17]-k[:,:,None],z[:,:,17:]-f[:,:,None]]
    def to(self,x):return torch.as_tensor(x,dtype=torch.float64,device=self.device)
    def move(self,action):
        dx,y,dz,turn,yaw=action.unbind(-1)
        B=self.B[:,None]
        drift=B[...,0]*(self.sign*dx)[...,None]+B[...,2]*dz[...,None]
        move=drift+(y.clamp(min=0.)-drift[...,1])[...,None]*self.Y
        move=move*self.flex[...,None]
        cost=2.*dot(move,self.D)+sq(move)
        gain=torch.rsqrt(1.+(cost.clamp(min=0.)/self.room)**2)
        move=move*gain[...,None]
        d=self.D+move
        u=normal(d)
        F=length(d)
        c=(F*F+self.diff)/(2.*F)
        radius=(self.m2-c*c).clamp(min=1.e-14).sqrt()
        R=rotation(u,self.sign*turn)@small(self.D,d)
        upper=mul(R,self.u)
        new=c[...,None]*u+radius[...,None]*mul(R,self.n)
        first=small(upper,new)@R
        second=small(mul(R,self.v),d-new)@R
        foot=rotation(self.Y,self.sign*yaw)
        K=self.h+new;F=self.f+move
        return (self.h,K,F),(first,second,foot)
    def cloud(self,coords,R):
        return torch.cat([p[:,:,None]+s@r.transpose(-2,-1)for s,p,r in zip(self.surfaces,coords,R)],dim=2)
    def __call__(self,action):
        coords,R=self.move(action)
        return self.cloud(coords,R),coords[1],coords[2]

