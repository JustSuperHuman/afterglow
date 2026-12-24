"""Incremental separating planes on actual edge / triangle contacts.
Build the active set in millimetres on the CPU, then solve the fixed sparse
constraints alongside all other energies on the GPU. No runtime simulation.
"""
import numpy as np
import torch
from numba import njit, prange, set_num_threads
from collision import Surface, crossings
from studio import tensor, to_np, unit

@njit(cache=True,parallel=True)
def record(v,edges,f,nodes,cap):
    hits=np.zeros(len(v),np.int64)
    pairs=np.empty((len(v),cap,2),np.int32)
    for i in prange(len(v)):
        hits[i]=crossings(v[i],edges,f,nodes,pairs[i])
    return hits,pairs

class Barrier:
    def __init__(self,s):
        set_num_threads(12)
        p=s.patch
        active=p.mask>.07
        self.surf=Surface(p.p,p.faces[active[p.faces].any(1)],p.edges[active[p.edges].any(1)])
        self.index=None
        self.margin={'Digits':.89,'Wrist':.8,'Shoulder':2.48,'Pelvis':2.42,'Ankle':.91,'Waist':.99}.get(p.group,1.85)
        self.strength={'Digits':1.49,'Wrist':.26,'Waist':.57,'Shoulder':.53,'Pelvis':.64}.get(p.group,.48)
        self.length=len(p.p)

    @torch.no_grad()
    def find(self,s,q):
        surf=self.surf
        q=q.contiguous()
        v=to_np(q)
        hits,pairs=record(v,surf.edges,surf.f,surf.nodes,4800)
        row,c=np.where(np.arange(pairs.shape[1])[None,:]<hits[:,None])
        print('   contacts',np.count_nonzero(hits),'poses',int(hits.sum()),'cuts',flush=True)
        if not len(row):return 0
        e,f=pairs[row,c].T
        ix=np.c_[surf.edges[e],surf.f[f]]
        idx=torch.as_tensor(ix+row[:,None]*self.length,device='cuda')
        a,b,i,j,k=q.view(-1,3)[idx].unbind(1)
        # The intersection is a point attached to each of the two material faces.
        # Move these two points apart. Allow sliding in both tangent directions.
        R=torch.stack([b-a,i-j,i-k],dim=-1)
        solution,info=torch.linalg.solve_ex(R,(i-a)[...,None])
        t,u,w=solution.squeeze(-1).unbind(-1)
        weights=torch.stack([t-1,-t,1-u-w,u,w],dim=1)
        ii,jj,kk=s.i,s.j,s.h
        face=torch.linalg.cross(q[:,jj]-q[:,ii],q[:,kk]-q[:,ii])
        acc=torch.zeros_like(q)
        for field in [ii,jj,kk]:acc.index_add_(1,field,face)
        actual=unit(acc)
        # Use the bind frame to orient normals on temporarily folded faces.
        ca=(actual*s.baseB).sum(-1,keepdim=True)
        normal=unit(s.baseB+actual*(ca+.3).clamp(0,1))
        data=normal.reshape(-1,3)[idx]*weights[...,None]
        outward0=unit(-data[:,:2].sum(1))
        outward1=unit(data[:,2:].sum(1))
        d=unit(outward0-outward1)
        facing=(outward0*outward1).sum(-1)
        ref_sep=(s.p[torch.as_tensor(ix.astype('int64'),device='cuda')]*weights[...,None]).sum(1).norm(dim=-1)
        # Very local foldovers need only a fraction of a millimetre of clearance.
        # The fold and metric terms govern contacts with shared tangent planes.
        ok=(info==0)&torch.isfinite(d).all(-1)&(solution.abs().amax((1,2))<1.02)&(facing<.93)
        dist=(self.margin*torch.ones_like(facing)).minimum(.34*ref_sep+.06)
        dist*=((1.15-facing)*.8).clamp(.17,1.)
        n=int(ok.sum())
        if n==0:return 0
        entries=(idx[ok],weights[ok],d[ok],dist[ok])
        if self.index is not None:entries=tuple(torch.cat([a,b]) for a,b in zip(self.index,entries))
        self.index=entries
        return n

    def loss(self,q):
        idx,w,d,dist=self.index
        points=q.reshape(-1,3)[idx]
        projected=(points*d[:,None,:]).sum(-1)
        sep=(projected*w).sum(-1)
        return self.strength*(dist-sep).relu().square().sum()

