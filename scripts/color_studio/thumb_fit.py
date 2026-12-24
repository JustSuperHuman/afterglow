"""Solve a compact, mirrored thumb opposition rule using both hands and finger capsules."""
from hands import *
from studio import Model, tensor, tqrot, to_np
import sys
import torch

def chain(delta,offsets):
    q=torch.cat([torch.sqrt((1.-delta.square().sum(-1,keepdim=True)).clamp_min(.0001)),delta],-1)
    rot=tqrot(q/q.norm(dim=-1,keepdim=True))
    q0=rot[...,0,:,:]
    q1=q0@rot[...,1,:,:]
    q2=q1@rot[...,2,:,:]
    b=torch.stack([q0,q1,q2],dim=-3)
    step=(b@offsets[...,1:,:,None])[...,0]
    return torch.cat([offsets[...,:1,:].expand(*step.shape[:-2],1,3),step],-2).cumsum(-2)

def sample(p,levels=5):
    t=torch.arange(levels,device=p.device)/levels
    points=torch.lerp(p[...,:-1,None,:],p[...,1:,None,:],t[:,None])
    return points.flatten(-3,-2)

def distance_sq(a,b):
    return (a.square().sum(-1)[...,None]+b.square().sum(-1)[:,None,:]-2*(a@b.transpose(-1,-2))).clamp_min(0.)

def train(a):
    raw=np.concatenate([inputs(a,a.m,s) for s in SIDES])
    # Equal weight for clearly different poses. Many library holds are identical.
    ix=np.unique(raw.round(2).reshape(len(raw),-1),axis=0,return_index=True)[1]
    raw=raw[ix]
    ids=joint_ids(a,'Left')
    rest=a.jp[ids]
    reach=np.array([.84,.84,.91,.94,1.05])
    sites=np.concatenate([rest,rest[:,2:3]+(rest[:,2:3]-rest[:,1:2])*reach[:,None,None]],axis=1)
    sites=(sites-a.head('LeftHand'))*1000
    sites[:,1:]=np.diff(sites,axis=1)
    offsets=tensor(sites)
    hand=chain(tensor(four(raw)),offsets[:4])
    centers=sample(hand).flatten(1,2)
    r0=tensor([12.,12.,11.8,11.5,11.1,10.7,10.2,10.1,9.8,9.5,9.2,9.,8.9,8.6,7.2])
    rad=(r0[None,:]*tensor([1.,1.026,.95,.84])[:,None]).flatten()
    rt=tensor([7.,8.,10.,11.,12.,12.,12.,11.8,11.7,11.5,11.,10.8,10.2,9.6,8.5])
    # MCP / IP / pad. Keep a small compliance allowance at the tips.
    gap=rt[:,None]+rad[None,:]+.45
    M=tensor(features(raw))
    closure=M[:,14]
    prior=tensor(base_matrix())
    initial=chain((M@prior).reshape(-1,3,3),offsets[4])
    aim=tensor([[27,-12,25],[63,-57,49],[82,-75,32],[98,-76,5]])
    target=torch.lerp(initial,aim,closure[:,None,None])
    weight=tensor([0.,.18,.56,1.])
    flex=(hand[:,0,2,1]+51).clamp(-16,3)
    target[:,2:,1]+=closure[:,None]*flex[:,None]*.62
    B=prior.clone().requires_grad_()
    opt=torch.optim.LBFGS([B],max_iter=330,history_size=35,line_search_fn='strong_wolfe',tolerance_change=1.e-9)
    def loss(log=False):
        opt.zero_grad()
        v=(M@B).reshape(-1,3,3)
        pts=chain(v,offsets[4])
        t=sample(pts)
        d=distance_sq(t,centers).clamp_min(.1).sqrt()
        violation=(gap-d).relu()
        # Keep the thumb outside the web when abducted, and clear the palm
        # while it crosses to oppose the four fingers.
        radii=((t-tensor([76.,-4.,10.]))/tensor([43.,34.,43.])).norm(dim=-1)
        palm=(1.-radii[:,5:]).relu()*32.
        miss=(pts-target).square().sum(-1)*weight
        c=(miss.mean()*1.2 + violation.square().sum()/len(B)/len(M)*380.
           + palm.square().sum()/len(M)*4.8 + ((B-prior)**2).sum()*19.
           + (v.norm(dim=-1)-.66).relu().square().sum()*18.
           + ((v-(M@prior).reshape(-1,3,3))**2).sum()/len(M)*150.)
        if log:
            print('poses',len(raw),'loss',round(float(c.detach()),2),'max mm',float(violation.max().detach()),'palm',float(palm.max().detach()),
                  'rms',round(float(miss.mean().detach().sqrt()),2),flush=True)
            return
        c.backward()
        return c
    loss(True);opt.step(loss);loss(True)
    return to_np(B)

if __name__=='__main__':
    torch.set_num_threads(3)
    a=Model('mr-color',weld=False).load()
    B=train(a)
    print(B.round(4))
    np.save(W/'work'/f'{sys.argv[1]}.npy',B)

