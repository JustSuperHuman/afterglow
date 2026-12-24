"""Fit the mirrored swivel field with analytic contact gradients and temporal
regularization. No phase, clip name or playback state is needed in either runtime.
"""
from swivel import *
from cycle_eval import Reader
from stance_guard import rules
from studio import DEFAULT_DEVICE
import argparse,torch,time
from torch import nn

def dataset(a,o):
    path=W/'work'/o.profile/f'{a.who}-{o.source}-lanes.npz'
    if path.exists():
        return dict(np.load(path))
    G=np.array(rules(a,o.profile)['radius'])[:15]
    I,J=cross_id(G)
    data=Reader(a,o.source)
    n=data.steps[-1]
    valid=np.repeat([i%7==2 for i in range(len(data.frames))],data.frames)
    result=[]
    for idx in range(0,n,1370):
        m=data.matrices(slice(idx,idx+1370))
        x,gate,jnts=features(a,m)
        rows=np.flatnonzero(gate>.00002)
        if not len(rows):continue
        A=[];B=[];C=[]
        for d,sgn in zip(jnts,[1,-1]):
            P,R=d
            h,k,f=P[:,rows]
            points=samples(P[:,rows],R[:,rows],sgn,G)
            V=np.concatenate([points,k[:,None,:]],1)
            u=norm(f-h)[:,None]
            r=V-h[:,None]
            perp=r-u*dot(r,u)[...,None]
            A.append(V)
            B.append(perp)
            C.append(np.cross(u,r))
        g=size(A[0][:,I]-A[1][:,J])-G[I,4]-G[J,4]
        result.append((idx+rows,x[rows],gate[rows],np.stack(A,1),np.stack(B,1),np.stack(C,1),g))
    rows,X,gate,A,B,C,g=map(np.concatenate,zip(*result))
    # Keep the pairs within range of the maximum practical knee displacement.
    args=np.argsort(g,axis=1)[:,:23]
    data0=dict(ix=rows,x=X,gate=gate,A=A,B=B,C=C,initial=g.min(1),i=I[args],j=J[args],
               r=G[I[args],4]+G[J[args],4],next=data.adjacent(),valid=valid[rows])
    np.savez(path,**data0)
    return data0

def configure(a,o):
    data=dataset(a,o)
    device=DEFAULT_DEVICE
    def t(x):return torch.as_tensor(np.ascontiguousarray(x),device=device,dtype=torch.float32)
    def ind(x):return torch.as_tensor(np.ascontiguousarray(x),device=device,dtype=torch.long)
    # Compact the sampled rows, keeping the true temporal neighbours and
    # a single zero row for any neighbour outside the field's support.
    D=data['ix']
    prev=data['next']
    keep=np.flatnonzero(~data['valid'] if o.split else np.ones(len(D),bool))
    rows=D[keep]
    lut=np.full(len(prev),len(keep),np.int64)
    lut[rows]=np.arange(len(rows))
    inv=np.argsort(prev)
    p=ind(lut[prev[rows]])
    n=ind(lut[inv[rows]])
    raw=data['x'][keep]
    center=raw.mean((0,1))
    x=t(raw-center)
    k=t(data['gate'][keep])[:,None]*t([1.,-1.])*o.bound
    # Each point is its original position plus B (cos angle - 1) + C sin angle.
    A,B,C=[t(data[key][keep])for key in ('A','B','C')]
    ii,jj=[ind(data[key][keep])for key in ('i','j')]
    radius=t(data['r'][keep])
    batch=torch.arange(len(rows),device=device,dtype=torch.long)[:,None]
    tau=o.smooth
    width=x.shape[-1]
    net=nn.Sequential(nn.Linear(width,o.units),nn.Tanh(),nn.Linear(o.units,o.inner),nn.Tanh(),nn.Linear(o.inner,1),nn.Tanh()).to(device)
    with torch.no_grad():
        net[-2].weight.mul_(.025);net[-2].bias.zero_()
    def objective(report=False):
        turn=net(x)[...,0]*k
        theta=turn[:,:,None,None]
        move=B*(theta.cos()-1.)+C*theta.sin()
        q=A+move
        d=(q[batch,0,ii]-q[batch,1,jj]).norm(dim=-1)-radius
        gap=-tau*torch.logsumexp(-d/tau,dim=1)
        error=(o.goal-gap).relu()
        # Robust above the range reachable by swivel alone.
        contact=error.square()/(1.+error/o.clip)
        delta=move[:,:,-1]
        # A rotation still has a cost when the knee is nearly straight.
        state=torch.cat([delta,turn[...,None]*o.lever],2)
        padded=torch.cat([state,torch.zeros_like(state[:1])],0)
        fwd=padded[n]-state
        back=state-padded[p]
        acc=fwd-back
        speed=(back.square()+fwd.square()).sum((1,2))*.5
        slew=acc.square().sum((1,2))
        strain=turn.square().sum(1)*o.angle**2+delta.square().sum((1,2))*o.pose**2
        excess=(speed*.00390625).square()+(slew*.015625).square()
        hinge=contact+strain+speed*o.speed**2+slew*o.acc**2+excess*o.peak
        loss=hinge.mean()+o.norm*sum(v.square().sum()for v in net.parameters())
        if report:
            def measure(v):
                u=v.detach().cpu().numpy()
                return np.round(np.percentile(u,[50,95,99.95,100]),2).tolist()
            print('cost',round(float(loss),4),'negative',int((gap<0).sum()),'below 3',int((gap<3.).sum()),'angle',measure(turn.abs()*57.296),
                  'step',measure(torch.sqrt(speed)),'acc',measure(torch.sqrt(slew)),flush=True)
        return loss
    def save():
        layers=[np.c_[module.bias.detach().cpu().numpy(),module.weight.detach().cpu().numpy()].round(8).tolist() for module in net if isinstance(module,nn.Linear)]
        cfg=dict(layers=layers,offset=center.round(8).tolist(),bound=o.bound)
        path=W/'work'/o.dest
        path.mkdir(parents=True,exist_ok=True)
        (path/f'{a.who}-swivel.json').write_text(json.dumps(cfg,separators=(',',':')))
        return cfg
    print(a.who,device,'rows',len(rows),'split',o.split,flush=True)
    with torch.no_grad():objective(True)
    if o.warm:
        init=read_net(a,o.warm)
        with torch.no_grad():
            for mod,vals in zip([z for z in net if isinstance(z,nn.Linear)],init['layers']):
                mod.bias.copy_(t(vals)[:,0]);mod.weight.copy_(t(vals)[:,1:])
            objective(True)
    opt=torch.optim.LBFGS(net.parameters(),lr=.88,max_iter=40,line_search_fn='strong_wolfe',history_size=26,tolerance_change=1.e-7)
    def closure():
        opt.zero_grad(set_to_none=True)
        loss=objective()
        loss.backward()
        return loss
    start=time.monotonic()
    for j in range(o.steps):
        opt.step(closure)
        print(j,'sec',round(time.monotonic()-start,1),end=' ',flush=True)
        with torch.no_grad():objective(True)
        save()

if __name__=='__main__':
    c=argparse.ArgumentParser()
    c.add_argument('dest');c.add_argument('--profile',default='shape43');c.add_argument('--source',default='dense35')
    c.add_argument('--split',action='store_true');c.add_argument('--warm')
    c.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    c.add_argument('--units',type=int,default=48);c.add_argument('--inner',type=int,default=24);c.add_argument('--steps',type=int,default=7)
    for k,d in [('goal',7.0),('clip',23.),('bound',.48),('smooth',2.38),('angle',13.),('pose',.044),('speed',.62),('acc',1.9),('peak',1.6),('norm',.00068),('lever',112.)]:
        c.add_argument('--'+k,type=float,default=d)
    o=c.parse_args()
    torch.set_num_threads(4)
    for who in o.who:
        torch.manual_seed(14479)
        configure(Model(who,'motion35',weld=False),o)

