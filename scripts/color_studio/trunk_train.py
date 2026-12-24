"""Smooth projection of anatomical constraints onto pose space.
Losses on source-clock first and second differences include circular seams.
"""
from swivel import *
from cycle_eval import Reader
from posture import balance
from studio import DEFAULT_DEVICE
import trunk_field as field
import argparse,torch,time
from torch import nn

def get(a,o):
    dst=W/'work'/o.teacher
    dst.mkdir(parents=True,exist_ok=True)
    path=dst/(a.who+'-'+o.source+'-trunk.npz')
    if path.exists():return dict(np.load(path))
    ref=json.loads((W/'test'/(o.teacher+'.json')).read_text())[o.target]
    src=Reader(a,o.source)
    net=read_net(a,'swivel50')
    result=[]
    for j in range(0,src.steps[-1],1250):
        m=swivel(a,src.matrices(slice(j,j+1250)),net)
        x,g=field.inputs(a,m)
        angles=np.stack(balance(a,m,**ref)[:4],1)
        result.append((x,g,angles))
    x,g,y=map(np.concatenate,zip(*result))
    valid=np.repeat([i%7==2 for i in range(len(src.frames))],src.frames)
    data=dict(x=x,gate=g,target=y,prev=src.adjacent(),valid=valid)
    np.savez(path,**data)
    return data

def fit(a,o):
    d=get(a,o)
    rows=np.flatnonzero((d['gate']>.0001)&(~d['valid'] if o.split else np.ones(len(d['gate']),bool)))
    lut=np.full(len(d['prev']),len(rows),int);lut[rows]=np.arange(len(rows))
    t=lambda x:torch.as_tensor(np.ascontiguousarray(x),device=DEFAULT_DEVICE,dtype=torch.float32)
    ind=lambda x:torch.as_tensor(np.ascontiguousarray(x),device=DEFAULT_DEVICE,dtype=torch.long)
    prev=ind(lut[d['prev'][rows]])
    nxt=ind(lut[np.argsort(d['prev'])[rows]])
    mu=d['x'][rows].mean((0,1))
    x=t(d['x'][rows]-mu)
    g=t(d['gate'][rows])[:,None]
    y=t(d['target'][rows])
    if o.gain!=1.:
        y=y*o.gain
    limit=[57.,66.,61.,42.]
    m=nn.Sequential(nn.Linear(x.shape[2],o.hidden),nn.Tanh(),nn.Linear(o.hidden,o.inner),nn.Tanh(),nn.Linear(o.inner,4),nn.Tanh()).to(DEFAULT_DEVICE)
    with torch.no_grad():
        m[-2].weight.mul_(.02);m[-2].bias.zero_()
    amp=t(limit)*g
    if o.warm:
        init=field.read(a,o.warm)
        with torch.no_grad():
            for module,r in zip([k for k in m if isinstance(k,nn.Linear)],init['layers']):
                module.weight.copy_(t(r)[:,1:]);module.bias.copy_(t(r)[:,0])
    # Relative contributions of pelvis, spinal segments and chest to the
    # head and wrist trajectories grow along the chain.
    anchors=t([[.91,0.,0.,0.],[0.,.63,0.,0.],[0.,0.,.90,0.],[0.,0.,0.,1.26]])
    motion=t([[.52,0.,0.,.23],[0.,.45,0.,.085],[0.,0.,.65,.24],[0.,0.,0.,.76]])
    asym=t([1.,.45,.76,1.0])*o.penalty
    def loss(printing=False):
        pose=amp*m(x).mean(1)
        delta=(pose-y)@anchors
        small=(delta.square()+(delta-.8).relu().square()*asym).sum(1)
        state=pose@motion
        p=torch.cat((state,torch.zeros_like(state[:1])),0)
        back=state-p[prev]
        fwd=p[nxt]-state
        velocity=(back.square()+fwd.square()).sum(1)*.5
        acc=(fwd-back).square().sum(1)
        # Bound rapid individual changes, including in large or fast moves.
        shock=(velocity*.25).square()+(acc*1.25).square()
        prior=pose.square().sum(1)*o.prior
        total=small+velocity*o.speed+acc*o.acc+shock*o.peak+prior
        l=total.mean()+o.reg*sum(z.square().sum()for z in m.parameters())
        if printing:
            def view(x):return np.round(np.percentile(x.detach().cpu().numpy(),[95.,99.95,100.]),2).tolist()
            print('loss',round(float(l),4),'diff',view(abs(delta)),'deg/sec frame',view(velocity.sqrt()),'acc',view(acc.sqrt()),'extremes',pose.min(0).values.tolist(),flush=True)
        return l
    def save():
        layers=[]
        for n in m:
            if isinstance(n,nn.Linear):layers.append(np.c_[n.bias.detach().cpu().numpy(),n.weight.detach().cpu().numpy()].round(8).tolist())
        values=dict(quiet=o.quiet,mean=mu.round(8).tolist(),limit=limit,release=[o.neck,o.arm,o.hand],layers=layers)
        dst=W/'work'/o.dest
        dst.mkdir(exist_ok=True,parents=True)
        (dst/(a.who+'-trunk.json')).write_text(json.dumps(values,separators=(',',':')))
    opt=torch.optim.LBFGS(m.parameters(),lr=.91,max_iter=42,history_size=27,line_search_fn='strong_wolfe',tolerance_change=1.e-8)
    def closure():
        opt.zero_grad(set_to_none=True)
        z=loss()
        z.backward()
        return z
    print(a.who,'active',len(rows),'split',o.split,flush=True)
    with torch.no_grad():loss(True)
    start=time.monotonic()
    for j in range(o.steps):
        opt.step(closure)
        print(j,'time',round(time.monotonic()-start,2),end=' ')
        with torch.no_grad():loss(True)
        save()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest');p.add_argument('--who',nargs='+',choices=PAIR,default=PAIR)
    p.add_argument('--teacher',default='trunk55');p.add_argument('--target',type=int,default=3)
    p.add_argument('--source',default='dense35');p.add_argument('--warm');p.add_argument('--split',action='store_true')
    for key,k in dict(quiet=0.,hidden=42,inner=24,steps=15,speed=4.3,acc=32.,reg=.00052,gain=1.,peak=8.,penalty=1.55,prior=.026,neck=.44,arm=.27,hand=.17).items():
        p.add_argument('--'+key,type=type(k),default=k)
    o=p.parse_args()
    torch.set_num_threads(4)
    for who in o.who:
        torch.manual_seed(52121)
        fit(Model(who,'trial52',weld=False),o)
