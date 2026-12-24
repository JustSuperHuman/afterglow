"""Train a small mirrored residual field against leg and toe clearance.
The linearization is for offline fitting only. The runtime solves both
two-link chains exactly and never scales a limb.
"""
from stride_space import *
from cycle_eval import Reader
from stance_guard import rules
from sole_contact import guides_foot,points
from studio import DEFAULT_DEVICE
import argparse,torch,time
from torch import nn

def guide_field(a,Q,G,S):
    pts=[];anchors=[]
    for j,s in enumerate(SIDES):
        P,R=joints(a,Q,s)
        low=samples(P,R,1-2*j,G)
        ankle,off=points(a,Q,s,S,1-2*j)
        y=ankle[:,None]+off
        pts.append(np.concatenate([low,y],1))
        anchors.append(np.stack([P[0],P[1],y[:,-2]],1))
    return np.stack(pts,1),np.stack(anchors,1)
def get_data(a,o):
    path=W/'work'/o.data
    path.mkdir(parents=True,exist_ok=True)
    dst=path/(a.who+'-stride.npz')
    if dst.exists():return dict(np.load(dst))
    src=Reader(a,o.source)
    G=np.array(rules(a,'shape43')['radius'])[:15]
    S=np.array(guides_foot(a.who))
    radii=np.r_[G[:,4],S[:,4]]
    I,J=cross_id(G)
    x,y=np.where(np.maximum(*np.indices((len(S),len(S))))>1)
    I=np.r_[I,x+len(G)];J=np.r_[J,y+len(G)]
    size0=radii[I]+radii[J]
    mode=np.maximum(I,J)>=len(G)
    net=read_net(a,'swivel50')
    table=[]
    for k in range(0,len(src.store),1280):
        m=swivel(a,src.matrices(slice(k,k+1280)),net)
        f,g=measure(a,m)
        sel=np.flatnonzero(g.max(1)>.001)
        if not len(sel):continue
        m=m[sel];v,h=guide_field(a,m,G,S)
        d=v[:,0,I]-v[:,1,J]
        sep=size(d)-size0
        # Near each limb choose the most limiting pairs. Treat the foot
        # separately so a larger shin contact never masks a caught toe.
        a1=np.argsort(np.where(mode[None],1.e6,sep),axis=1)[:,:11]
        a2=np.argsort(np.where(mode[None],sep,1.e6),axis=1)[:,:9]
        use=np.concatenate([a1,a2],1)
        b=np.arange(len(sel))[:,None]
        deriv=[];position_d=[]
        for j in [0,1,2]:
            z=np.zeros((len(sel),5))
            value=.019 if j==0 else .045
            if not j:z[:,0]=value
            else:z[:,2*j-1:2*j+1]=value
            pos,w1=guide_field(a,move(a,m,z),G,S)
            neg,w2=guide_field(a,move(a,m,-z),G,S)
            grad=(pos-neg)/(2*value)
            rel=(w1-w2)/(2*value)
            if not j:
                deriv.append(grad[b,0,I[use]]-grad[b,1,J[use]])
                position_d.append(rel)
            else:
                deriv.extend([grad[b,0,I[use]],-grad[b,1,J[use]]])
                position_d.extend([rel*mask[None,:,None,None] for mask in [np.array([1.,0.]),np.array([0.,1.])]])
        vec=d[b,use];unit=norm(vec)
        J1=np.stack(deriv,-1)
        dS=(unit[...,None]*J1).sum(2)
        body=np.stack(position_d,-1)
        valid=np.repeat([i%7==2 for i in range(len(src.frames))],src.frames)
        table.append((k+sel,f[sel],g[sel],sep[b,use],dS,body,valid[k+sel]))
    k,x,g,gap,J1,body,val=map(np.concatenate,zip(*table))
    print('loaded',a.who,len(k),gap.min(),flush=True)
    data=dict(rows=k,x=x,g=g,gap=gap,J=J1,D=body,valid=val,prev=src.adjacent())
    np.savez(dst,**data)
    return data

def train(a,o):
    d=get_data(a,o)
    t=lambda v:torch.as_tensor(np.ascontiguousarray(v),dtype=torch.float32,device=DEFAULT_DEVICE)
    idx=lambda v:torch.as_tensor(np.ascontiguousarray(v),dtype=torch.long,device=DEFAULT_DEVICE)
    pick=np.flatnonzero(~d['valid'] if o.split else np.ones(len(d['rows']),bool))
    rows=d['rows'][pick]
    lut=np.full(len(d['prev']),len(rows),int);lut[rows]=np.arange(len(rows))
    nxt=idx(lut[np.argsort(d['prev'])[rows]])
    prev=idx(lut[d['prev'][rows]])
    x0=d['x'][pick];mu=x0.mean((0,1))
    x=t(x0-mu)
    limits=[o.pelvis,o.knee,o.turn]
    scale=t(d['g'][pick])[:,None]*t(limits)*t([1.,-1.])[None,:,None]
    src=t(d['gap'][pick]);J=t(d['J'][pick]);D=t(d['D'][pick])
    net=nn.Sequential(nn.Linear(x.shape[-1],o.hidden),nn.Tanh(),nn.Linear(o.hidden,o.inner),nn.Tanh(),nn.Linear(o.inner,3),nn.Tanh()).to(DEFAULT_DEVICE)
    with torch.no_grad():
        net[-2].weight.mul_(.021);net[-2].bias.zero_()
        if o.warm:
            init=read(a,o.warm)
            for mod,L in zip([z for z in net if isinstance(z,nn.Linear)],init['layers']):
                mod.bias.copy_(t(L)[:,0]);mod.weight.copy_(t(L)[:,1:])
    costs=t([o.charge,o.spin,o.spin,o.foot,o.foot]);units=t([165.,90.,90.,70.,70.])
    def compute(show=False):
        y=net(x)*scale
        pos=torch.cat([y[:,:,0].mean(1,keepdim=True),y[:,:,1],y[:,:,2]],1)
        gap=src+(J*pos[:,None,:]).sum(2)
        low=gap[:,:11].amin(1);toes=gap[:,11:].amin(1)
        error=(o.margin-low).relu()
        foot=(o.sole-toes).relu()
        impulse=error.square()/(1.+error/24.)+o.toe*foot.square()/(1.+foot/17.)
        move=(D*pos[:,None,None,None,:]).sum(-1)
        state=torch.cat([move.flatten(1),pos*units],1)
        padded=torch.cat([state,torch.zeros_like(state[:1])],0)
        back=state-padded[prev];fwd=padded[nxt]-state
        speed=(fwd.square()+back.square()).sum(1)*.5
        acc=(fwd-back).square().sum(1)
        shock=(speed/204.).square()+(acc/36.).square()
        strain=(pos*costs).square().sum(1)+o.pose*move.square().sum((1,2,3))
        loss=(impulse+strain+speed*o.speed+acc*o.acc+o.shock*shock).mean()+o.reg*sum(z.square().sum()for z in net.parameters())
        if show:
            def measure(q):return np.percentile(q.cpu().numpy(),[99.,99.9,100]).round(2).tolist()
            print('loss',round(float(loss),4),'negative leg / toe',int((low<0).sum()),int((toes<0).sum()),'peak deg',np.round(abs(pos).amax(0).cpu().numpy()*57.296,2),'step',measure(speed.sqrt()),'acc',measure(acc.sqrt()),flush=True)
        return loss
    def save():
        layers=[np.c_[m.bias.detach().cpu().numpy(),m.weight.detach().cpu().numpy()].round(8).tolist() for m in net if isinstance(m,nn.Linear)]
        out=W/'work'/o.dest;out.mkdir(exist_ok=True,parents=True)
        (out/(a.who+'-footing.json')).write_text(json.dumps(dict(quiet=o.quiet,mean=mu.round(8).tolist(),limit=limits,layers=layers),separators=(',',':')))
    def closure():
        optimizer.zero_grad(set_to_none=True);loss=compute();loss.backward();return loss
    optimizer=torch.optim.LBFGS(net.parameters(),lr=.86,max_iter=35,line_search_fn='strong_wolfe',history_size=22,tolerance_change=1.e-8)
    start=time.monotonic()
    print(a.who,len(rows),flush=True)
    with torch.no_grad():compute(True)
    for j in range(o.steps):
        optimizer.step(closure)
        print(j,round(time.monotonic()-start,1),end=' ',flush=True)
        with torch.no_grad():compute(True)
        save()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dest');p.add_argument('--data',default='axis65')
    p.add_argument('--source',default='dense35');p.add_argument('--warm');p.add_argument('--split',action='store_true')
    p.add_argument('--who',nargs='+',choices=PAIR,default=PAIR)
    for k,v in dict(pelvis=.57,knee=.28,turn=.22,charge=11.,spin=10.,foot=17.,margin=9.8,sole=3.2,pose=.0011,
        toe=1.,speed=.22,acc=1.7,shock=2.1,reg=.00049,steps=11,hidden=44,inner=23,quiet=.0021).items():
        p.add_argument('--'+k,type=type(v),default=v)
    o=p.parse_args();torch.set_num_threads(4)
    for who in o.who:
        torch.manual_seed(24142);train(Model(who,'trial52',weld=False),o)
