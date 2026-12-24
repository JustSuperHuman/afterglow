"""Fit a compact correction for leg crossings. Read and write authoring caches only.
Lower-body poses that bring feet close together are sampled in a mirrored
pelvis frame. Smoothness terms track actual displacement, not target offsets.
"""
from step_cases import *
from step_engine import Crossing,length
from arm_local import matrix
from scipy.optimize import minimize
import torch
from threadpoolctl import threadpool_limits

def metric():
    return np.repeat([.55,.66,.34,.42,.6,.22,.45,.48,.58,.51,.48,.74,.42],3)
def grid(a,o,D):
    x=D['features'].reshape(-1,39).astype(float)*metric()
    gap=D['gap'].min(1);hits=D['hits']
    prev=D['prev'];nxt=np.argsort(prev)
    v=np.maximum(0.,o.expand-gap)+np.where(hits>0,10.+np.sqrt(hits),0.)
    g=v.copy()
    for _ in range(o.trail):
        g=np.maximum(g[prev],g[nxt])*.67
        v=np.maximum(g,v)
    pick=np.flatnonzero(v>1.46)
    ids=(pick[:,None]*2+np.arange(2)).ravel()
    grade=np.repeat(v[pick],2)
    f=x[ids]
    chosen=[]
    for i in range(o.count):
        k=grade.argmax()
        if grade[k]<0.:break
        chosen.append(ids[k])
        d=cdist(f[k:k+1],f).ravel()
        grade[d<o.stride]=-1.
        grade[(d>=o.stride)&(d<o.stride*1.8)]*=.65
    feat=x[chosen]
    K=matrix(x,feat,o.radius,keep=.00024)
    active=np.flatnonzero(np.asarray(K.max(axis=1).toarray()).reshape(-1,2).max(1)>o.weak)
    for _ in range(2):active=np.union1d(active,np.union1d(prev[active],nxt[active]))
    rf=(active[:,None]*2+np.arange(2)).ravel()
    print('sites',len(ids),'centers',len(feat),'frames',len(active),'kept',int((hits[active]>0).sum()),'of',int((hits>0).sum()),flush=True)
    return active,K[rf].tocsr(),feat

def support(D):
    surf=D['Q'][:,:,17:]
    prev=D['prev'];nxt=np.argsort(prev)
    y=(surf[...,1]-D['rad'][17:]).min(2)
    rel=y-y.min(1,keepdims=True)
    # Favor the foot closer to the floor and the points least in motion.
    offset=np.maximum(0.,y-7.)+rel*.6
    vel=np.linalg.norm(surf[nxt]-surf[prev],axis=-1).min(2)
    return (1./(1.+(offset/35.)**2))/(1.+(vel/67.)**2)
def ring(active,prev):
    lut=np.full(len(prev),len(active),int)
    lut[active]=np.arange(len(active))
    return np.stack([lut[prev[active]],lut[np.argsort(prev)[active]]])
def execute(a,D,o):
    active,K,X=grid(a,o,D)
    actor=Crossing(D['B'][active],D['P'][active],D['Q'][active],o.device)
    take=actor.to
    A0=support(D)[active]
    import step_order
    target,locked,hint=step_order.cues(active,D['B'][active])
    if not o.route:hint*=0.;locked*=0.;target*=0.
    # The original capture can switch support mid-collision. Trust the
    # preceding planted sole while the other foot completes its arc.
    A0=np.maximum(A0*(1.-hint),locked)
    guide=take(target)
    hold=take(A0);hard=take(locked);request=take(hint)
    from step_plant import support as planted
    bias=take(planted(D)[active])
    # Contact relative to this clip prevents different proportions from
    # turning the take's absolute height offset into spurious foot slip.
    # Explicit lifts release the departing foot at a crossing.
    anchor=bias*(1.-request)
    plant=anchor[...,None]
    cuts=ring(active,D['prev'])
    left,right=torch.as_tensor(cuts,device=o.device).unbind(0)
    rad=take(D['rad'])
    original=actor.Q
    n=len(active)
    row=torch.arange(n,device=o.device)[:,None]
    # Use wide-phase tests only near the contact. The active probes will
    # be regenerated after the path moves.
    close=D['gap'][active].min(1)
    hits=D['hits'][active]
    focus=np.flatnonzero((hits>0)|(close<o.focus))
    src=torch.as_tensor(focus,device=o.device)
    goal=take(np.maximum(np.minimum(o.gap,close[focus]+o.bias),0.))
    curve=take(np.where(hits[focus]>0,1.,.55))
    limit=np.array([o.side,o.high,o.front,o.twist,o.toe])
    bounds=take(limit)
    scale=take([1.,1.,1.,o.pole,o.shoe])
    pad=take(np.zeros((1,2,16)))
    fix=np.asarray(K.power(2).sum(0)).ravel()
    pre=1./np.sqrt(fix+.28)[:,None]
    KT=K.T.tocsr()
    def pick_pairs(q,qty=18):
        s=q[src]
        d=torch.cdist(s[:,0],s[:,1])-rad[None,:,None]-rad[None,None,:]
        i=torch.topk(d.flatten(1),k=qty,largest=False).indices
        return (src[:,None],i//len(rad),i%len(rad))
    def travel(q,y,k,f):
        a1=k-actor.k;b=f-actor.f
        c=q[:,:,23]-original[:,:,23];e=q[:,:,18]-original[:,:,18]
        h=torch.cat([a1,b,c*.64,e*.56,y[:,:,3:]*scale[3:],y[:,:,:2]*.13],-1)
        return h
    from step_pressure import Pressure
    constraints=Pressure(a,active,actor,o)if o.envelope else None
    def path(z):
        coords,rot=actor.move(z)
        q=actor.cloud(coords,rot)
        k,f=coords[1:]
        mov=travel(q,z,k,f)
        arm=torch.cat([mov,pad],0)
        prev=arm[left];nxt=arm[right]
        d=(mov-prev);acc=2.*mov-prev-nxt
        price=o.cost*(mov*mov).sum()+o.speed*(d*d).sum()+o.acc*(acc*acc).sum()
        # Turning over the planted ankle should remain much cheaper than
        # sliding the foot. Yaw is still visible in heel and toe tracking.
        price+=o.support*(hold[...,None]*mov[:,:,3:6].square()).sum()
        price+=o.floor*(hold*hold*mov[:,:,4].square()).sum()
        if constraints:price+=constraints.loss(coords,rot)
        price+=o.orient*(hard[...,None]*mov[:,:,6:12].square()).sum()
        price+=o.route*(request[...,None]*(mov[:,:,3:6]-guide).square()).sum()
        price+=o.pin*(hard[...,None]*mov[:,:,3:6].square()).sum()
        price+=o.drift*(hold[...,None]*d[:,:,3:12].square()).sum()
        if o.plant:
            block=mov[:,:,3:12]
            follow=d[:,:,3:12]
            price+=o.plant*((plant*block).square().sum()+
                              8.*(plant*follow.square()).sum()+
                              2.*(plant*acc[:,:,3:12].square()).sum())
        return q,mov,acc,price
    def tagged(q):
        i,j,k=keys
        return length(q[i,0,j]-q[i,1,k])-(rad[j]+rad[k])
    def value(z):
        y=z.reshape(-1,5)*pre
        u=take((K@y).reshape(n,2,5)).requires_grad_(True)
        q,mov,acc,loss=path(u.tanh()*bounds)
        residual=(goal[:,None]-tagged(q)).relu()
        price=o.stiffness*(curve[:,None]*residual.square()).sum()
        cost=loss+price+o.negative*(u[:,:,1].neg().relu()**2).sum()
        cost.backward()
        grad=KT@u.grad.detach().cpu().numpy().reshape(-1,5)
        reg=o.ridge*np.sum(y*y)
        return (float(cost.item())+reg)*.5,((.5*grad+o.ridge*y)*pre).ravel()
    def evaluate(z):
        y=z.reshape(-1,5)*pre
        raw=(K@y).reshape(n,2,5)
        action=np.tanh(raw)*limit
        q,track,acc,basic=path(take(action))
        low=length(q[src,0,:,None,:]-q[src,1,None,:,:])-rad[:,None]-rad[None]
        worst=low.amin((1,2)).cpu().numpy()
        def peak(m):return np.round(m.abs().amax((0,1)).cpu().numpy(),1).tolist()
        knee=length(track[:,:,:3]).cpu().numpy()
        foot=length(track[:,:,3:6]).cpu().numpy()
        print('remaining',int((worst<0.).sum()),'under -10',int((worst<-10.).sum()),'worst',np.min(worst).round(2),
            'frames',active[focus[worst.argsort()[:6]]],flush=True)
        print('peak mm, knee ankle supported',round(knee.max(),2),round(foot.max(),2),round((foot*A0).max(),2),
            'acc',peak(acc[:,:,:6]),'action',np.round(np.max(abs(action),axis=(0,1)),2),flush=True)
        return q,track,action,worst
    z=np.zeros(K.shape[1]*5)
    if o.route:z=(step_order.start(K,actor,target,hint,A0,limit)/pre).ravel()
    if o.restore:
        state=read(a,o.restore)['cross']
        table=np.asarray(state['table'])
        assert table.shape[0]==len(X)and np.max(abs(table[:,6:]-X))<.0001,'centers changed'
        z=(table[:,:5]/pre).ravel()
    q,*_=evaluate(z)
    now=time.monotonic()
    for run in range(o.steps):
        keys=pick_pairs(q,o.probes)
        result=minimize(value,z,jac=True,method='L-BFGS-B',options={'maxiter':o.iters,'maxcor':13,'ftol':1.e-10,'gtol':1.e-6})
        z=result.x
        print(run,'loss',round(result.fun,2),result.nit,round(time.monotonic()-now,2),'s',flush=True)
        q,track,action,worst=evaluate(z)
        if result.success and run>=1:break
    y=z.reshape(-1,5)*pre
    assert np.isfinite(y).all()
    model=read(a,o.base)
    model['cross']=dict(limit=limit.tolist(),metric=metric().tolist(),
        table=np.column_stack([y,np.full(len(y),o.radius),X]).tolist())
    folder=W/'work'/o.dest
    target=folder/(a.who+'-footing.json')
    assert not target.exists()
    folder.mkdir(parents=True,exist_ok=True)
    r=Reader(a,o.source)
    ids=np.unique(np.r_[np.arange(0,n,37),np.flatnonzero(hits)])
    m=r.matrices(active[ids])
    predicted=place(a,m,action[ids])
    G,S,_=fitted(a)
    ref=guide_field(a,predicted,G,S)[0]
    err=float(abs(ref-q[ids].cpu().numpy()).max())
    print('engine vs rig mm',err,flush=True)
    assert err<.005
    target.write_text(json.dumps(model,allow_nan=False,separators=(',',':')))
    np.savez(folder/(a.who+'-step.npz'),rows=active,action=action,pressure=hold.cpu().numpy(),shift=track.cpu().numpy(),risk=active[focus],worst=worst)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest')
    p.add_argument('--who',nargs='+',default=PAIR,choices=PAIR)
    p.add_argument('--source',default='march128')
    p.add_argument('--data',default='step134')
    p.add_argument('--base',default='footing66')
    p.add_argument('--device',default='cpu')
    for k,v in dict(route=0.,pin=.67,plant=0.,count=930,stride=.111,radius=.346,trail=4,expand=3.5,weak=.0075,gap=4.8,bias=8.,focus=61.,
            probes=19,side=101.,high=96.,front=148.,twist=.48,toe=.24,pole=98.,shoe=74.,cost=.0039,
            speed=.097,acc=.69,support=.032,floor=.42,drift=.38,stiffness=1.17,ridge=21.,
            negative=20.,iters=116,steps=3,threads=2).items():
        p.add_argument('--'+k.replace('_','-'),type=type(v),default=v)
    import step_pressure
    step_pressure.options(p)
    o=p.parse_args()
    torch.set_num_threads(o.threads)
    for who in o.who:
        a=Model(who,'trial52',weld=False)
        data=dict(np.load(W/'work'/o.data/(who+'-footwork.npz')))
        with threadpool_limits(limits=1,user_api='blas'):execute(a,data,o)
