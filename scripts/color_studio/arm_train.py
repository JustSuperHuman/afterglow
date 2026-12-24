"""Fit an arm response to the contact normals of real deformed surface points.
Use independent motions for validation and include seam neighbours at 60 Hz.
"""
from arm_field import *
from cycle_eval import Reader
import argparse,time,torch
from torch import nn

def fit(a,o):
    reader=Reader(a,o.source)
    folder=W/'work'/o.cost
    raw=lambda k:np.load(folder/(a.who+'-'+k+'.npy'),mmap_mode='r')
    g=raw('g')
    if o.crown:g=head_clearance(raw('x'),g,o.crown)
    valid=np.repeat([i%7==3 for i in range(len(reader.frames))],reader.frames)
    focus=(np.max(g,axis=1)>.005)
    if o.split:focus&=~valid
    rows=np.flatnonzero(focus)
    idx=lambda x:torch.as_tensor(np.ascontiguousarray(x),device=DEFAULT_DEVICE,dtype=torch.long)
    t=lambda x:torch.as_tensor(np.ascontiguousarray(x),device=DEFAULT_DEVICE,dtype=torch.float32)
    get=lambda k:t(raw(k)[rows])
    rawx=raw('x')[rows]
    mean=rawx.mean((0,1),dtype='d')
    x=t(rawx-mean)
    J=get('J');K=get('K');near=get('near');L=get('L')
    def active_gaps(gaps,category):
        # Only the extra distal humerus probes need to skip the armpit.
        # The axilla and upper arm already have a calibrated chest constraint.
        if gaps.size(-1)==28:
            mask=(torch.arange(28,device=gaps.device)>=24)&(category==0)
            return gaps+mask.to(gaps.dtype)*2000.
        return gaps
    categories=get('cat')
    src=active_gaps(get('gap'),categories)
    goal=o.margin
    lim=[o.arm]*3+[o.elbow]
    gate=t(g[rows])[...,None]*t(lim)
    step=reader.adjacent();lut=np.full(len(step),len(rows),int);lut[rows]=np.arange(len(rows))
    p=idx(lut[step[rows]]);n=idx(lut[np.argsort(step)[rows]])
    net=nn.Sequential(nn.Linear(x.shape[2],o.hidden),nn.Tanh(),nn.Linear(o.hidden,o.middle),nn.Tanh(),nn.Linear(o.middle,4),nn.Tanh()).to(DEFAULT_DEVICE)
    with torch.no_grad():
        net[-2].weight.mul_(.015);net[-2].bias.zero_()
        if o.warm:
            q=read(a,o.warm)
            for j,(part,y) in enumerate(zip([node for node in net if isinstance(node,nn.Linear)],q['layers'])):
                coeff=t(y)[:,1:];b=t(y)[:,0]
                if not j:b=b+coeff@t(mean-np.asarray(q['mean']))
                height,width=coeff.shape
                if j==2:
                    rate=t(np.array(q['limit'])/lim)
                    b=b*rate;coeff=coeff*rate[:,None]
                part.weight[:height,:width].copy_(coeff);part.bias[:height].copy_(b)
                if width<part.weight.shape[1]:
                    part.weight[:height,width:]*=.026
    # Keep the elbow, wrist and palm moving smoothly even when a rotation
    # changes mainly the axial roll. Free-space motion carries a higher cost.
    anchor=t([.80,.70,.64])[None,None,:,None]
    strain=t([o.rot,o.rot,o.rot,o.flex])
    loose=1.+o.free*torch.clamp(src.amin(-1)/70.,min=0.,max=1.)
    def project(z):
        return torch.sum(L*z[:,:,None,None,:],dim=-1)
    if o.rigid:
        axis=[];axes=[];ends=[];tips=[]
        for start in range(0,len(rows),1500):
            part=reader.matrices(rows[start:start+1500])
            _,_,A,E,H,T,nu,base=controls(a,part)
            axis.append(nu)
            axes.append(base*np.array([1.,-1.])[None,:,None,None])
            points=np.stack([E,H,T],2)
            ends.append(points-A[:,:,None]);tips.append(points-E[:,:,None])
        elbowAxis,shoulderBasis,local,distal=[t(np.concatenate(w))for w in (axis,axes,ends,tips)]
        # Axis-angle exponential in displacement form, stable at zero.
        def turn(v,p):
            u=v[:,:,None,:].expand_as(p)
            c=torch.linalg.cross(u,p)
            a=(v*v).sum(2)[:,:,None,None]
            s=1.+a*(-1./6.+a*(1./120.-a/5040.))
            m=.5+a*(-1./24.+a*(1./720.-a/40320.))
            return c*s+torch.linalg.cross(u,c)*m
        def project(z):
            shoulder=torch.sum(shoulderBasis*z[:,:,None,:3],-1)
            delta=turn(elbowAxis*z[:,:,3:4],distal)
            return delta+turn(shoulder,local+delta)
    if o.alternate:
        def extra(k):return t(np.load(W/'work'/o.alternate/(a.who+'-'+k+'.npy'),mmap_mode='r')[rows])
        s2=extra('gap');J2=extra('J');K2=extra('K')
        cat2=extra('cat')
        s2=active_gaps(s2,cat2)
        gain=torch.where(cat2>=3.,max(1.,o.press),1.)
    amount=o.quiet
    if o.reference:
        guide=get('reference')
        ref=project(guide)
        protective=1.+o.hard*torch.clamp((ref[:,:,2].norm(dim=-1)-70.)/180.,0.,1.)
    if o.press:
        scale=torch.where(categories>=3.,o.press,1.)

    if o.envelope:
        # New inequalities use the actual overlap contours on the deformed
        # skin. Keep the unflagged neighbours in the motion regularizer.
        selected=[]
        for which,path in enumerate(o.envelope):
            d=np.load(W/'work'/path/(a.who+'-envelope.npz'))
            keep=lut[d['rows']]<len(rows)
            samples=d['rows'][keep]
            jac=d['J'][keep]
            gradient=np.linalg.norm(jac*g[samples,:,None],axis=(1,2))
            depth=d['depth'][keep]
            confidence=d['wt'][keep]*np.minimum(1.,(gradient/65.)**2)
            # Divide the cost over multiple points of a large overlap so
            # a single arm turn does not win at the expense of the next pose.
            repeat=np.bincount(samples)[samples]
            wt=confidence*(.42+.58/np.sqrt(repeat))
            if which:wt*=o.memory**which
            selected.append((lut[samples],jac,d['guide'][keep],depth,wt))
        r0,q0,v0,d0,f0=[np.concatenate(col,0)for col in zip(*selected)]
        walls=idx(r0);basis=t(q0);source=t(v0);dist=t(d0);health=t(f0)
        target=dist.clamp_max(o.wallcap)+o.edge
        protect=project(t(np.load(W/'work'/o.cost/(a.who+'-reference.npy'),mmap_mode='r')[rows])) if o.drift else None
        print('active boundaries',len(walls),len(np.unique(r0)),'disabled',int((f0<.04).sum()),flush=True)
    def objective(show=False):
        y=net(x)*gate
        if amount:
            s=torch.clamp((y.norm(dim=-1,keepdim=True)-.23*amount)/(amount*1.42),0.,1.)
            y=y*(s*s*(3.-2.*s))
        dy=y[:,:,None,:]
        gap=src+torch.sum(J*dy,dim=-1)+torch.sum(K*dy.flip(1),dim=-1)
        q=(goal-gap).relu()
        cost=q.square()/(1.+q/o.cap)
        if o.press:cost=cost*scale
        if o.blend:
            coll=(cost.square()+.25).mean(-1).sqrt()*1.97+cost.mean(-1)*.45
        else:coll=cost.amax(-1)+cost.mean(-1)*.94
        if o.alternate:
            # Secondary estimate at a different operating point prevents the
            # hand from doubling back through a previously active region.
            alt=s2+torch.sum(J2*dy,dim=-1)+torch.sum(K2*dy.flip(1),dim=-1)
            err=(goal-alt).relu()
            fee=gain*err.square()/(1.+err/o.cap)
            coll=coll+o.mix*((fee.square()+.25).mean(-1).sqrt()*1.97+fee.mean(-1)*.45)
        close=near[:,:,0]+torch.sum(near[:,:,1:]*y[:,:,:3],dim=-1)
        collide=close.neg().relu().square()*o.chest
        move=project(y)
        penalty=move.square().sum((2,3))*o.follow**2+(y*strain).square().sum(-1)
        state=torch.cat(((move*anchor).flatten(2),y*o.lever),2)
        padded=torch.cat((state,torch.zeros_like(state[:1])),0)
        back=state-padded[p]
        fwd=padded[n]-state
        speed=(back.square()+fwd.square()).sum(-1)*.5
        acc=(fwd-back).square().sum(-1)
        shock=(speed/250.).square()+(acc/42.).square()
        value=coll+collide+penalty*loose+speed*o.speed+acc*o.acc+shock*o.shock
        if o.impulse:
            actual=torch.cat([move,torch.zeros_like(move[:1])])
            prev=move-actual[p]
            next=actual[n]-move
            jerk=(next-prev).norm(dim=-1)
            jump=prev.norm(dim=-1)
            extra=((jerk-o.maxacc).relu().square()+.49*(jump-o.maxstep).relu().square()).sum(-1)
            value=value+o.impulse*extra
        if o.reference:
            guided=(ref-move).square().sum((2,3))*.23+((guide-y)*o.lever).square().sum(-1)*.93
            value=value+o.reference*guided*protective
        if o.envelope and o.drift:
            drift=((protect-move)*anchor).square().sum((2,3))
            value=value+drift*o.drift
        out=value.mean()+sum(k.square().sum()for k in net.parameters())*o.l2
        if o.envelope:
            off=(basis*(y[walls]-source)).sum((1,2))
            short=(target-off).relu()
            energy=short.square()/(1.+short/o.decay)
            out=out+o.wall*(energy*health).sum()/len(rows)
            if show:
                print('boundary cost',round(float((energy*health).sum()/len(rows)),3),
                      'unmet planes',int((short>o.edge).sum()),int((short>10.).sum()),end=' ',flush=True)
        if show:
            def levels(z):return np.percentile(z.detach().cpu().numpy(),[95,99.9,100]).round(1).tolist()
            print('loss',round(float(out),3),'unresolved',int((gap.amin(-1)<0).sum()),'upper',int((close<-2).sum()),'deg',levels(abs(y)*57.296),'d',levels(move[:,:,2].norm(dim=-1)),'speed',levels(torch.sqrt(speed)),'acc',levels(torch.sqrt(acc)),flush=True)
        return out
    def save():
        cfg=dict(mean=mean.round(8).tolist(),limit=lim,quiet=o.quiet,layers=[np.c_[k.bias.detach().cpu().numpy(),k.weight.detach().cpu().numpy()].round(8).tolist()for k in net if isinstance(k,nn.Linear)])
        if o.crown:cfg['release']=o.crown
        dest=W/'work'/o.dest;dest.mkdir(parents=True,exist_ok=True)
        (dest/(a.who+'-arms.json')).write_text(json.dumps(cfg,separators=(',',':')))
    opt=torch.optim.LBFGS(net.parameters(),lr=.86,max_iter=o.iters,line_search_fn='strong_wolfe',history_size=30,tolerance_change=1.e-7)
    def closure():
        opt.zero_grad(set_to_none=True)
        loss=objective()
        loss.backward()
        return loss
    print(a.who,len(rows),'active',o.split,flush=True)
    start=time.monotonic()
    with torch.no_grad():objective(True)
    for j in range(o.steps):
        opt.step(closure)
        print(j,round(time.monotonic()-start,1),end=' ',flush=True)
        with torch.no_grad():objective(True)
        save()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dest');p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    p.add_argument('--source',default='motion59');p.add_argument('--cost',default='planes60')
    p.add_argument('--alternate');p.add_argument('--rigid',action='store_true')
    p.add_argument('--crown',nargs=3,type=float)
    p.add_argument('--envelope',nargs='+')
    p.add_argument('--warm');p.add_argument('--split',action='store_true');p.add_argument('--blend',action='store_true')
    for k,v in dict(wall=.94,drift=0.,memory=.43,edge=4.25,wallcap=54.,decay=36.,maxacc=11.,maxstep=26.,impulse=0.,mix=.21,steps=14,iters=42,hidden=60,middle=32,quiet=.0025,arm=.33,elbow=.34,margin=5.5,
            hard=2.,reference=0.,press=0.,cap=45.,chest=3.7,rot=21.,flex=15.,follow=.033,free=2.5,speed=.53,acc=2.7,shock=5.4,lever=85.,l2=.00081).items():
        p.add_argument('--'+k,type=type(v),default=v)
    o=p.parse_args();torch.set_num_threads(3)
    for who in o.who:
        torch.manual_seed(88113)
        fit(Model(who,'trial52',weld=False),o)
