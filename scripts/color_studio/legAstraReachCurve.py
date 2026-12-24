"""Find a compact thigh-direction map subject to continuity of the leg trajectory."""
from legAstraReachEnvelope import *


def main_gate(F,settings):
    low,wide,fold,span=settings
    return F[:,0]*smooth((F[:,3]-.16)/.23)*smooth((F[:,2]-low)/wide)*smooth((F[:,7]-fold)/span)


def lateral(F,who,rule):
    if 'lateralPose'not in rule or who!='ms-color':return np.zeros(len(F))
    spec=rule['lateralPose']
    y=F[:,spec['terms']]-spec['center']
    power=((y*spec['metric'])**2).sum(1)
    return F[:,0]*spec['gain']*basis(power)


def evaluate_rule(F,who,rule):
    pos=F[:,rule['terms']]
    delta=(pos[:,None]-rule['center'])*rule['metric']
    hit=basis((delta**2).sum(2))
    phi=main_gate(F,rule['airGate'])*(hit@rule[who])
    if rule.get('deadband'):
        low,pad=rule['deadband']
        t=np.maximum(0.,phi-low)
        phi=t*t/(t+pad)
    return phi+lateral(F,who,rule)


def pack(records,terms,gate,opt):
    groups=[]
    for who,side,F,T,d in records:
        z=np.load(base/'legAstraReachMotion'/who/f'legAstraReach{side}.npz')
        rows=z['rows']
        m=F[rows]
        g=main_gate(m,gate)
        rows0=np.flatnonzero(g>0.)
        ids=np.unique((rows0[:,None]+np.arange(-3,4)).clip(0,len(rows)-1))
        rr=rows[ids]
        good=np.isin(rr,rows[z['valid'].nonzero()[0]+1])
        good[:1]=False;good[-1:]=False
        good[1:]&=np.diff(rr)==1;good[:-1]&=np.diff(rr)==1
        focus=(T[rr]>0.)&(m[ids,2]>.38)
        if opt.soft:focus&=d['span'][rr]>280.
        groups.append([m[ids][:,terms],g[ids],T[rr],focus,np.full(len(ids),int(who=='ms-color')),
                      good,z['P'][ids],z['Q'][ids],z['S'][ids]])
    return [np.concatenate(items)for items in zip(*groups)]


def optimize(records,init,opt):
    terms=init['terms']
    settings=opt.gate
    X,G,T,L,actor,good,P,Q,S=pack(records,terms,settings,opt)
    i=np.flatnonzero(good)
    lo=i-1;hi=i+1
    center=np.array(init['center'])
    scale=np.array(init['metric'])
    weights=np.array([init[who]for who in actors])
    M,D=center.shape
    baseaccel=P[lo]-2*P[i]+P[hi]
    before=np.linalg.norm(baseaccel,axis=2)
    threshold=np.maximum(before*1.025,np.asarray([25.,32.,38.]))
    joint=np.asarray([1.,.42,.24])
    upper=np.asarray([48.,110.,128.])
    cap=np.maximum(before,upper)
    goal=T+opt.margin
    sample=np.where(T>0.,.86,1.45)*opt.reserve
    def unpack(x):
        c=center+x[:M*D].reshape(M,D)/scale
        metric=scale*np.exp(x[M*D:M*D+D])
        gain=x[-2*M:].reshape(2,M)*20.
        return c,metric,gain
    def objective(x,verbose=False):
        ctr,metric,gain=unpack(x)
        delta=X[:,None]-ctr
        d2=(delta*metric)**2
        v=d2.sum(-1)
        t=basis(v)
        a=G*(t*gain[actor]).sum(1)
        rad=np.deg2rad(a)[:,None,None]
        sn=np.sin(rad);cs=np.cos(rad)
        shift=sn*Q+(1.-cs)*S
        accel=baseaccel+shift[lo]-2.*shift[i]+shift[hi]
        change=np.linalg.norm(accel,axis=2)
        impaired=np.maximum(change-threshold,0.)
        surge=np.maximum(change-cap,0.)
        phi=a[lo]-2*a[i]+a[hi]
        vel=a[i]-a[lo]
        gap=np.minimum(a-goal,0.)*L
        high=np.maximum(a-opt.bound,0.)
        h1=opt.smoothness**2
        h2=opt.penalty**2
        squared=lambda x:np.einsum('i,i->',x.ravel(),x.ravel())
        ch=(change*.31)**2+impaired**2+6.*surge**2
        effort=np.sum(ch*joint)
        e=effort*h1+squared(gap)*h2+400.*squared(high)+squared(sample*a)
        e+=squared(vel*1.4*opt.pace)+squared(phi*1.8*opt.pace)
        center_shift=x[:M*D]
        metric_shift=x[M*D:M*D+D]
        e+=squared(center_shift*27.)+squared(metric_shift*17.)+squared((gain[0]-gain[1])*1.8)
        if verbose:
            print('fit',terms,'cost',round(float(e)),'coverage',int((a>1.e-5).sum()),'meaningful',int((a>1.).sum()),
                  'peak',a.max().round(2),'gap',(a[L]-T[L]).min().round(2),
                  'short',int((a[L]<T[L]).sum()),'step',abs(vel).max().round(2),'impulse',abs(phi).max().round(2),
                  'accel',change.max(0).round(1),'extra',impaired.max(0).round(1),flush=True)
        grad=sample**2*a+gap*h2+400.*high
        grad[lo]+=(1.8**2*phi-1.4**2*vel)*opt.pace**2
        grad[i]+=(1.4**2*vel-2.*1.8**2*phi)*opt.pace**2
        grad[hi]+=1.8**2*phi*opt.pace**2
        vect=(.31**2*change+impaired+6.*surge)/change.clip(.001)
        temp=h1*(vect*joint)[:,:,None]*accel
        ds=np.zeros_like(shift)
        ds[lo]+=temp;ds[i]-=2.*temp;ds[hi]+=temp
        grad+=np.deg2rad(np.einsum('ijk,ijk->i',ds,cs*Q+sn*S))
        gb=np.vstack([((grad*G*(actor==j))[:,None]*t).sum(0)for j in range(2)])
        gb[0]+=(gain[0]-gain[1])*1.8**2;gb[1]-=(gain[0]-gain[1])*1.8**2
        dv=-12.*v*np.maximum(0.,1.-v)**2*gain[actor]*(G*grad)[:,None]
        gc=(-2.*np.einsum('nk,nkd->kd',dv,delta)*metric**2/scale).ravel()+center_shift*27.**2
        gm=2.*np.einsum('nk,nkd->d',dv,d2)+metric_shift*17.**2
        return e,2.*np.r_[gc,gm,gb.ravel()*20.]
    x0=np.r_[np.zeros(M*D+D),weights.ravel()*.05]
    limits=[(-.52,.52)]*(M*D)+[(-.63,.6)]*D+[(0.,1.5)]*(M*2)
    res=minimize(objective,x0,jac=True,method='L-BFGS-B',bounds=limits,
                 options={'maxiter':opt.iters,'maxcor':20,'ftol':2.e-10})
    objective(res.x,True)
    ctr,metric,gain=unpack(res.x)
    return dict(terms=terms,center=ctr.round(6).tolist(),metric=metric.round(6).tolist(),airGate=settings,
                **{w:gain[j].round(5).tolist()for j,w in enumerate(actors)})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='Curve')
    p.add_argument('--gate',type=float,default=[.07,.41,57.,24.],nargs=4)
    p.add_argument('--margin',type=float,default=.7)
    p.add_argument('--bound',type=float,default=24.8)
    p.add_argument('--soft',action='store_true')
    p.add_argument('--penalty',type=float,default=77.)
    p.add_argument('--smoothness',type=float,default=2.)
    p.add_argument('--reserve',type=float,default=1.)
    p.add_argument('--pace',type=float,default=1.)
    p.add_argument('--iters',type=int,default=320)
    p.add_argument('--start',type=int,nargs='+',default=[1,5,8,11,15,17,20])
    opt=p.parse_args()
    src=json.loads((base/'legAstraReachKernel'/'legAstraReachRules.json').read_text())
    records=list(data())
    results=[]
    dst=base/('legAstraReach'+opt.out)
    dst.mkdir(exist_ok=True)
    for n in opt.start:
        rule=optimize(records,src[n],opt)
        results.append(rule)
        (dst/'legAstraReachRules.json').write_text(json.dumps(results,indent=2))
