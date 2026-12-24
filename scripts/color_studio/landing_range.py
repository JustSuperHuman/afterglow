"""Fit the hand at rest against the leg, respecting upper-arm contact."""
from arm_landing import *
from scipy.stats import qmc
from types import SimpleNamespace
from threadpoolctl import threadpool_limits
from time import monotonic

def solve(a,source,o,candidates):
    q=[Gap(a,s) for s in SIDES]
    u=[Lower(a,s) for s in SIDES]
    n=len(candidates)
    h=[k.hip for k in u]
    zero=np.zeros((2,n))
    male=a.who==PAIR[0]
    upper=zero+(8. if male else 2.5)
    lower=zero+(5.5 if male else 9.)
    src=np.repeat(source[:1],n,axis=0)
    U=np.full_like(upper,2.55)
    V=np.full_like(upper,7.8)
    start=monotonic()
    for k in range(8):
        M,C=hanging(a,src,upper,lower,zero,zero,o)
        top=[query.read(M,C,3 if k<4 else 1) for query in q]
        # Sample actual geometry down to the fingertips, including the nails.
        base=[item.read(M,C,4 if k<4 else 1) for item in u]
        d=np.stack([s.min(1)for s in top])
        stride=4 if k<4 else 1
        palm=np.stack([s[:,b.hand[::stride]].min(1)for s,b in zip(base,u)])
        low=np.stack([s[:,~b.hand[::stride]].min(1)for s,b in zip(base,u)])
        print(k,'median error',np.round([np.median(abs(d-1.1)),np.median(abs(palm-1.44))],3),'elapsed',round(monotonic()-start,1),flush=True)
        if k==7:break
        if k:
            mask=abs(lastu)>.03
            U[mask]=np.clip((d-lastd)[mask]/lastu[mask],.91,6.)
            mask=abs(lastv)>.18
            V[mask]=np.clip(((palm-lastpalm)-5.6*lastu)[mask]/lastv[mask],4.1,9.8)
        lastu=np.clip((1.08-d)/U,-2.1,2.1)
        lastv=np.clip(((1.42-palm)-lastu*5.6)/V,-3.7,3.7)
        lastpalm,lastd=palm,d
        upper+=lastu
        lower+=lastv
    fingers=[]; area=[];biceps=[]
    for j,(r,v) in enumerate(zip(h,top)):
        L=r.geometry(M,C);hand=r.geometry(M,C,True)
        X=r.measure(L,hand)[...,0]
        fingers.append(np.stack([X[:,g].min(1)for g in r.grps],1))
        area.append((v<4.).sum(1))
        h1=q[j].level
        biceps.append(np.stack([v[:,(h1<hi)&(h1>lo)].min(1)for lo,hi in [(.16,.3),(.3,.62),(.62,.91),(.91,1.35)]],1))
    return dict(options=candidates,upper=upper,lower=lower,arm=d,base=low,hand=palm,fingers=np.stack(fingers),areas=np.stack(area),humerus=np.stack(biceps))

def report(data,show=5):
    f=data['fingers'];x=data['options']
    b=data['humerus'];u=data['areas'];g=data['base']
    # Rank by the ability to support a relaxed wrist with a near surface
    # along both upper arms. Do not pull the thumb or all fingertips in.
    print('front/across, lean, bend, roll, wrist, stagger, twist. U F; arm, forearm, fingertip; distances by region')
    p=np.maximum(0.,.98-data['arm'])+np.maximum(0.,.97-data['hand'])
    bad=70.*np.maximum(0.,1.12-g)+np.minimum(abs(data['arm']-1.08),10.)*4.6+p*52.
    weights=(f[:,:,:4].clip(max=31.)*.19).sum(2)+np.minimum(40,f[:,:,5])*.21
    weights+=.061*np.maximum(3.-g,0.)+.19*np.maximum(g-22.,0.)
    weights+=.032*np.maximum(85.-u,0.)+.37*np.minimum(30.,b[:,:,1:3].min(2))+.24*np.maximum(b[:,:,0]-4.,0.)
    total=(weights+bad).sum(0)
    for y in [0,*np.argsort(total)[:show]]:
        print(y,round(total[y],1),np.round(x[y],2),flush=True)
        for j in (0,1):
            print(j,'UF',np.round([data[k][j,y]for k in ('upper','lower')],2),'arm + forearm',b[j,y].round(1),round(g[j,y],1),'digits',f[j,y].round(1),'area',u[j,y])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who',choices=PAIR);p.add_argument('tag');p.add_argument('dest')
    p.add_argument('--power',type=int,default=6)
    p.add_argument('--read',action='store_true')
    o=p.parse_args()
    dst=W/'metrics'/f'{o.who}-{o.dest}-handangles.npz'
    if o.read:
        report(np.load(dst),8)
    else:
        torch.set_num_threads(4);set_num_threads(7)
        a=ready(o.who,o.tag)
        male=o.who==PAIR[0]
        file=W/'perform'/('formMr7' if male else 'stage120')/o.who/('curl.npz' if male else 'wide.npz')
        source=np.load(file)['mat']
        sobol=qmc.Sobol(7,scramble=True,seed=2051)
        base=np.array([-28.,-1.,11.25,-9.,.2,0.,-6.] if male else [-4.6,2.3,8.8,-5.5,-.4,0.,-9.])
        span=np.array([[-34.,-19.],[-4.,1.],[8.,13.5],[-3.,13.],[2.,10.],[.36,1.25],[-12.,-3.]] if male else
                [[-15.,7.],[-1.5,6.],[7.,12.],[-4.,14.],[-2.,6.],[.39,1.18],[-16.,-4.]])
        scan=np.vstack([base,qmc.scale(sobol.random_base2(o.power),span[:,0],span[:,1])])
        prm=SimpleNamespace(**dict(zip(['across','pitch','bend','roll','unload','ease','twist'],scan.T)),sway=-1.,deviation=-1. if male else 1.25,wrist=0.,level=-22. if male else -17.8,sweep=44. if male else 40.,swing=8. if male else 10.)
        with threadpool_limits(limits=1,user_api='blas'):
            results=solve(a,source,prm,scan)
        np.savez(dst,**results)
        report(results)

