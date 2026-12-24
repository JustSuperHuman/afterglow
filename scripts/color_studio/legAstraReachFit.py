"""Small analytic pressure function with compact support in pose space."""
import numpy as np
from pathlib import Path
from scipy.optimize import least_squares
import argparse,json

base=Path(__file__).resolve().parents[2]/'artifacts'/'color-refine'
parts=['Right','Left']
actors=['mr-color','ms-color']


def data(tag='Measure'):
    for who in actors:
        for side in parts:
            src=base/('legAstraReach'+tag)/who/f'legAstraReach{side}.npz'
            with np.load(src)as raw:d=dict(raw)
            F=d['F'].astype(float)
            target=np.zeros(len(F))
            target[d['rows']]=d['minimum'][:,0,0]
            yield who,side,F,target,d


def smooth(x):
    y=np.clip(x,0.,1.)
    return y*y*(3.-2.*y)


def plus(q,k):
    return np.where(q<-k,0.,np.where(q>=k,q,(q+k)**2/(4*k)))


def active(F):
    return (F[:,0]*smooth((F[:,2]-.24)/.21)*smooth((F[:,3]-.18)/.23)*
            smooth((.84-abs(F[:,1]))/.17)*smooth((F[:,7]-42.)/32.))


def signal(F,who,idx):
    x=F[:,idx].copy()
    if 7 in idx:x[:,list(idx).index(7)]/=140.
    return np.column_stack([np.ones(len(F)),np.full(len(F),float(who=='ms-color')),x])


def turn(g,p,b,cap,soft):
    val=plus(p@b,soft)
    return np.maximum(0.,g*(cap-plus(cap-val,4.)))


def fit(records,idx,opt):
    terms=[];activeN=[]
    for who,side,F,target,d in records:
        g=active(F)
        rows=np.flatnonzero(g>0.)
        sel=np.unique((rows[:,None]+np.arange(-2,3)).clip(0,len(F)-1))
        T=target[sel]
        # Very localized waist incidents have a different cause.
        focus=(T>0.)&(F[sel,7]>71.)&(F[sel,2]>.39)
        terms.append((F[sel],g[sel],T,signal(F[sel],who,idx),focus))
        activeN.append(len(rows))
    X,g,T,P,focus=[np.concatenate(z)for z in zip(*terms)]
    important=T+.50
    # A margin that opposes the collision without changing the trajectory
    # at pose onset. Attenuate changes across neighboring 60 Hz frames.
    def residual(b):
        phi=turn(g,P,b,opt.cap,opt.soft)
        r=phi[focus]-important[focus]
        return np.r_[phi*.83,np.diff(phi)*opt.velocity,np.diff(phi,n=2)*opt.acceleration,
                     np.minimum(r,0.)*opt.penalty,.04*b]
    initial=np.zeros(P.shape[1])
    initial[0]=-37.
    initial[1]=3.
    initial[idx.index(2)+2]=68.
    result=least_squares(residual,initial,max_nfev=65)
    b=np.round(result.x,1)
    phi=turn(g,P,b,opt.cap,opt.soft)
    gap=phi[focus]-T[focus]
    print('fit',idx,'coef',b,'active',int((phi>.01).sum()),'n>1',int((phi>1.).sum()),
          'total',round(float(phi.sum()),2),'peak',round(float(phi.max()),2),
          'step',round(float(abs(np.diff(phi)).max()),2),'accel',round(float(abs(np.diff(phi,2)).max()),2),
          'short',int((gap<0.).sum()),'under',round(float(gap.min()),2),flush=True)
    return dict(terms=idx,coef=b.tolist(),soft=opt.soft,cap=opt.cap)


def profile(F,who,rule):
    return turn(active(F),signal(F,who,rule['terms']),rule['coef'],rule['cap'],rule['soft'])


def report(data,rule):
    for who,side,F,T,d in data:
        phi=profile(F,who,rule)
        show=np.flatnonzero((T>0)|(phi>.7))
        print(who,side,'active',np.count_nonzero(phi>.01),'above1',np.count_nonzero(phi>1.),
              'omega',abs(np.diff(phi)).max().round(2),'acceleration',abs(np.diff(phi,n=2)).max().round(2))
        for ii in np.split(show,np.flatnonzero(np.diff(show)>2)+1):
            if not len(ii):continue
            gap=phi[ii]-T[ii]
            print(ii[0],ii[-1],'peak',phi[ii].max().round(1),'need',T[ii].max().round(1),
                  'short',min(0.,gap.min()).round(2)if gap.min()<0 else 0.,
                  'step',abs(np.diff(phi[np.arange(ii[0]-1,ii[-1]+2)])).max().round(1))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cap',type=float,default=25.5)
    p.add_argument('--soft',type=float,default=10.)
    p.add_argument('--penalty',type=float,default=35.)
    p.add_argument('--velocity',type=float,default=2.)
    p.add_argument('--acceleration',type=float,default=4.)
    p.add_argument('--out',default='Fit')
    p.add_argument('--detail',type=int,default=4)
    opt=p.parse_args()
    records=list(data())
    candidates=[[1,2,14],[1,2,14,22],[1,2,14,22,9],[1,2,14,22,9,7],
                [1,2,14,22,9,7,15,19],[1,2,14,22,9,7,15,19,16,4,5,8],
                [1,2,22,9,7,15],[1,2,14,22,7,15],[1,2,14,22,7,15,4]]
    results=[fit(records,idx,opt)for idx in candidates]
    folder=base/('legAstraReach'+opt.out)
    folder.mkdir(exist_ok=True)
    (folder/'legAstraReachRules.json').write_text(json.dumps(results,indent=2))
    if opt.detail>=0:report(records,results[opt.detail])
