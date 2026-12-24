"""Calibrate a small moving set of ellipsoids against the actual skin.
The output is an analytic upper arm clearance proxy, independent of clips.
"""
from studio import *
import argparse,torch
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

def dataset(who,tag,seed):
    data=[]
    for side,s in zip(SIDES,[1,-1]):
        v=dict(np.load(W/'metrics'/f'{who}-{tag}-{side}-sleeve-{seed}.npz'))
        data.append(dict(v,sign=np.full(len(v['A']),s)))
    return {k:np.concatenate([d[k] for d in data])for k in data[0]}

def fit(who,tag,seed,dest,limit,train):
    a=dataset(who,tag,seed)
    n=len(a['gap'])
    inds=np.arange(n)
    # Keep an entire group of clips and one in five synthetic poses separate.
    h=((a['rows']>=4185)&(a['rows']<4991))|((a['rows']<0)&(a['rows']%5==0))
    show=(a['rows']>=720)&(a['rows']<2538)
    print(who,n,'unseen',h.sum(),'reach',np.count_nonzero(a['hits']>0), 'negative',np.count_nonzero(a['gap']<0),flush=True)
    scale=.92 if who=='ms-color'else 1.
    # shaft station, muscle offsets, trunk centre, radius, vertical and
    # front/back anisotropy. Use several centres to cover both the axilla
    # and the ribcage without an abrupt direction change.
    P=np.array([[59,0,0, 76,-138,36,148,.90,1.15],
        [90,0,0, 75,-141,33,150,.88,1.15],
        [123,0,0, 73,-141,-17,153,.88,1.23],
        [153,0,0, 64,-170,25,152,.69,1.14],
        [191,0,0, 64,-180,0,150,.67,1.15],
        [230,0,0, 47,-192,23,154,.64,1.1],
        [271,0,0, 46,-196,15,151,.59,1.11]],float)
    P[:,6]*=scale
    S=np.array([18.,12.,13.,53.,45.,35.,49.,.32,.30])
    z=lambda v:torch.as_tensor(v,dtype=torch.float64)
    prior=z(P);unit=z(S)
    points=z(np.stack([a[k]for k in ('D','Y','Z')],axis=2))
    loc=z(a['A'])[:,None,:]
    raw=a['gap']
    raw=np.where((a['hits']>0)&(raw>-.001),-1.,raw)
    truth=z(np.clip(raw,-65.,54.))
    weight=1./(1.+(raw/34.)**2)
    weight*=np.where((a['rows']>=0),1.5,1.)
    weight[show]*=1.5
    weight[h&~np.full(len(h),train)]=0.
    dt=z(weight/weight.sum())
    def costs(x,detail=False):
        u=z(x.reshape(P.shape)).requires_grad_()
        v=prior+u*unit
        off=points@v[:,:3].T
        q=loc+off.transpose(1,2)-v[:,3:6]
        r=torch.cat([torch.ones_like(v[:,6:7]),v[:,7:]],1)
        g=(q*r).norm(dim=-1)-v[:,6]
        gap=-4.7*torch.logsumexp(-g/4.7,1)
        if detail:return gap.detach().numpy()
        d=gap-truth
        d=torch.where(truth>=53.,torch.minimum(d,torch.zeros_like(d)),d)
        d=torch.where(truth<=-64.,torch.maximum(d,torch.zeros_like(d)),d)
        term=2*9.*(torch.sqrt(81.+d**2)-9.)
        loss=(dt*term).sum()+.12*(u*u).sum()
        loss.backward()
        return loss.item(),u.grad.numpy().ravel()
    lo=np.maximum(P-2.0*S,np.array([43,-19,-19,-17,-277,-80,80,.36,.66]))
    hi=np.minimum(P+2.0*S,np.array([297,19,19,148,-54,89,216,1.65,1.82]))
    lim=list(zip(((lo-P)/S).ravel(),((hi-P)/S).ravel()))
    with threadpool_limits(limits=1,user_api='blas'):
        res=minimize(costs,np.zeros(P.size),method='L-BFGS-B',jac=True,bounds=lim,options={'maxiter':limit,'ftol':1.e-9})
    proxy=costs(res.x,True)
    print('iterations',res.nit,'energy',round(res.fun,3))
    for name,sel in [('training',~h),('held',h),('captured',a['rows']>=0),('exercise',show)]:
        v=sel&(raw<30.)&(raw>-42.)
        if np.any(v):
            d=proxy[v]-raw[v]
            print(name,'error range',np.round(np.percentile(d,[5,25,50,75,95]),1),
             'misses',np.sum(sel&(proxy>1)&(raw<-1.)),'of',np.sum(sel&(raw<-1.)),
             'false',np.sum(sel&(proxy<-1)&(raw>2.)),'of',np.sum(sel&(raw>2.)),flush=True)
    print('workout worst',np.round(np.percentile(proxy[show],[0,1,5,50]),1))
    param=P+res.x.reshape(P.shape)*S
    base=W/'work'/dest
    base.mkdir(exist_ok=True,parents=True)
    (base/f'{who}-envelope.json').write_text(json.dumps(dict(rows=param.round(6).tolist(),smooth=4.7),indent=1))
    np.savez(base/f'{who}-fit.npz',proxy=proxy,truth=raw,hold=h,**a)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('dest')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--seed',type=int,default=5401)
    p.add_argument('--limit',type=int,default=155)
    p.add_argument('--all',action='store_true')
    opt=p.parse_args()
    torch.set_num_threads(3)
    for who in ([opt.who] if opt.who else PAIR):fit(who,opt.tag,opt.seed,opt.dest,opt.limit,opt.all)

