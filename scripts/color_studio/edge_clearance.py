"""Smooth calibration residual for the geometric shoulder contacts.

Only a bounded offset to the collision envelope is learned. Five body-space
vectors are sufficient and the result stays invariant to dance direction,
world position, scene scale and camera.
"""
from humerus_fit import *
from shoulder_path import envelope

def samples(who,tag,seeds):
    banks=[dataset(who,tag,s)for s in seeds]
    return {k:np.concatenate([v[k] for v in banks]) for k in banks[0]}

def features(a):
    return np.column_stack(((a['A']-[181.,0.,0.])/65.,a['D'],a['Y']*.82,a['Z']*.82,a['sign']*.22))

def fit_one(who,opt):
    a=samples(who,opt.tag,opt.seeds)
    ids=a['rows']
    count=a['hits']
    # Closest point signs at a cut are not reliable deep inside an open
    # patch. Estimate a conservative depth from the extent of the contact
    # curve, only when the surface test disagrees by a large factor.
    estimate=.18+.006*count+.00031*count**2
    measured=np.clip(-a['gap'],0.,150.)
    good=(measured>estimate*.3)&(measured<estimate*1.95+1.25)
    depth=np.where(good,measured*.76+estimate*.24,estimate)
    target=np.where(count>0,-np.minimum(depth,85.),np.maximum(a['gap']-.34,.02))
    held=((ids>=4185)&(ids<4991))|((ids<0)&(ids%5==0))
    show=(ids>=720)&(ids<2538)
    init=json.loads((W/'work'/opt.src/f'{who}-envelope.json').read_text())
    base=envelope(a,np.array(init['rows']),init['smooth'])[0]
    n=opt.hidden
    X=features(a)
    # Learn near contact only. At large separations the capsule model alone
    # should dominate the motion, preserving the original range exactly.
    importance=np.where(ids>=0,1.52,1.)
    importance[show]=3.7
    importance*=1./(1.+(target/12.)**2+(base/26.)**2)
    importance[(target>25.)&(base>20.)]*=.06
    if not opt.all:importance[held]=0.
    importance/=importance.sum()
    y=np.clip(target,-65.,40.)
    X=np.column_stack((X,np.ones(len(X))))
    D=X.shape[1]
    generator=np.random.default_rng(9177)
    coeff=generator.standard_normal((n,D+1))*.33
    coeff[:,0]*=2.
    size=opt.bound
    # Smooth bounded tanh residual. Gradient penalty limits the sensitivity
    # to a small change in torso position or axial twist.
    T=lambda x:torch.as_tensor(x,dtype=torch.float64)
    U=T(X);V=T(base);truth=T(y);wt=T(importance)
    near=T(np.where(count>0,-1.,1.))
    def cost(flat,report=False):
        p=T(flat.reshape(n,D+1)).requires_grad_()
        z=torch.tanh(U@p[:,1:].T)
        g=torch.tanh((z@p[:,0])/size)
        result=V+g*size
        if report:return result.detach().numpy()
        residual=result-truth
        delta=2.*3.1*(torch.sqrt(3.1**2+residual.square())-3.1)
        # Favor the correct side of the boundary for light contact.
        miss=torch.relu(.48-result*near)
        error=delta+3.7*(torch.sqrt(miss.square()+.74)-.74**.5)
        local=(1.-g.square())[:,None]*((1.-z.square())*p[:,0]@p[:,1:-1])
        grad=local/T(np.array([65.]*3+[124.]*3+[71.]*6+[28.]))
        loss=(wt*(error+2.1*grad.square().sum(1))).sum()
        loss+=opt.ridge*p.square().sum()
        loss.backward()
        return loss.item(),p.grad.numpy().ravel()
    with threadpool_limits(limits=1,user_api='blas'):
        result=minimize(cost,coeff.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':opt.steps,'maxcor':16,'ftol':2.e-9})
    gap=cost(result.x,True)
    new=result.x.reshape(coeff.shape)
    print(who,'samples',len(y),'steps',result.nit,'energy',round(result.fun,3),flush=True)
    for key,sel in [('fit',~held),('held',held),('captured',ids>=0),('film',show)]:
        ok=sel&(abs(target)<20.)&(abs(base)<30.)
        inside=sel&(count>0);outside=sel&(count==0)
        err=gap[ok]-target[ok]
        print(key,'n',int(sel.sum()),'error',np.round(np.percentile(err,[5,50,95]),2)if len(err)else None,
          'miss by 3mm',int(sum(inside&(gap>3.))),'of',int(sum(inside)),
          'false by 3mm',int(sum(outside&(gap<-3.))),'of',int(sum(outside)),'min',round(float(gap[sel].min()),2),flush=True)
    out=W/'work'/opt.dest
    out.mkdir(exist_ok=True,parents=True)
    init.update(network=new.round(7).tolist(),bound=opt.bound)
    (out/f'{who}-envelope.json').write_text(json.dumps(init))
    np.savez(out/f'{who}-fit.npz',proxy=gap,truth=target,hold=held,**a)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('src');p.add_argument('dest')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--seeds',nargs='+',type=int,default=[5401])
    p.add_argument('--hidden',type=int,default=22)
    p.add_argument('--steps',type=int,default=260)
    p.add_argument('--ridge',type=float,default=.0012)
    p.add_argument('--bound',type=float,default=15.)
    p.add_argument('--all',action='store_true')
    opt=p.parse_args()
    torch.set_num_threads(3)
    for who in ([opt.who] if opt.who else PAIR):fit_one(who,opt)

