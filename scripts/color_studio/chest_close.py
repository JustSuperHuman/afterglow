"""Shape the small fold between the right lower pectoral edge and the ribs."""
from astraskin_upper_adapter import *
from threadpoolctl import threadpool_limits
from numba import set_num_threads

def run(label,shade_strength):
    p=upper('Right','set197','all')
    a=np.array([115209,93221,115212,115217,115218,115221,93217])
    p.focus=np.flatnonzero(np.isin(p.raw,a))
    assert len(p.focus)==len(a)
    p.risk=np.r_[53543:53561,53599:53631,61506:61536]
    cap=result(p,'skinAstraUpperB')
    for key,val,c in [('field',cap.d,.001),('shade',cap.dn,1.)]:
        getattr(p,key)[np.ix_(p.cols,cap.ids)]+=val*c
    s=subset(p,p.focus,6)
    i,j,k=s.f.T
    area=length(np.cross(s.b[j]-s.b[i],s.b[k]-s.b[i]))
    a,b=s.edges.T
    L=length(s.b[b]-s.b[a])
    def report(edit,desc):
        blk=posed_block(p,s,edit)
        stats=[];wobble=[];worst=[]
        for start in range(0,len(p.F),360):
            rows=np.arange(start,min(start+360,len(p.F)))
            q,n,_=blk.transform(rows,fast=True)
            v,t=sparse_sign(q,n,s.f,area)
            e=length(q[:,b]-q[:,a])/L
            stats.append(np.stack([v.min(1),t.min(1),e.min(1),e.max(1),(v<0.).sum(1),(v<.09).sum(1)],1))
            idx=np.argmin(v,1)
            worst.append(idx)
            if edit is not None:
                rq,rn,_=s.blk.transform(rows,fast=True)
                wobble.append(np.c_[length(rq-q).max(1),np.rad2deg(np.arccos(np.clip(dot(n,rn).min(1),-1.,1.)))])
        S=np.vstack(stats)
        r=S[:,0].argmin()
        print(desc,'max hazard',r,p.raw[s.ids[s.f[np.concatenate(worst)[r]]]],'lowest signed/cos/edge',S[:,:3].min(0),'high',S[:,3].max(),'counts',S[:,4:].sum(0),flush=True)
        if wobble:
            X=np.vstack(wobble)
            print('deviation mm/deg',X[:p.dense].max(0),'staged',X[p.film[:p.staged]].max(0),'hinge',X[p.axis].max(0),flush=True)
        return S
    S=report(None,'before')
    proof=SimpleNamespace(rows=[],weak=np.flatnonzero((S[:,0]<.102)|(S[:,1]<.16)),faces=np.empty(0,int),iv=np.empty((0,5),int))
    proof.rows=np.empty(0,int)
    prm=tune(area=.155,cosine=.228,floor=.315,rings=4,prior=.015,ridge=.0048,hinge=.59,hold=31.,stretch=4.7,bend=18.,minsafe=.118)
    asset=solve_arm(p,proof,prm,mobility=np.ones(p.n),shade_strength=shade_strength)
    resultpath=W/'work'/label/p.actor/(label+'-RightThorax.npz')
    z=write_arm(p,asset,resultpath)
    T=report(z,'after')
    assert (T[:,0]>.015).all()
    np.savez(W/'metrics'/(p.actor+'-'+label+'-small-chest.npz'),before=S,after=T)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('label')
    parser.add_argument('--shade',type=float,default=.61)
    o=parser.parse_args();set_num_threads(3)
    with threadpool_limits(1,user_api='blas'):run(o.label,o.shade)
