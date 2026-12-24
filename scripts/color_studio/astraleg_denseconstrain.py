"""Project a small set of remaining borderline normal changes onto angular limits."""
from astraleg_denserays import *
from astraleg_densenormview import source


def run(a,r,opt):
    d=dict(np.load(source(opt.candidate,a.who)))
    x=dataset(a,r,opt)
    assert np.array_equal(d['names'],x.names)
    ids=np.searchsorted(x.ids,d['ix'])
    assert np.array_equal(x.ids[ids],d['ix'])
    values=np.zeros((len(x.names),len(x.ids),3),'f')
    values[:,ids]=d['n']
    I=np.eye(len(x.names))
    H=np.linalg.inv(x.F.T@x.F+opt.anchor*(x.G.T@x.G)+I*1.1+
                    opt.focus*(x.F[x.focus].T@x.F[x.focus]))
    W=np.zeros(len(x.ids))
    W[ids]=np.minimum(1.,x.support[ids]*6.)
    S=x.S.toarray()
    K=np.eye(len(x.ids))+.68*S
    K=W[:,None]*(K@K.T)*W[None]
    t0=x.orig
    cmin=np.where(t0>=.7071,np.minimum(.712,t0+.0021),np.where(t0>=0.,.012,-99.))
    src=values.copy()
    for it in range(opt.iters):
        raw=x.src+response(x.F,values)
        posed=np.einsum('fijk,fik->fij',x.R,raw)
        N=norm(posed)
        angle=cosine(N,x.T,x.f)
        active=(angle<.7085)&(t0>=.7071)&(angle<t0-.00001)
        active|=(angle<.004)&(t0>=0.)
        if opt.minimum>0.:
            active|=(angle<.055)&x.use[:,None]
        rows,faces=np.where(active)
        mag=np.linalg.norm(posed,axis=2)
        rr,vv=np.where((mag<opt.minimum)&(W[None]>.05))
        print('projection',it,len(rows),'new',int(((angle<.7071)&(t0>=.7071)).sum()),
              'rows',np.unique(x.labels[rows])[:16],'worst',np.round(angle[active].min(),4)if active.any()else None,flush=True)
        if not len(rows)and not len(rr):break
        delta=np.zeros_like(values,dtype=float)
        constraints=[]
        for i,j in zip(rows,faces):
            tri=x.f[j]
            n=N[i,tri]
            mean=n.sum(0)
            face=x.T[i,j]
            c=angle[i,j]
            v=(face-c*norm(mean))/max(np.linalg.norm(mean),1.e-6)
            g=v[None]-n*((n*v).sum(1,keepdims=True))
            g/=np.linalg.norm(posed[i,tri],axis=1,keepdims=True).clip(.025)
            grad=np.einsum('vji,vj->vi',x.R[i,tri],g)
            key=x.F[i]@H
            spatial=K[:,tri]@grad
            size=(key@x.F[i])*(grad*spatial[tri]).sum()
            if size<1.e-11:continue
            bound=cmin[i,j]if not x.use[i]else max(cmin[i,j],.071)
            constraints.append((x.F[i],tri,grad,bound-c,key[:,None,None]*spatial[None]/size))
        for i,j in zip(rr,vv):
            tri=np.array([j])
            grad=(x.R[i,j].T@N[i,j])[None]
            key=x.F[i]@H
            spatial=K[:,tri]@grad
            size=(key@x.F[i])*(grad*spatial[tri]).sum()
            if size<1.e-11:continue
            constraints.append((x.F[i],tri,grad,opt.minimum+.006-mag[i,j],key[:,None,None]*spatial[None]/size))
        for _ in range(5):
            for feature,tri,g,need,solution in constraints:
                gain=(np.einsum('k,kvc->vc',feature,delta[:,tri])*g).sum()
                if gain<need:delta+=solution*(need-gain)
        magnitude=np.linalg.norm(delta,axis=2).max()
        print('largest change',round(float(magnitude),6),'active constraints',len(constraints),flush=True)
        if magnitude<1.e-8:break
        values+=delta*min(1.,opt.trust/magnitude)
    diff=response(x.G,values-src)
    print('film raw bound',float(np.linalg.norm(diff,axis=2).max()),flush=True)
    dst=folder(opt.out,a.who)
    for gain in opt.gain:
        result=values*gain
        info=evaluate(x,np.arange(len(x.names)),result)
        print('gain',gain,info,flush=True)
        d['n']=result[:,ids]
        np.savez_compressed(dst/('legAstraDenseBound'+str(gain).replace('.','p')+'.npz'),**d)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('candidate')
    p.add_argument('--radius',type=float,default=25.5)
    p.add_argument('--out',default='NormalE')
    p.add_argument('--iters',type=int,default=18)
    p.add_argument('--anchor',type=float,default=30000.)
    p.add_argument('--focus',type=float,default=35.)
    p.add_argument('--trust',type=float,default=.045)
    p.add_argument('--minimum',type=float,default=0.)
    p.add_argument('--gain',type=float,nargs='+',default=[.94,1.])
    p.add_argument('--more',type=int,nargs='+')
    opt=p.parse_args()
    a,r=asset('mr-color')
    run(a,r,opt)
