"""Read-only anterior neck study, preserving the facial surface and its expression keys."""
from astraskin_dense_bake import *

def front(a):
    x,y,z=a.p.T*1000.
    ids=np.flatnonzero((abs(x)<134)&(y>1395.)&(y<1599.)&(z>21.)&(a.first<a.offsets[2]))
    cols=np.array([j for j,k in enumerate(a.names)if k.startswith('ResponseCervical')])
    return SimpleNamespace(ids=ids,b=a.p[ids]*1.e3,faces=mapped_faces(a,ids),raw=a.first[ids],cols=cols,kind='throat')
def bands(p):
    x,y,z=p.b.T
    p.dst=(y<1540.)&(z>36.)&(abs(x)<123.)
    p.src=(y>1554.)&(y<1597.)&(abs(x)<63.)&(z>96.)
    return p
def outlines(p):
    x,y,z=p.b.T
    upper=step((y-1459.)/26.)*step((1556.-y)/26.)*step((z-28.)/25.)*step((78.-abs(x))/28.)
    lower=step((y-1406.)/30.)*step((1515.-y)/27.)*step((z-58.)/25.)*step((x+120.)/30.)*step((14.-x)/31.)
    return upper,lower
def setup():
    a=ready('mr-color','shoot101')
    p=front(a)
    rows=cases('chest')
    r=Reader(a,'set100')
    m=a.canonical(r.matrices(rows),'Spine2')
    X=complete_weights(a,m,r.coefs(rows),r.spec['shapes'])
    body=Live(a,p.ids,normals=True)
    nraw=body.fields[1].numpy()
    qout,nout,rout=[],[],[]
    for j in range(0,len(rows),12):
        sl=slice(j,j+12)
        q,R=body.pose(m[sl],X[sl],maps=True)
        N=body.normal.numpy()+(X[sl][:,body.active]@nraw).reshape(len(q),-1,3)
        n=norm(np.einsum('bvij,bvj->bvi',R,N))
        qout.append(q*1000.)
        nout.append(n.astype('f'))
        rout.append(R)
    np.savez(OUT/'shoot101-throat.npz',**vars(p),q=np.concatenate(qout),n=np.concatenate(nout),R=np.concatenate(rout),
             k=X[:,p.cols],rows=rows,bank=r.store[:,r.num+p.cols].astype(float),
             staged=motions(a,['staged34'])[2][:,p.cols].astype(float))
    print('front',len(p.ids),len(p.faces),len(rows),flush=True)
def cases_front():
    with np.load(OUT/'shoot101-throat.npz')as w:p=SimpleNamespace(**dict(w))
    p.kind='throat'
    return bands(p)

def fit(p,anchor,require,low=-.24,film=.04,ridge=.00025):
    F,U=p.bank,p.staged
    A=F.T@F/len(F)+18.*U.T@U/len(U)+np.eye(18)*ridge
    c=np.array(list(require.values()))
    C=F[list(require)]
    C=np.vstack([C,U[::6],-U[::6]])
    c=np.r_[c,np.full(len(U[::6])*2,-film)]
    start=np.linalg.solve(A,F[anchor]);start/=F[anchor]@start
    for k in range(6):
        sol=minimize(lambda x:(x@A@x*.5,A@x),start,method='SLSQP',jac=True,
                     constraints=[dict(type='ineq',fun=lambda x:C@x-c,jac=lambda x:C)],options=dict(ftol=1.e-10))
        x=sol.x
        y=F@x
        hot=np.argsort(y)[:12]
        if y.min()>low-.003:break
        C=np.vstack([C,F[hot]])
        c=np.r_[c,np.full(len(hot),low)]
    print('gate',anchor,'min/med/p95/max',np.percentile(F@x,[0,50,95,100]).round(3),'workout',np.percentile(U@x,[0,100]).round(3),'max key',abs(x).max().round(3),flush=True)
    return x
def forms(p):
    x,y,z=p.b.T
    T,C=outlines(p)
    h1=fit(p,33722,{33722:1.,33730:.925,33270:.41,57118:.76,57119:.79,57120:.75,53190:-.05},-.27,.04)
    h2=fit(p,15786,{14915:.545,15756:.665,15786:1.,15812:.49,16065:.99,18997:.43,24797:.61,27072:.7,53190:-.025},-.27,.04)
    chest=norm(np.array([-.093,-.925,-.369]))
    lower=C*gaussian(p.b,[-48,1463,108],[24.,22.,27.])
    throat=norm(np.stack([-.008*x,np.full(len(x),-.49),np.full(len(x),-.88)],axis=1))
    upper=T*gaussian(p.b,[-11,1523,74],[34.,27.,31.])
    d1=arr(p,h1,lower[:,None]*chest[None])
    d2=arr(p,h2,upper[:,None]*throat)
    return d1,d2
def assess(p,delta):
    q=alternate(p,delta)
    surf=Surface(p.b,p.faces)
    count=surf.count(q.astype('f'))
    print('hits',count.sum(),flush=True)
    for l,h in runs(p.rows[count>0]):
        sel=np.flatnonzero((p.rows>=l)&(p.rows<=h))
        i=sel[np.argmax(count[sel])]
        e,t=surf.pairs(q[i])
        x=p.b[e].mean(1);y=p.b[t].mean(1)
        j=np.argmax(length(x-y))
        print(l,h,'peak',int(p.rows[i]),int(count[i]),np.rint([x[j],y[j]]).astype(int).tolist(),flush=True)
    return count
if __name__=='__main__':
    u=argparse.ArgumentParser();u.add_argument('--setup',action='store_true')
    args=u.parse_args()
    if args.setup:setup()
    p=cases_front()
    d1,d2=forms(p)
    np.savez(OUT/'front-seeds.npz',lower=d1,upper=d2)
    for a,b in [(6.2,7.4),(6.5,8.45)]:
        print(a,b)
        D=d1*a+d2*b
        assess(p,D)
