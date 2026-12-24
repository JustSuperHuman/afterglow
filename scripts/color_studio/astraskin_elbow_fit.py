"""Constrained correction of opposed skin and compressed crease triangles.
All quantities are material-space responses on pre-existing keys.
"""
from astraskin_elbow_material import *
from astraskin_digit_fit import (Rows,add_area,add_lengths,add_witness,add_travel,settings,event,strongest,scan)
from scipy.linalg import cho_factor,cho_solve

def defaults(extra=None):
    cfg=dict(rings=5,hold=5.,ridge=.0025,focus=.12,stretch=4.6,bend=24.,margin=.060,
             local=.016,area=.123,cap=1.52,slack=.0012,maxiter=260,rounds=11,drop=.74,
             floor=.257,upper=2.08,edge=8.,drive=2.,cosine=.125,minsafe=.063,coverage=.074,
             witness=True,separation=5.,prior=.32,hinge=1.4,far=.07,offaxis=.18,lock=.0,
             initial='',history=[],fov=132.,bound=235.,part='all',
             limits=False,filmcap=.28,hingecap=.29,softcap=5.,preserve=56,
             force=[],allrows=False)
    if extra:cfg.update(extra)
    return settings(**cfg)
def prior_data(p,tag):
    with np.load(OUT/f'{p.name}-{tag}.npz')as data:
        keys=list(data['names'])
        idx=[list(p.names).index(k)for k in keys]
        d=np.zeros((len(p.names),len(data['ids']),3))
        d[idx]=data['d']
        return SimpleNamespace(ids=data['ids'],d=d,dn=d*0.)
def selection(p,o):
    targeted=np.clip(p.risk[:,None]+np.arange(-2,3),0,p.dense-1)
    rows=[targeted.ravel(),p.axis[:159:5],p.axis[150:159]]
    if o.limits:
        film=np.arange(p.dense,p.dense+p.staged)
        rows.append(film[diverse(p.F[film],o.preserve)])
        for slug in ('wide','arnold','press','curl'):
            shots=film[np.char.startswith(p.labels[:p.staged],'staged34/'+slug+'/')]
            rows.append(shots[::11])
    hot=[p.focus]
    for suffix in ['cells','limb']:
        file=OUT/f'{p.name}-base-{suffix}.npz'
        if not file.exists():continue
        base=np.load(file)['stats']
        for i in range(base.shape[1]):
            z=base[:,i]
            rows.extend([np.argsort(z[:,0])[:55],np.flatnonzero(z[:,0]<o.coverage),np.argsort(z[:,3])[:35],
                         np.argsort(z[:,6])[:12],np.argsort(-z[:,7])[:10]])
            if suffix=='limb':
                sel=np.flatnonzero((z[:,0]<.082)&~handoff(p,np.arange(len(z))))
                valid=(abs(p.offset[:,0])<135.)[p.f].all(1)
                f=p.f[valid][z[sel,12].astype(int)]
                hot.append(np.unique(f))
    for tag in o.history:
        path=OUT/f'{p.name}-{tag}-health.npz'
        if not path.exists():continue
        d=np.load(path)
        stats=d['stats']
        rows.extend([d['rows'],np.argsort(stats[:,0])[:45],np.flatnonzero(stats[:,0]<.10),
                     np.argsort(stats[:,3])[:40],np.argsort(-d['drift'])[:31]])
        if len(d['iv']):hot.append(np.unique(d['iv']))
    if o.force:rows.append(np.asarray(o.force,int))
    rows=np.unique(np.concatenate(rows))
    block=handoff(p,rows)&(not o.allrows)
    rows=rows[~block]
    focus=np.unique(np.concatenate(hot))
    return rows,focus

def training(p,o):
    rows,focus=selection(p,o)
    s=posed(p,subset(p,focus,o.rings),rows)
    s.offset=p.offset[s.ids]
    s.foldaxis=p.T[rows,:,1]
    s.q=s.q.astype(float);s.n=s.n.astype(float);s.R=s.R.astype(float)
    s.old=s.q.copy()
    if o.initial:
        prev=prior_data(p,o.initial)
        s.d0=local_offsets(p,s,prev)
        assert np.isin(prev.ids,s.ids).all()
        s.q=apply(s,s.d0)
    else:s.d0=np.zeros((len(p.names),len(s.b),3))
    s.area=face_data(s.q,s.n,s.f,s.b)[3]
    u,v=s.edges.T
    s.length=length(s.b[u]-s.b[v])
    s.ratio0=length(s.old[:,u]-s.old[:,v])/s.length
    s.padding=(s.h>o.rings)|(abs(s.offset[:,0])>o.fov)
    s.p=p
    return s

def covariance(p,s,o):
    train=p.F[:p.dense]
    film=p.F[p.dense:p.dense+p.staged];hinge=p.F[p.axis]
    sshape=s.X
    cov=lambda x:x.T@x/len(x)
    B=cov(train)+o.hold*cov(film)+o.focus*cov(sshape)+o.hinge*cov(hinge)
    # Discourage moving by means of unrelated shoulder/wrist directions.
    prior=np.ones(len(B));prior[p.allowed:]=o.prior/max(o.ridge,1.e-7)
    if o.lock:
        m=p.F[p.dense:p.hinge]
        B+=o.lock*cov(m)
    H=np.linalg.inv(B+np.diag(prior)*o.ridge)
    i,j=s.edges.T
    scale=np.median(s.length)
    w=scale/np.clip(s.length,scale*.21,scale*3.4)
    G=np.zeros((len(s.b),len(s.b)))
    G[i,j]=w;G[j,i]=w
    degree=G.sum(1)
    L=np.diag(degree)-G
    D=L/np.maximum(degree[:,None],.01)
    z=s.h/(o.rings+1.)
    pin=(1.+10.*z**4)
    fade=np.clip((abs(s.offset[:,0])-o.fov+22.)/22.,0.,1.)
    pin+=40.*fade*fade
    J=np.diag(pin)+o.stretch*L+o.bend*(D.T@D)
    S=np.zeros_like(J)
    active=np.flatnonzero(~s.padding)
    M=J[np.ix_(active,active)]
    S[np.ix_(active,active)]=cho_solve(cho_factor(M),np.eye(len(M)))
    return H,S

def contact(C,q,rows,iv,cache):
    s=C.s;o=C.o
    if len(rows):
        # In the bisector frame, upper-arm tissue lies above the forearm.
        # Continue each co-moving skin patch along that axis just until
        # its edge exits the opposing triangle. This yields a material
        # witness and avoids opening the rest of the crease.
        X=q[rows[:,None],iv]
        u=X-X.mean(1,keepdims=True)
        x=s.offset[iv,0]
        sign=np.sign(x[:,:2].mean(1)-x[:,2:].mean(1))
        axes=sign[:,None]*s.foldaxis[rows]
        sn=s.n[rows[:,None],iv]
        outward=norm(sn[:,:2].mean(1)-sn[:,2:].mean(1))
        outward*=np.sign(dot(outward,axes))[:,None]
        direction=norm((1.-o.offaxis)*axes+o.offaxis*outward)
        delta=direction[:,None,:]*np.array([[[-.5],[-.5],[.5],[.5],[.5]]])
        high=np.full(len(rows),o.separation)
        low=np.zeros(len(rows))
        for i in range(20):
            t=.5*(high+low)
            val=event(u+t[:,None,None]*delta)
            inside=val.min(1)>=0.
            low=np.where(inside,t,low)
            high=np.where(inside,high,t)
        patch=u+low[:,None,None]*delta
        v=event(patch)
        end=v.argmin(1)
        v=np.clip(v,0.,1.)
        v[:,:2]/=-np.maximum(.0001,v[:,:2].sum(1,keepdims=True))
        v[:,2:]/=np.maximum(.0001,v[:,2:].sum(1,keepdims=True))
        a,b,c,d,e=patch.transpose(1,0,2)
        g=np.cross(d-c,e-c)
        for k,side in enumerate([e-d,c-e,d-c],start=2):
            pick=end==k
            g[pick]=np.cross(b[pick]-a[pick],side[pick])
        axis=norm(g)
        axis*=np.sign(dot(axis,direction))[:,None]
        score=dot(axis,direction)
        for i in range(len(rows)):
            if score[i]<.03:continue
            key=(int(rows[i]),*map(int,iv[i]))
            value=v[i,:,None]*axis[i,None,:]
            if key not in cache:cache[key]=[]
            dif=[np.linalg.norm(value-z)for z in cache[key]]
            if not dif or min(dif)>.12:cache[key].append(value)
            else:cache[key][int(np.argmin(dif))]=value
    if not cache:return
    keys=np.array([k for k in cache for _ in cache[k]])
    r=keys[:,0];ids=keys[:,1:]
    g=np.array([v for k in cache for v in cache[k]])
    rhs=o.margin-(s.q[r[:,None],ids]*g).sum((1,2))
    gap=(q[r[:,None],ids]*g).sum((1,2))-o.margin
    _,category=np.unique(ids,axis=0,return_inverse=True)
    keep=strongest(r,category.ravel(),gap,5)
    C.add(r[keep],ids[keep],g[keep],rhs[keep],.52)

def guard(C,q,active):
    s=C.s;o=C.o
    delta=q-s.q
    val=length(delta)
    high=np.where(s.rows>=s.p.hinge,o.hingecap,
                  np.where(s.rows>=s.p.dense,o.filmcap,o.cap))
    score=high[:,None]-val
    r,v=np.where(score<0.)
    if len(r):
        take=strongest(r,v,score[r,v],5)
        active.update(zip(r[take],v[take]))
    if active:
        r,v=np.asarray(sorted(active)).T
        g=-norm(delta[r,v])
        C.add(r,v[:,None],g[:,None],-high[r],o.softcap)
    return np.maximum(0.,-score.min())

def solve(p,s,o,verbose=True):
    H,S=covariance(p,s,o)
    d=np.zeros_like(s.d0)
    q=s.q.copy()
    af=set();ah={};ag=set();am=set();at={}
    best=None;minimum=np.inf
    t=time.monotonic()
    for step in range(o.rounds+1):
        C=Rows(s,H,S,o)
        val=add_area(C,q,af)
        if o.edge:add_lengths(C,q,ag)
        excess=0.
        if o.limits:excess=guard(C,q,am)
        elif o.drive:add_travel(C,q,am)
        r,iv=scan(q,s.surf,np.arange(len(q)))
        dist=length(s.b[iv[:,:2]].mean(1)-s.b[iv[:,2:]].mean(1))
        local=dist<22.
        fold=(dist>=22.)&(dist<o.bound)
        n=int(local.sum()+fold.sum())
        shift=length(q-s.q).max()
        loss=n+2.*len(np.unique(r[local|fold]))+.6*np.sum(val<0.)+.08*np.sum(val<.035)
        loss+=6.*max(0.,o.minsafe-val.min())+.01*shift+max(0.,shift-o.cap)+.65*excess
        if verbose:
            print(' ',step,'local/fold',int(local.sum()),int(fold.sum()),'min',round(float(val.min()),4),'neg',int((val<0).sum()),
                  'max',round(float(shift),3),'sec',round(time.monotonic()-t,1),flush=True)
        if loss<minimum:best=d.copy();minimum=loss
        if step>=o.rounds or (n==0 and val.min()>o.minsafe and shift<o.cap+.03 and excess<.018):break
        if step>=1 or not C.data:
            orig=o.margin;o.margin=o.local
            add_witness(C,q,r[local],iv[local],ah)
            o.margin=orig
        contact(C,q,r[fold],iv[fold],at)
        if not C.data:break
        x=C.solve()
        if length(x).max()>70.:break
        d+=((1. if step<2 else o.drop)*(x-d))
        q=apply(s,d)
        if length(q-s.q).max()>5.:break
    return best+s.d0

def run(p,label,o):
    s=training(p,o)
    print('local',p.name,label,len(s.b),'vertices',len(s.rows),'rows',len(s.hot),'hot',flush=True)
    d=solve(p,s,o)
    valid=np.flatnonzero(np.max(abs(d),axis=(0,2))>1.e-8)
    u=travel(p,d)
    print('result',p.name,'max',np.round([u[:p.dense].max(),u[p.dense:p.dense+p.staged].max(),u[p.hinge:].max()],4),
          'peak',int(u.argmax()),'key',round(float(length(d).max()),3),flush=True)
    np.savez(OUT/f'{p.name}-{label}.npz',ids=s.ids[valid],names=p.names,d=d[:,valid],drift=u,
             fit=json.dumps(vars(o)),samples=s.rows)

if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('label')
    parser.add_argument('--settings',default='{}')
    parser.add_argument('--keys',default='pure')
    opt=parser.parse_args()
    for side in opt.sides:
        p=locations(read(PAIR[0],side,keys=opt.keys))
        run(p,opt.label,defaults(json.loads(opt.settings)))
        del p
        gc.collect()
