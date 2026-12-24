"""Localized upper-arm corrective fit on figure177. Preserve film poses, pin chest and elbow."""
from astraskin_upper_inspect import *
from studio import step
from scipy.linalg import cho_factor,cho_solve
from astraskin_digit_fit import add_witness,add_lengths
def options(extra=None):
    o=defaults()
    values=dict(rings=4,hold=12.,ridge=.0015,focus=.10,stretch=6.5,bend=33.,margin=.035,
                local=.011,area=.10,cap=7.8,slack=.0023,maxiter=161,rounds=9,drop=.72,
                floor=.20,upper=2.02,edge=7.,cosine=.094,minsafe=.035,coverage=.052,
                prior=.0016,hinge=.02,near=24.,bound=151.,stretchguard=1.15,filmcap=1.25,
                limits=False,witness=True,preserve=47,hingecap=14.,softcap=6.,guard_after=3,
                forced=[],seedrows=[],start='',history=[],owner=False,perface=4,all=True,
                zone='',skip=False,angle=1.,hingetotal=False,guard=1.,rangeguard=10.,
                core=.245,corner=.117,profile=0,units=30.,boundhigh=150.,low=0.,high=10000.,focusfrom='',safety=0.)
    vars(o).update(values)
    if extra:vars(o).update(extra)
    return o
def result(p,label):
    path=OUT/f'{p.name}-{label}.npz'
    if not path.exists():
        dest=W/label/p.actor/(label+'-'+p.side+'Cap.npz')
        return patch(p,dest)
    with np.load(path)as data:
        order=np.array([list(p.names).index(k)for k in data['names']])
        ids=data['ids']
        d=np.zeros((len(p.names),len(ids),3))
        d[order]=data['d']
        dn=d*0.
        if 'dn'in data:dn[order]=data['dn']
        return SimpleNamespace(ids=ids,d=d,dn=dn)
def choose(p,o):
    d=shots(p)
    s=np.load(OUT/f'{p.name}-base-primary.npz')
    ix=s['span']<o.boundhigh
    if not o.owner:ix&=(~np.isin(s['rows'],p.exterior))|(s['span']<48.)
    lx=s['iv'][ix];rx=s['rows'][ix]
    w=arm_weights(p)
    local=(w[p.f[d.tri]].max(1)>.14)
    bad=local&((d.ratio<o.coverage)|(d.cos<.08))
    hot=[np.unique(lx),np.unique(p.f[d.tri[bad]])]
    rows=[rx,d.r[bad],p.axis[np.r_[np.arange(0,150,30),[145,149,150,152,154,156,158]]]]
    film=p.film[:p.staged]
    selected=film[diverse(p.F[film],o.preserve)]
    rows+=[selected,np.array([53618,17757,18189,54032,3464,48792,47890]),np.arange(p.dense+1220,p.dense+p.staged,7)]
    for label in o.history:
        path=OUT/f'{p.name}-{label}-audit.npz'
        if not path.exists():continue
        d=np.load(path)
        ok=(d['span']<150.)&((~np.isin(d['rows'],p.exterior))|(d['span']<48.)|o.owner)
        rows.append(d['rows'][ok])
        hot.append(np.unique(d['iv'][ok]))
        contact=(d['ratio']<o.coverage)|(d['cos']<.105)
        contact&=w[p.f[d['tri']]].max(1)>.14
        rows.append(d['r'][contact])
        hot.append(np.unique(p.f[d['tri'][contact]]))
        if 'drift' in d:rows.append(np.argsort(-d['drift'])[:20])
    if o.forced:hot.append(np.array(o.forced,int))
    if o.seedrows:rows.append(np.array(o.seedrows,int))
    focus=np.unique(np.concatenate(hot))
    idx=np.unique(np.concatenate(rows))
    if o.zone=='front':
        keep=(p.b[focus,2]>-73.)
        focus=focus[keep]
    if o.zone=='back':focus=focus[p.b[focus,2]<-59.]
    if o.zone=='deep':
        target=np.isin(rx,p.axis)|(rx>=p.dense)|np.isin(rx,[53617,53618,53619,53620,53621,53622,17757,17758,17759])
        focus=np.unique(np.r_[lx[target].ravel(),hot[1]])
    if o.focusfrom:
        d=np.load(OUT/f'{p.name}-{o.focusfrom}-audit.npz')
        ok=d['span']<o.bound
        target=d['iv'][ok]
        rr=np.unique(d['rows'][ok])
        weak=(d['ratio']<o.safety)
        focus=np.unique(np.r_[target.ravel(),p.f[d['tri'][weak]].ravel()])
        idx=np.unique(np.r_[idx,np.clip(rr[:,None]+np.arange(-12,13),0,len(p.F)-1).ravel(),
                            np.arange(53545,53630),np.arange(15480,15720,3),np.arange(62940,63075,3),np.arange(0,p.dense,101)])
    return idx,focus
def meeting(p,o):
    rows,focus=choose(p,o)
    s=posed(p,subset(p,focus,o.rings),rows)
    s.p=p
    s.offset=p.offset[s.ids];s.omega=arm_weights(p)[s.ids].astype(float)
    x=s.offset[:,0]
    # Only proximal upper-arm or moving skin in the shoulder membrane.
    arm=step((s.omega-o.corner)/(o.core-o.corner))
    arm*=step((x+21.)/29.)*step((167.-x)/22.)
    if o.zone=='front':arm*=step((s.offset[:,2]+59.)/24.)
    if o.zone=='back':arm*=step((-s.offset[:,2]-15.)/22.)
    s.mobility=arm
    s.padding=(s.h>o.rings)|(arm<1.e-3)
    s.fr=~s.padding[s.f].all(1)
    s.q=s.q.astype(float);s.n=s.n.astype(float);s.R=s.R.astype(float)
    s.old=s.q.copy()
    s.d0=np.zeros((len(p.names),len(s.b),3));s.base=None
    if o.start:
        s.base=result(p,o.start)
        s.d0=local_offsets(p,s,s.base)
        s.q=apply(s,s.d0)
        if np.any(s.base.dn):
            inside=s.index[s.base.ids]>=0
            b=SimpleNamespace(ids=s.base.ids[inside],d=s.base.d[:,inside],dn=s.base.dn[:,inside])
            s.n=posed_block(p,s,b).transform(s.rows)[1].astype(float)
    u,v=s.edges.T
    s.length=length(s.b[u]-s.b[v]);s.ratio0=length(s.old[:,u]-s.old[:,v])/s.length
    s.area=tables(p,p.f[(s.index[p.f]>=0).all(1)])[3].astype(float)
    assert np.array_equal(s.f,s.index[p.f[(s.index[p.f]>=0).all(1)]])
    return s

def shape_cov(p,s,o):
    cov=lambda x:x.T@x/max(len(x),1)
    A=cov(p.F[:p.dense])+o.hold*cov(p.F[p.film[:p.staged]])+o.focus*cov(s.X)+o.hinge*cov(p.F[p.axis])
    diag=np.full(len(A),o.ridge)
    diag[p.allowed:]=o.prior
    if o.lock:A+=o.lock*cov(p.F[p.film])
    H=np.linalg.inv(A+np.diag(diag))
    i,j=s.edges.T
    scale=np.median(s.length)
    w=scale/np.clip(s.length,scale*.19,scale*3.7)
    G=np.zeros((len(s.b),len(s.b)))
    G[i,j]=w;G[j,i]=w
    degree=G.sum(1)
    L=np.diag(degree)-G
    D=L/np.maximum(degree[:,None],.01)
    z=s.h/(o.rings+1.)
    pin=(1.+12.*z**4)/np.maximum(s.mobility**2,1.e-4)
    J=np.diag(pin)+o.stretch*L+o.bend*(D.T@D)
    S=np.zeros_like(J)
    active=np.flatnonzero(~s.padding)
    M=J[np.ix_(active,active)]
    S[np.ix_(active,active)]=cho_solve(cho_factor(M),np.eye(len(M)))
    return H,S
def signed(C,q,active):
    s=C.s;o=C.o
    P,D=sparse_sign(q,s.n,s.f,s.area)
    value=(P<o.area)|(D<o.cosine)
    r,f=np.where(value&s.fr)
    if len(r):
        take=strongest(r,f,np.minimum(P[r,f]-o.area,D[r,f]-o.cosine),o.perface)
        active.update(zip(r[take],f[take]))
    if active:
        r,f=np.asarray(sorted(active)).T
        ids=s.f[f]
        Q=q[r[:,None],ids];B=s.q[r[:,None],ids]
        N=norm(s.n[r[:,None],ids].sum(1))
        g1=np.cross(Q[:,2]-Q[:,0],N)
        g2=np.cross(N,Q[:,1]-Q[:,0])
        grad=np.stack([-g1-g2,g1,g2],1)
        rhs=(o.area-P[r,f])*s.area[f]+np.sum(grad*(Q-B),axis=(1,2))
        C.add(r,ids,grad,rhs)
        if o.cosine>0:
            geo=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0])
            adj=N-o.cosine*norm(geo)
            d1=np.cross(Q[:,2]-Q[:,0],adj)
            d2=np.cross(adj,Q[:,1]-Q[:,0])
            deriv=np.stack([-d1-d2,d1,d2],1)
            bound=(o.cosine-D[r,f])*length(geo)+np.sum(deriv*(Q-B),axis=(1,2))
            C.add(r,ids,deriv,bound,4.)
    return P[:,s.fr],D[:,s.fr]

def detect(s,o,q):
    r,iv=scan(q,s.surf,np.arange(len(q)))
    dist=length(s.b[iv[:,:2]].mean(1)-s.b[iv[:,2:]].mean(1))
    exclude=np.isin(s.rows[r],s.p.exterior)&(dist>=48.)&(not o.owner)
    good=(dist<o.bound)&(~exclude)&(~s.padding[iv].all(1))
    return r[good],iv[good],dist[good]

def solve_fit(p,s,o):
    tic=time.monotonic()
    H,S=shape_cov(p,s,o)
    d=np.zeros_like(s.d0);q=s.q.copy()
    af=set();ah={};ag=set();am=set();at={}
    best=d.copy();minimum=np.inf
    print('solve',p.side,'rows',len(s.rows),'verts',len(s.ids),np.sum(~s.padding),flush=True)
    for step in range(o.rounds+1):
        C=Rows(s,H,S,o)
        val,cos=signed(C,q,af)
        if o.edge and step>=1:add_lengths(C,q,ag)
        if o.limits and step>=o.guard_after:guard(C,q,am)
        r,iv,span=detect(s,o,q)
        local=span<o.near;fold=~local
        n=len(r);delta=length(q-s.q).max(1)
        dense=s.rows<p.dense;film=(s.rows>=p.dense)&(s.rows<p.hinge)
        shift=delta[dense].max();filmshift=delta[film].max()
        loss=n+1.85*len(np.unique(r))+.70*np.sum(val<0.)+.04*np.sum(val<.022)
        loss+=6.*max(0.,o.minsafe-val.min())+.05*shift+.1*max(0.,shift-o.cap)+.23*filmshift
        k=np.unravel_index(np.argmin(val),val.shape)
        print(' ',step,'hits',int(local.sum()),int(fold.sum()),'low',round(float(val.min()),4),'row',s.rows[k[0]],
              'neg',int((val<0).sum()),'drift',np.round([shift,filmshift,delta[s.rows>=p.hinge].max()],3),
              'time',round(time.monotonic()-tic,1),flush=True)
        if loss<minimum:best=d.copy();minimum=loss
        if step>=o.rounds or (n==0 and val.min()>o.minsafe):break
        if step>=1 or not C.data:
            remember=o.margin;o.margin=o.local
            add_witness(C,q,r[local],iv[local],ah)
            o.margin=remember
        if o.witness:
            add_witness(C,q,r[fold],iv[fold],at)
        if not C.data:break
        x=C.solve()
        if o.profile:print('   system',C.last,'max',round(float(length(x).max()),3),flush=True)
        if length(x).max()>85.:break
        d+=((1. if step==0 else o.drop)*(x-d));q=apply(s,d)
        if length(q-s.q).max()>60.:break
    return best

def save_fit(p,s,d,label,o):
    total=np.zeros((len(p.names),len(p.b),3));dn=np.zeros_like(total)
    if s.base is not None:total[:,s.base.ids]=s.base.d;dn[:,s.base.ids]=s.base.dn
    total[:,s.ids]+=d
    valid=np.flatnonzero((np.max(abs(total),axis=(0,2))>1.e-8)|(np.max(abs(dn),axis=(0,2))>1.e-8))
    if not len(valid):return
    dx=total[:,valid]
    u=travel(p,dx)
    print('result',p.name,label,'max',np.round([u[:p.dense].max(),u[p.dense:p.dense+p.staged].max(),u[p.hinge:].max()],4),
          'peak',int(u.argmax()),'key',round(float(length(dx).max()),3),flush=True)
    np.savez(OUT/f'{p.name}-{label}.npz',ids=valid,names=p.names,d=dx,dn=dn[:,valid],drift=u,fit=json.dumps(vars(o)),samples=s.rows)
def fit(p,label,o):
    s=meeting(p,o)
    d=solve_fit(p,s,o)
    save_fit(p,s,d,label,o)
if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('label')
    parser.add_argument('--keys',default='all')
    parser.add_argument('--settings',default='{}')
    args=parser.parse_args()
    for side in args.sides:
        p=upper(side,keys=args.keys)
        fit(p,args.label,options(json.loads(args.settings)))
        del p
        gc.collect()
