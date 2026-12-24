"""Local response fit with constraints on both sides of thin hand creases.

A pose covariance penalizes grip drift. The solve uses the actual DQ/LBS
Jacobian for each vertex. Work on the existing rig's directional keys only.
"""
from astraskin_digit_hazards import *
from clearance import separating,scan
from scipy.optimize import minimize

def settings(**extra):
    opt=dict(rings=3,hold=1500.,ridge=.0014,focus=.16,stretch=1.7,bend=6.,margin=.003,
             area=.112,cap=.78,slack=.0016,maxiter=220,rounds=9,validate=False,guard=.33,
             contact=1,drop=.67,perface=5,history=[],cover=.076,edge=0.,floor=.29,
             upper=1.97,drive=0.,cosine=0.,minsafe=.064,witness=False,bias=.005,prox=0.,
             expanded=False,bound=10.)
    opt.update(extra)
    return SimpleNamespace(**opt)
def training(p,idx,opt,more=None):
    group=clusters(p)[idx]
    z=np.load(OUT/f'{p.name}-base-raw.npz')['stats'][:,idx]
    parts=[np.unique(p.rows[group]),np.flatnonzero(z[:,0]<opt.cover),np.argsort(z[:,0])[:90],
           np.argsort(-z[:,10])[:82],np.argsort(-z[:,11])[:25],np.argsort(z[:,6])[:25]]
    for label in opt.history:
        old=np.load(OUT/f'{p.name}-{label}-raw.npz')['stats'][:,idx]
        parts.extend([np.flatnonzero(old[:,0]<.110),np.argsort(old[:,0])[:18],
                      np.argsort(old[:,6])[:21],np.argsort(-(old[:,11]-z[:,11]))[:50],
                      np.argsort(-old[:,7])[:20]])
        if opt.expanded:
            parts.append(np.argsort(old[:,3])[:48])
            T=OUT/f'{p.name}-{label}-travel.npz'
            if T.exists():
                motion=np.load(T)['travel'][:,idx]
                parts.append(np.argsort(-motion)[:55])
                over=np.flatnonzero(motion>opt.cap)
                if len(over):parts.append(over[::max(1,len(over)//70)])
            for check in OUT.glob(f'{p.name}-{label}*-scan.npz'):
                data=np.load(check)
                selection=np.isin(data['iv'],np.unique(p.iv[group])).any(1)&data['mask']
                parts.append(data['rows'][selection])
    if more is not None:parts.append(more)
    rows=np.unique(np.concatenate(parts))
    focus=np.unique(p.iv[group])
    s=posed(p,subset(p,focus,opt.rings),rows)
    s.who=p.actor;s.side=p.side;s.idx=idx
    s.base=face_data(s.q,s.n,s.f,s.b)
    s.projected=s.base[0];s.area=s.base[3]
    u,v=s.edges.T
    s.length=length(s.b[u]-s.b[v])
    s.ratio0=length(s.q[:,u]-s.q[:,v])/s.length
    s.q=s.q.astype(float);s.n=s.n.astype(float);s.R=s.R.astype(float)
    s.delta=np.zeros((len(p.names),len(s.b),3))
    s.padding=s.h>opt.rings
    s.digits=p.names
    return s

def covariance(p,s,o):
    bank=p.F[:p.dense];film=p.F[p.dense:]
    B=bank.T@bank/len(bank)+o.hold*film.T@film/len(film)+o.focus*s.X.T@s.X/len(s.X)
    H=np.linalg.inv(B+np.eye(len(B))*o.ridge)
    i,j=s.edges.T
    weight=1./np.clip(length(s.b[i]-s.b[j]),.18,2.1)**1.5
    I=np.eye(len(s.b))
    A=np.zeros_like(I)
    A[i,j]=weight;A[j,i]=weight
    deg=A.sum(1)
    L=np.diag(deg)-A
    L0=L/np.maximum(deg[:,None],.001)
    pin=np.interp(s.h,[0.,1.,2.,3.,4.,5.],[1.,1.,2.45,8.,24.,48.])
    G=np.diag(pin)+o.stretch*L+o.bend*(L0.T@L0)
    active=np.flatnonzero(~s.padding)
    S=np.zeros_like(G)
    S[np.ix_(active,active)]=np.linalg.inv(G[np.ix_(active,active)])
    return H,S

class Rows:
    def __init__(self,s,H,S,o):
        self.s=s;self.H=H;self.S=S;self.o=o;self.data=[]
    def add(self,rows,ids,direction,b,slack=1.):
        if not len(rows):return
        assert len(rows)==len(ids)==len(direction)==len(b)
        ids=np.asarray(ids)
        N=len(ids)
        # Project world-space covectors into each vertex's preskin frame.
        grad=np.einsum('rki,rkij->rkj',direction,self.s.R[rows[:,None],ids])
        block=self.S[ids[:,:,None],ids[:,None,:]]
        strength=np.einsum('rik,rij,rjk->r',grad,block,grad)
        xf=self.s.X[rows]
        diag=np.einsum('ij,ij->i',xf@self.H,xf)*strength
        scale=np.sqrt(np.maximum(diag,1.e-15))
        ok=diag>1.e-13
        if not np.any(ok):return
        self.data.append((rows[ok],ids[ok],grad[ok]/scale[ok,None,None],
                          b[ok]/scale[ok],np.full(int(ok.sum()),self.o.slack*slack)))
    def solve(self):
        s=self.s
        rows=np.concatenate([t[0]for t in self.data])
        rs,u=np.unique(rows,return_inverse=True)
        ids=np.unique(np.concatenate([t[1].ravel()for t in self.data]))
        K=len(ids)
        val=[];index=[];ptr=[0];start=0
        for r,i,g,b,slack in self.data:
            col=u[start:start+len(b),None]*K+np.searchsorted(ids,i)
            index.append((3*col[...,None]+np.arange(3)).ravel())
            val.append(g.ravel())
            ptr.extend((ptr[-1]+i.shape[1]*3*np.arange(1,len(b)+1)).tolist())
            start+=len(b)
        A=sparse.csr_matrix((np.concatenate(val),np.concatenate(index),np.asarray(ptr)),shape=(len(rows),len(rs)*K*3))
        bound=np.concatenate([t[3]for t in self.data])
        slack=np.concatenate([t[4]for t in self.data])
        F=s.X[rs];G=self.S[np.ix_(ids,ids)];P=self.H@F.T
        def prep(x):
            u=(A.T@x).reshape(len(F),-1)
            return (P@u).reshape(len(P),K,3)
        def recover(x):
            a=prep(x)
            rhs=(G@a).reshape(len(P),-1)
            return A@(F@rhs).ravel()
        # Solve the dual. Normalizing each inequality by its compliance
        # prevents the very thin web triangles from dominating the solve.
        def cost(x):
            v=recover(x)+slack*x
            return x@(.5*v-bound),v-bound
        sol=minimize(cost,np.zeros(len(bound)),jac=True,method='L-BFGS-B',bounds=[(0.,None)]*len(bound),
                     options=dict(maxiter=self.o.maxiter,maxcor=14,ftol=3.e-12,gtol=1.e-7))
        x=sol.x
        self.last=(len(rows),int(sol.nit),float(np.max(bound-recover(x))))
        return self.S[:,ids]@prep(x)

def strongest(r,t,v,count):
    if len(r)==0:return np.empty(0,int)
    order=np.lexsort((v,t))
    s=np.r_[True,np.diff(t[order])!=0]
    ranks=np.arange(len(r))-np.maximum.accumulate(s*np.arange(len(r)))
    return order[ranks<count]

def add_area(C,q,active):
    s=C.s;o=C.o
    P,D,V,A=face_data(q,s.n,s.f,s.b)
    flag=(P<o.area)|(D<o.cosine)
    r,f=np.where(flag)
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
        rhs=(o.area-P[r,f])*A[f]+np.sum(grad*(Q-B),axis=(1,2))
        C.add(r,ids,grad,rhs)
        if o.cosine>0:
            newN=N-o.cosine*norm(np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]))
            d1=np.cross(Q[:,2]-Q[:,0],newN)
            d2=np.cross(newN,Q[:,1]-Q[:,0])
            deriv=np.stack([-d1-d2,d1,d2],1)
            bound=(o.cosine-D[r,f])*V[r,f]*A[f]+np.sum(deriv*(Q-B),axis=(1,2))
            C.add(r,ids,deriv,bound,6.)
    return P

def add_lengths(C,q,active):
    s=C.s;o=C.o
    u,v=s.edges.T
    old=s.ratio0
    curr=length(q[:,u]-q[:,v])/s.length
    low=np.minimum(o.floor,old+.045)
    high=np.maximum(o.upper,old-.060)
    impact=np.minimum(curr-low,high-curr)
    r,f=np.where(impact<0.)
    if len(r):
        use=strongest(r,f,impact[r,f],4)
        active.update(zip(r[use],f[use]))
    if active:
        r,f=np.asarray(sorted(active)).T
        sign=np.where(curr[r,f]<.95,1.,-1.)
        uv=s.edges[f]
        axis=norm(q[r,uv[:,0]]-q[r,uv[:,1]])*sign[:,None]
        bound=sign*np.where(sign>0.,low[r,f],high[r,f])*s.length[f]-dot(s.q[r,uv[:,0]]-s.q[r,uv[:,1]],axis)
        C.add(r,uv,np.stack([axis,-axis],1),bound,o.edge)
    return curr

def add_travel(C,q,active):
    s=C.s;o=C.o
    delta=q-s.q
    val=length(delta)
    r,t=np.where(val>o.cap)
    if len(r):
        kept=strongest(r,t,-val[r,t],3)
        active.update(zip(r[kept],t[kept]))
    if active:
        r,t=np.asarray(sorted(active)).T
        g=-norm(delta[r,t])
        C.add(r,t[:,None],g[:,None],np.full(len(t),-o.cap),o.drive)

def contact_planes(s,q,r,iv,o):
    # For a colliding edge and face, continue toward the affinely transported
    # bind patch until they first separate. The local frame follows the digit.
    pts=q[r[:,None],iv]
    local=s.b[iv]
    local-=local.mean(1,keepdims=True)
    R=s.R[r[:,None],iv].mean(1)
    target=local@R.transpose(0,2,1)
    now=pts-pts.mean(1,keepdims=True)
    answer=np.zeros((len(r),3));gaps=np.zeros(len(r))
    for blend in (.012,.035,.075,.145,.23,.34,.48,.61,.79,1.):
        k=np.flatnonzero(gaps==0.)
        if not len(k):break
        lifted=now[k]+blend*(target[k]-now[k])
        axis,g=separating(lifted,np.tile(np.arange(5),(len(k),1)),np.arange(len(k)))
        good=g>max(1.e-5,o.margin*.24)
        answer[k[good]]=axis[good]
        gaps[k[good]]=g[good]
    return answer,np.minimum(.56*gaps,o.margin)

def event(X):
    a,b,x,y,z=X.transpose(1,0,2)
    e=b-a;u=y-x;v=z-x
    h=x-a
    den=dot(e,np.cross(u,v))
    den=np.where(abs(den)>1.e-14,den,1.e-14)
    t=dot(h,np.cross(u,v))/den
    B=-dot(e,np.cross(h,v))/den
    C=-dot(e,np.cross(u,h))/den
    return np.stack([1.-t,t,1.-B-C,B,C],1)
def add_witness(C,q,r,iv,active):
    s=C.s;o=C.o
    if len(r):
        material=s.b[iv].copy()
        material-=material.mean(1,keepdims=True)
        frame=s.R[r[:,None],iv].mean(1)
        ref=material@frame.transpose(0,2,1)
        now=q[r[:,None],iv].copy()
        now-=now.mean(1,keepdims=True)
        # Continue toward the local affine patch up to the first contact
        # boundary. At that event use the barycentric material point itself,
        # so the entire face need not slide to meet one fingertip.
        low=np.zeros(len(r));high=np.ones(len(r))
        for power in range(18):
            t=(low+high)*.5
            val=event(now+(ref-now)*t[:,None,None])
            inside=(val.min(1)>=0.)
            low=np.where(inside,t,low)
            high=np.where(inside,high,t)
        y=now+(ref-now)*low[:,None,None]
        v=event(y)
        end=np.argmin(v,axis=1)
        v=np.clip(v,0.,1.)
        v[:,:2]/=v[:,:2].sum(1,keepdims=True).clip(.01)
        v[:,2:]/=v[:,2:].sum(1,keepdims=True).clip(.01)
        v[:,:2]*=-1.
        a,b,x,h,z=y.transpose(1,0,2)
        g=np.cross(h-x,z-x)
        for k,edge in enumerate((z-h,x-z,h-x),2):
            mask=end==k
            g[mask]=np.cross((b-a)[mask],edge[mask])
        axis=norm(g)
        limit=np.einsum('bvc,bv,bc->b',ref-now,v,axis)
        axis*=np.sign(limit)[:,None]
        grad=v[...,None]*axis[:,None]
        for row,i,a0,b0 in zip(r,iv,grad,abs(limit)):
            if b0<1.e-8:continue
            key=tuple([row,*i])
            if key not in active:active[key]=[]
            if all(length((a0-v0).reshape(-1))>.045 for v0 in active[key]):
                active[key].append(a0)
            elif active[key]:
                # Refresh the nearest plane, retaining only distinct supporting directions.
                near=np.argmin([length((a0-v0).reshape(-1))for v0 in active[key]])
                active[key][near]=a0
    if not active:return
    keys=np.array([k for k in active for _ in active[k]])
    r=keys[:,0];ids=keys[:,1:]
    g=np.asarray([x for k in active for x in active[k]])
    bound=o.margin-(s.q[r[:,None],ids]*g).sum((1,2))
    v=(q[r[:,None],ids]*g).sum((1,2))-o.margin
    _,seq=np.unique(ids,axis=0,return_inverse=True)
    pick=strongest(r,seq.ravel(),v,6)
    C.add(r[pick],ids[pick],g[pick],bound[pick],.5)
def add_hits(C,q,r,iv,active):
    s=C.s;o=C.o
    if len(r):
        sel=np.array([tuple(t)not in active for t in np.column_stack([r,iv])])
        r=r[sel];iv=iv[sel]
    if len(r):
        axes,margins=contact_planes(s,q,r,iv,o)
        for u,I,n,g in zip(r,iv,axes,margins):
            if g>0:active[tuple([u,*I])]=(n,g)
    if not active:return
    key=np.array(list(active))
    r=key[:,0];iv=key[:,1:]
    axes=np.array([v[0]for v in active.values()])
    gaps=np.array([v[1]for v in active.values()])
    # Each endpoint must lie on the opposite side of all three face corners.
    left=iv[:,[0,0,0,1,1,1]].ravel();right=iv[:,[2,3,4,2,3,4]].ravel()
    row=np.repeat(r,6)
    n=axes.repeat(6,axis=0)
    bound=dot(s.q[row,left]-s.q[row,right],n)+np.repeat(gaps,6)
    v=dot(q[row,right]-q[row,left],n)-np.repeat(gaps,6)
    _,t=np.unique(np.c_[left,right],axis=0,return_inverse=True)
    select=np.flatnonzero((bound>-.10)|(v<.06))
    ids=select[strongest(row[select],t.ravel()[select],v[select],7)]
    C.add(row[ids],np.stack([left[ids],right[ids]],1),np.stack([-n[ids],n[ids]],1),bound[ids],.4)

def fit(p,s,o,verbose=False):
    H,S=covariance(p,s,o)
    d=s.delta.copy();q=apply(s,d)
    af=set();ah={};ag=set();am=set()
    best=None;value=1.e12
    start=time.monotonic()
    for loop in range(o.rounds+1):
        C=Rows(s,H,S,o)
        P=add_area(C,q,af)
        if o.edge:add_lengths(C,q,ag)
        if o.drive:add_travel(C,q,am)
        r,iv=scan(q,s.surf,np.arange(len(q)))
        cut=length(s.b[iv[:,:2]].mean(1)-s.b[iv[:,2:]].mean(1))<o.bound
        r=r[cut];iv=iv[cut]
        dmax=length(q-s.q).max()
        loss=len(r)+3.*len(np.unique(r))+.45*(P<0).sum()+.03*(P<.035).sum()+5.*max(0.,o.minsafe-P.min())+max(0.,dmax-o.cap)*1.8+.015*dmax
        if loss<value:value=loss;best=d.copy()
        if verbose:print(' ',loop,'cuts',len(r),len(np.unique(r)),'inv',int((P<0).sum()),'min',round(float(P.min()),3),
                         'mm',round(float(dmax),3),'active',len(af),len(ah),'elapsed',round(time.monotonic()-start,1),flush=True)
        if loop>=o.rounds or (not len(r)and P.min()>o.minsafe and (not o.drive or dmax<o.cap+.007)):break
        add=add_witness if o.witness else add_hits
        if loop>=o.contact:add(C,q,r,iv,ah)
        if not C.data:
            if len(r):add(C,q,r,iv,ah)
            if not C.data:break
        nxt=C.solve()
        if not np.isfinite(nxt).all():break
        step=1. if loop<2 else o.drop
        d=d+step*(nxt-d)
        q=apply(s,d)
        if np.max(length(q-s.q))>3.5:break
    return best

def solve_one(p,idx,o,verbose=False):
    s=training(p,idx,o)
    print('solve',p.name,idx,'patch',len(s.b),'rows',len(s.q),'hot',len(s.hot),flush=True)
    d=fit(p,s,o,verbose)
    part=stats(s,apply(s,d))
    film=np.max(length((p.F[p.dense:]@d.reshape(len(d),-1)).reshape(-1,3)))
    print('final',idx,'cuts',part['hits'],'inv',part['inv'],'min',round(part['minP'],3),'film',round(float(film),5),
          'peak shape',round(float(length(d).max()),4),flush=True)
    return s,d
if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('--clusters',nargs='+',type=int)
    parser.add_argument('--verbose',action='store_true')
    parser.add_argument('--settings',default='{}')
    parser.add_argument('--label',default='')
    cfg=parser.parse_args()
    for who in cfg.who:
        for side in cfg.sides:
            p=read(who,side)
            for idx in (cfg.clusters if cfg.clusters else range(len(clusters(p)))):
                s,d=solve_one(p,idx,settings(**json.loads(cfg.settings)),cfg.verbose)
                if cfg.label:np.savez(OUT/f'{p.name}-{cfg.label}-{idx}.npz',ids=s.ids,d=d)
                del s,d
            del p
            gc.collect()
