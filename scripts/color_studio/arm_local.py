"""Fit smooth, compactly supported pose corrections from skin contacts.

Each basis function lives on mirrored joint geometry. There are no clip
identities, clock values, previous states or bone lengths in the fit.
"""
from studio import *
from cycle_eval import Reader,source_directory
from arm_field import controls,read,response
from arm_costs import skew,left_jacobian
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from scipy import sparse as sp
import time,argparse

def weights():
    return np.repeat([.71,.68,.51,.39,.41,.28,.27,.41,.43,.29,.26,.27,.33,.35,.4,.32,.27],3)
def radial(distance):
    t=np.maximum(1.-distance,0.)
    return t**4*(1.+4.*distance)
def matrix(poses,centers,width,keep=0.):
    block=max(180,min(3800,1600000//len(centers)))
    data=[]
    for lo in range(0,len(poses),block):
        d=cdist(poses[lo:lo+block],centers)
        col=radial(d/width)
        if keep:col[col<keep]=0.
        data.append(sp.csr_matrix(col))
    return sp.vstack(data,format='csr')

def evaluate(x,g,rule):
    profile=np.array(rule['map'],float)
    metric=np.array(rule['metric'])
    u=x.reshape(-1,len(metric))*metric
    k=matrix(u,profile[:,5:],profile[:,4])
    r=(k@profile[:,:4]).reshape(*x.shape[:2],4)
    if rule.get('gate'):r*=g[...,None]
    if rule.get('cap'):
        cap=rule['cap']
        r=cap*np.tanh(r/cap)
    return r

def history(a,files):
    records=[]
    for f in files:
        file=W/'work'/f/(a.who+'-envelope.npz')
        with np.load(file)as z:records.append({k:z[k]for k in ('J','depth','wt','guide','rows','role')})
    ids=np.repeat(np.arange(len(records)),[len(z['rows'])for z in records])
    values={k:np.concatenate([d[k]for d in records])for k in records[0]}
    values['order']=len(records)-ids-1
    return values

def choose(x,y,wall,prev,o,extra=None):
    # Cover distinct contact configurations and sample both shoulders of
    # each return to free space. The final coefficients act on the geometry.
    J=wall['J'];rows=wall['rows'];depth=wall['depth']
    mag=np.linalg.norm(J,axis=2)
    desire=depth+o.edge-np.sum(J*(y[rows]-wall['guide']),axis=(1,2))
    priority=(np.maximum(desire,0.)+1.)*np.maximum(wall['wt'],.03)
    priority*=o.memory**wall['order']
    weight=mag/np.maximum(80,mag.max(1,keepdims=True))
    impact=np.zeros(y.shape[:2])
    for k in (0,1):np.maximum.at(impact[:,k],rows,weight[:,k]*priority)
    if extra is not None:impact=np.maximum(impact,extra)
    if o.trail:
        following=np.argsort(prev)
        v=impact.copy()
        for i in range(o.trail):
            v=.62*np.maximum(v[prev],v[following])
            impact=np.maximum(impact,v)
    h=impact.reshape(-1)
    ids=np.flatnonzero(h>o.min_strength)
    if not len(ids):raise ValueError('no active poses')
    label=h[ids].copy()
    centers=[]
    pts=x[ids]
    for i in range(o.count):
        k=np.argmax(label)
        if label[k]<0.:break
        centers.append(ids[k])
        d=cdist(pts,pts[k:k+1]).ravel()
        label[d<o.stride]=-1.
        label[(d>=o.stride)&(d<1.65*o.stride)]*=.56
    idx=np.asarray(centers)
    width=np.full(len(idx),o.radius)
    print('candidates',len(ids),'chosen',len(idx),'min strength',round(h[idx].min(),4),flush=True)
    return idx,width

def observations(a,r,bank,Y,cached,active,o):
    # First derivative of elbow, wrist and palm travel under an exponential
    # upper-arm rotation followed by the forearm's carried hinge axis.
    parts=[]
    for j in range(0,len(active),800):
        rows=active[j:j+800]
        m=r.matrices(rows);base=bank.matrices(rows)
        x,g,A,E,H,P,axis,R=controls(a,m)
        _,_,_,e,h,p,_,_=controls(a,base)
        if cached is not None:assert np.max(abs(cached[rows]-x))<2.e-5
        sign=np.array([1.,-1.])[None,:,None,None]
        theta=(R@Y[rows,:,:3,None])[...,0]*sign[...,0]
        jac=left_jacobian(theta)@R*sign
        hinge=(rotvec(theta)@axis[...,None])[...,0]
        B=[]
        for v,bias in [(e,.85),(h,.66),(p,.62)]:
            b=np.concatenate([skew(v-A)@jac,np.cross(hinge,v-e)[...,None]],axis=3)
            if o.flow:b=R.transpose(0,1,3,2)@b
            B.append(bias*b)
        B.append(np.broadcast_to(o.lever*np.eye(4),(len(rows),2,4,4)))
        parts.append(np.concatenate(B,2))
    return np.concatenate(parts)

def design(K,J,rows):
    # For observation i, differentiate separation wrt both arms at rows[i].
    # J maps one 2x4 pair of angular increments into millimetres.
    cols=K.shape[1]
    result=None
    for j in range(2):
        q=K[2*rows+j].tocoo()
        data=J[q.row,j]*q.data[:,None]
        block=sp.coo_matrix((data.ravel(),(np.repeat(q.row,4),(4*q.col[:,None]+np.arange(4)).ravel())),shape=(len(rows),cols*4)).tocsr()
        result=block if result is None else result+block
    result.eliminate_zeros()
    return result

class Travel:
    def __init__(self,A,B):
        self.A,self.B=A,B
    def __matmul__(self,u):
        d=self.A@u.reshape(-1,4)
        return np.einsum('nij,nj->ni',self.B,d)

def compact(K,basis,rows,prev,o):
    # Factor the temporal Sobolev norm without ever expanding the 13x4
    # blocks for every nonzero. The clock is cyclic within each clip.
    A=K[(rows[:,None]*2+np.arange(2)).ravel()].tocsr()
    B=basis.reshape(len(rows)*2,-1,4)
    lut=np.full(len(prev),len(rows),int);lut[rows]=np.arange(len(rows))
    C=A.shape[1]
    shape=(4*C,4*C)
    pad=sp.vstack([A,sp.csr_matrix((2,C))],format='csr')
    vec=np.concatenate([B,np.zeros((2,B.shape[1],4))])
    W=sp.csr_matrix(shape)
    AT=A.T.tocsr()
    print('factoring',A.shape,A.nnz,flush=True)
    for lag,(links,weight) in enumerate([(rows,o.shift+2*o.speed+6*o.acc),
            (prev[rows],-o.speed-4*o.acc),(prev[prev[rows]],o.acc)]):
        if weight==0.:continue
        index=(lut[links,None]*2+np.arange(2)).ravel()
        G=pad[index].tocsr()
        H=(B.transpose(0,2,1)@vec[index])*weight
        k=np.repeat(np.arange(len(B)),np.diff(G.indptr))
        blocks=[[None]*4 for _ in range(4)]
        for i in range(4):
            for j in range(i if lag==0 else 0,4):
                v=sp.csr_matrix((G.data*H[k,i,j],G.indices,G.indptr),shape=G.shape,copy=False)
                blocks[i][j]=AT@v
                if not lag:blocks[j][i]=blocks[i][j]
        P=sp.bmat(blocks,format='csr')
        W=W+P
        if lag:W=W+P.T
    c=np.arange(4*C).reshape(4,C).T.ravel()
    Q=W[c][:,c]+sp.eye(4*C,format='csr')*o.ridge
    print('quadratic form',Q.shape,Q.nnz,flush=True)
    return Q,Travel(A,B)

def regularizer(K,basis,rows,prev,o):
    if not o.literal:return compact(K,basis,rows,prev,o)
    # Build a quadratic penalty on displacement, speed and acceleration.
    K=K[(rows[:,None]*2+np.arange(2)).ravel()].tocsr()
    width=basis.shape[2]
    ii=np.repeat(np.arange(K.shape[0]),np.diff(K.indptr))
    X=sp.bsr_matrix((basis.reshape(-1,width,4)[ii]*K.data[:,None,None],
        K.indices,K.indptr),shape=(K.shape[0]*width,K.shape[1]*4)).tocsr()
    X.eliminate_zeros()
    lut=np.full(len(prev),len(rows),int)
    lut[rows]=np.arange(len(rows))
    left=lut[prev[rows]];right=lut[np.argsort(prev)[rows]]
    # Include incoming and outgoing links to nearby poses with zero basis.
    shape=(len(rows)*2*width,K.shape[1]*4)
    Z=sp.csr_matrix((2*width,shape[1]))
    padded=sp.vstack([X,Z],format='csr')
    def at(i):return padded[(i[:,None]*2*width+np.arange(2*width)).ravel()]
    L=at(left);R=at(right)
    Q=X.T@X*o.shift
    for A,c in [(X-L,o.speed*.5),(X-R,o.speed*.5),(L+R-X*2.,o.acc)]:
        if c:Q=Q+(A.T@A)*c
    Q=Q.tocsr()+sp.eye(shape[1],format='csr')*o.ridge
    print('smoothness',basis.shape,K.nnz,X.nnz,Q.nnz,flush=True)
    return Q,X

def solve(Q,C,gap,W,o,linear=None,peak=None,initial=None):
    # Scale columns by their plausible travel before solving. All separation
    # inequalities are one-sided: clearing one contact need not create another.
    v=1./np.sqrt(Q.diagonal()+np.asarray(C.power(2).T@W))
    D=sp.diags(v)
    T=(C@D).tocsr();TT=T.T.tocsr();R=(D@Q@D).tocsr()
    temporal=peak(D) if peak is not None else None
    linear=np.zeros(C.shape[1])if linear is None else linear*v
    def fun(z):
        q=R@z
        x=np.maximum(gap-T@z,0.)
        loss=x@((x*W))+(q+2.*linear)@z
        grad=q+linear-TT@(W*x)
        if temporal is not None:
            val,ds=temporal(z)
            loss+=val;grad+=ds
        return .5*loss,grad
    z=np.zeros(C.shape[1]) if initial is None else initial/v
    t=time.monotonic()
    for i in range(o.steps):
        res=minimize(fun,z,jac=True,method='L-BFGS-B',options={'maxiter':o.iters,'maxcor':18,'ftol':1.e-11,'gtol':2.e-8})
        z=res.x
        deficit=gap-T@z
        print(i,'loss',round(res.fun,3),'remaining >edge/0',int(sum(deficit>o.edge)),int(sum(deficit>0.)),
              'sec',round(time.monotonic()-t,1),flush=True)
        if res.success:break
    return v*z

def load_cache(a,o):
    bank=Reader(a,o.bank)
    X,Y=[np.load(source_directory(o.bank)/(a.who+'-'+k+'.npy')).astype(float)for k in ('x','y')]
    return bank,X,Y

def run(a,o):
    begin=time.monotonic()
    source=Reader(a,o.source)
    bank,X,Y=load_cache(a,o)
    params=read(a,o.field)
    import arm_guard
    wall=arm_guard.overlay(a,history(a,o.envelope),o)
    prev=source.adjacent()
    metric=weights()
    x=X.reshape(-1,len(metric))*metric
    import arm_flow
    delta=arm_flow.target(a,bank,o) if o.flow else None
    extra=arm_flow.priorities(delta,prev,o) if o.flow and o.peaks else None
    centers,width=choose(x,Y,wall,prev,o,extra)
    K=matrix(x,x[centers],width,keep=.00032)
    active=np.unique(K.nonzero()[0]//2)
    print(a.who,'basis active',len(active),K.shape,K.nnz,flush=True)
    motion=observations(a,source,bank,Y,X,active,o)
    Q,P=regularizer(K,motion,active,prev,o)
    rows=wall['rows']
    J=wall['J']
    b=np.minimum(o.depth,wall['depth'])+o.edge-np.sum(J*(Y[rows]-wall['guide']),axis=(1,2))
    C=design(K,J,rows)
    strength=np.linalg.norm(J,axis=(1,2))
    w=wall['wt']*o.memory**wall['order']*np.minimum(1.,(strength/o.floor)**2)
    repeat=np.bincount(rows)[rows]
    w*=o.press*(.4+.6/np.sqrt(repeat))
    h=arm_flow.gradient(K,motion,active,delta,prev,o) if o.flow else None
    if o.guard:
        grow,G,d=arm_guard.axilla(a,bank,active,Y,o)
        PC=design(K,G,grow)
        C2=sp.vstack([C,PC],format='csr')
        w2=np.r_[w,np.full(len(d),o.guard)]
        u=solve(Q,C2,np.r_[b,d],w2,o,h)
        err=d-PC@u
        print('compression above allowance',int(np.sum(err>1.)),round(err.max(),3),flush=True)
    else:u=solve(Q,C,b,w,o,h)
    if o.peak_weight:
        from arm_peak import normguard
        if not o.guard or not o.flow:raise ValueError('use with arm guard and relative acceleration')
        for k in range(o.rounds):
            peak=normguard(K,motion,active,delta,prev,u,o.peak_mm,o.peak_weight,o.peak_count)
            if peak is None:break
            u=solve(Q,C2,np.r_[b,d],w2,o,h,peak,u)
    print('unmet by region',[(name,int(np.sum((b-C@u>o.edge)&(wall['role']==name))))for name in np.unique(wall['role']) if np.any((b-C@u>o.edge)&(wall['role']==name))],flush=True)
    value=u.reshape(-1,4)
    shift=(K@value).reshape(Y.shape)
    travel=(P@u).reshape(len(active),2,-1)
    full=np.zeros((*Y.shape[:2],travel.shape[-1]))
    full[active]=travel
    if o.flow:arm_flow.report(delta,full,prev)
    def pct(z):return np.percentile(np.linalg.norm(z,axis=-1),[95,99.9,100]).round(2)
    print('coef',pct(value),'swing deg',pct(shift*57.296),'step',pct(full-full[prev]),'acc',pct(full+full[prev[prev]]-2*full[prev]),flush=True)
    print('max motion mm',pct(travel[:,:,:9]),'elapsed',round(time.monotonic()-begin,2),flush=True)
    data=np.column_stack([value,width,x[centers]])
    layer=dict(metric=metric.tolist(),cap=o.cap,map=data.tolist())
    assert np.isfinite(data).all()
    params.setdefault('settle',[]).append(layer)
    path=W/'work'/o.dest
    path.mkdir(exist_ok=True,parents=True)
    out=path/(a.who+'-arms.json')
    assert not out.exists()
    out.write_text(json.dumps(params,allow_nan=False,separators=(',',':')))
    np.savez(path/(a.who+'-fit.npz'),centers=centers,cost=b,after=b-C@u,value=value,shift=shift.astype('f'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest')
    p.add_argument('--who',choices=PAIR,default='mr-color')
    p.add_argument('--source',default='march118');p.add_argument('--bank',default='set119')
    p.add_argument('--field',default='soft108')
    p.add_argument('--envelope',nargs='+',required=True)
    p.add_argument('--literal',action='store_true')
    for k,v in dict(radius=.50,stride=.168,trail=4,memory=.65,min_strength=.97,count=850,
                    press=2.,edge=4.26,depth=84.,floor=73.,lever=117.,shift=.00074,rounds=1,peak_weight=0.,peak_mm=16.,peak_count=3200,
                    speed=.145,acc=1.32,ridge=284.,steps=2,iters=380,cap=.33).items():
        p.add_argument('--'+k.replace('_','-'),type=type(v),default=v)
    import arm_flow
    arm_flow.arguments(p)
    import arm_guard
    arm_guard.add(p)
    o=p.parse_args()
    run(Model(o.who,'trial52',weld=False),o)
