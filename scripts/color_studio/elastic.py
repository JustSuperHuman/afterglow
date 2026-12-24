"""Material-coordinate elastic contact repair, with no new playback dependencies.

Minimize surface bending plus stretch over a bank of poses. Instead of moving
one key or solving a per-frame cache, constrain the actual skinned points.
Use a sparse thin-plate operator on the sampled material patch and a covariance
in the existing response basis. Non-contact areas remain unchanged at rest.
"""
from clearance import *
from bend_view import ready
from scipy.sparse.linalg import splu
from scipy.optimize import minimize
from motion import helper_rotations
from fit import apply_patch
import json
from contextlib import nullcontext
try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits=lambda *a,**k:nullcontext()

def maps(a,m,ids):
    j=a.first[ids]
    return dual_skin(tensor(m[...,:3,:]),tensor(quat(m[...,:3,:3])),
            torch.as_tensor(a.J[j].astype(np.int64),device=DEFAULT_DEVICE),tensor(a.W[j]),tensor(a.D[j]))[...,:3]

def normal(a,ids,faces,m,w,F,delta,weights=None):
    # Changes to the existing custom normals, evaluated on the moved skin.
    # Preserve the artist's neutral offset and its split at tangent seams.
    sel=np.where(np.abs(delta).max((0,2))>.0003)[0]
    if not len(sel):return np.zeros_like(delta)
    valid=np.zeros(len(ids),bool);valid[sel]=True
    for _ in range(2):
        valid[np.unique(faces[valid[faces].any(1)])]=True
    lut=np.full(len(ids),-1);lut[valid]=np.arange(valid.sum())
    f=lut[faces[valid[faces].all(1)]]
    # Ignore the outermost ring where the surface is truncated.
    tri=torch.as_tensor(f.astype(np.int64),device=DEFAULT_DEVICE)
    i,j,k=tri.T
    def geometric(q):
        cr=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
        acc=torch.zeros_like(q)
        for v in [i,j,k]:acc.index_add_(1,v,cr)
        return unit(acc)
    block=Skin(a,ids[valid],normals=False)
    result=[]
    for l in range(0,len(m),32):
        rows=slice(l,l+32)
        q=block.evaluate(m[rows],w[rows],False)[0]*1000.
        R=maps(a,m[rows],ids[valid])
        dx=(tensor(F[rows])@tensor(delta[:,valid].reshape(len(delta),-1))).view(len(q),-1,3)
        alt=q+mul3(R,dx)
        M=R.transpose(-1,-2)
        inverse=torch.linalg.solve(M@R+torch.eye(3,device=DEFAULT_DEVICE)*.003,M)
        dn=unit(mul3(inverse,geometric(alt)))-unit(mul3(inverse,geometric(q)))
        result.append(to_np(dn).reshape(len(q),-1))
    response=np.concatenate(result)
    factor=np.ones(len(F)) if weights is None else weights
    A=F.T*factor[None]
    fit=np.linalg.solve(A@F+np.eye(F.shape[1])*.047,A)
    out=np.zeros_like(delta)
    out[:,valid]=(fit@response).reshape(len(delta),-1,3)
    return out

def collection(a,group,side,wide=False):
    p=Patch(a,group,side)
    if group=='Pelvis' and wide:
        y=a.p[:,1]-a.hy
        use=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
        mask=step((y+.384)/.120)*step((.348-y)/.122)*use
        ids=np.where(use & (y>-.405)&(y<.365))[0]
        p.ix=ids;p.mask=mask[ids]
        p.n=len(ids);p.p=1000.*a.p[ids]
        lut=np.full(len(use),-1);lut[ids]=np.arange(p.n)
        f=lut[a.f]
        p.faces=f[(f>=0).all(1)]
    return p

def surface_energy(X,surf,mask,stretch,bend):
    i,j=surf.edges.T
    d=np.linalg.norm(X[i]-X[j],axis=1)
    N=len(X)
    # The stretch penalty gives short edges a higher relative stiffness.
    # For the second derivative clamp valence and avoid singular cotangents
    # on needle triangles in the source rig.
    length=d.clip(.85,12.)
    wt=1./length
    U=sparse.csr_matrix((wt,(i,j)),shape=(N,N))
    U=U+U.T
    S=U.sum(1).A1
    L=sparse.diags(S)-U
    norm=sparse.diags(1./S.clip(.01))@L
    pin=(1./np.clip(mask,.00002,1.))**2
    return (sparse.diags(pin)+stretch*L+bend*(norm.T@norm)).tocsc()

def relax(a,p,m,f):
    # Relax only the immediate chain that folds, leaving global pose alone.
    if p.group=='Pelvis':
        joints=['LeftUpLeg','RightUpLeg','Spine','Spine1']
    elif p.group=='Shoulder':
        joints=list(p.bones[1:3])
    else:
        joints=([p.bones[1]] if p.group=='Toes' else [])+[p.bones[2]]
    bones=set(a.idx[s] for s in getattr(p,'relax',joints))
    x=m.copy()
    for i,j in enumerate(a.parents):
        if j<0:continue
        r=relative(m,i,j)
        if i in bones:
            v=Rotation.from_matrix(r).as_rotvec()
            r=Rotation.from_rotvec(f*v).as_matrix()
        R=x[:,j,:3,:3]@r
        x[:,i,:3,:3]=R
        x[:,i,:3,3]=position(x[:,j],a.jp[i])-R@a.jp[i]
    return helper_rotations(a,x,{k:v for k,v in a.profile.items() if k!='Thumb'},copy=False)

def diverse(F,k):
    x=np.asarray(F)
    d=np.full(len(x),1.e10)
    sel=[int(np.argmax((x*x).sum(1)))]
    for i in range(k-1):
        d=np.minimum(d,((x-x[sel[-1]])**2).sum(1))
        if d.max()<1.e-9:break
        sel.append(int(np.argmax(d)))
    return np.array(sel)

def prior(F,ridge=.01,weight=None):
    if weight is None:weight=np.ones(len(F))
    cov=(F.T*weight[None])@F/weight.sum()+np.eye(F.shape[1])*ridge
    return np.linalg.inv(cov)

def sample(q,ar,index):
    return q[ar[:,None],index]

def current(a,p,m,w):
    s=Skin(a,p.ix,normals=False)
    return np.concatenate([to_np(s.evaluate(m[i:i+36],w[i:i+36],False)[0])*1000. for i in range(0,len(m),36)])

def distance_planes(a,p,mm,ww,surf,q,steps=(.975,.92,.84,.70,.48,.21,0.)):
    need=np.arange(len(mm))
    safe=q.copy()
    scales=np.ones(len(mm))
    for amount in steps:
        if not len(need):break
        m=relax(a,p,mm[need],amount)
        w=np.stack([a.weights(t)for t in m])
        g=current(a,p,m,w)
        safe[need]=g
        scales[need]=amount
        rows,_=scan(g,surf,np.arange(len(g)))
        need=need[np.unique(rows)]
    print('reference',np.unique(scales,return_counts=True),'remaining',len(need),flush=True)
    return safe

class Contact:
    """Dual optimization. Solve only at the points participating in constraints."""
    def __init__(self,a,p,surf,m,w,F,cinv,opt):
        self.op=surface_energy(p.p,surf,p.mask,opt.stretch,opt.bend)
        self.factor=splu(self.op)
        self.m=m;self.cols=p.cols;self.p=p
        self.R=to_np(maps(a,m,p.ix)).astype('f')
        self.F=F
        self.H=cinv
        self.K=F@cinv@F.T
        self.data=[]
        self.scale=opt.tol
        self.dual=None
        self.memo={}
        self.maxiter=opt.iters
    def response(self,v):
        change=np.einsum('kr,rvc->kvc',self.H@self.F.T,v,optimize=True)
        return change
    def add(self,rows,iv,q,ref,margin):
        axis,gap=separating(ref,iv,rows)
        good=gap>.00008
        if np.count_nonzero(~good):print('no separating plane',np.count_nonzero(~good),flush=True)
        iv,rows,axis,gap=iv[good],rows[good],axis[good],gap[good]
        if not len(iv):return 0
        pts=q[rows[:,None],iv]
        s=(pts*axis[:,None,:]).sum(2)
        I=np.array([0,0,0,1,1,1]);J=np.array([2,3,4,2,3,4])
        c=np.minimum(gap*.62,margin)
        b=(s[:,I]-s[:,J]+c[:,None]).ravel()
        self.data.append((rows.repeat(6),iv[:,I].ravel(),iv[:,J].ravel(),np.repeat(axis,6,axis=0),b))
        return len(b)
    def solve(self):
        row,i,j,n,b=[np.concatenate(x)for x in zip(*self.data)]
        # Cache the inverse only at the active sites. Everything else is
        # solved in one sparse back substitution on the converged forces.
        ids,idx=np.unique(np.r_[i,j],return_inverse=True)
        u,v=idx.reshape(2,-1)
        size=len(ids)
        missing=np.asarray([z for z in ids if z not in self.memo],int)
        for l in range(0,len(missing),16):
            K=missing[l:l+16]
            rhs=np.zeros((self.p.n,len(K)))
            rhs[K,np.arange(len(K))]=1.
            Y=self.factor.solve(rhs)
            for z,col in zip(K,Y.T):
                self.memo[z]=col.copy()
        G=np.array([self.memo[z][ids]for z in ids])
        terms=np.c_[-np.einsum('ij,ijk->ik',n,self.R[row,i]),np.einsum('ij,ijk->ik',n,self.R[row,j])]
        ix=np.c_[row*size+u,row*size+v]
        A=sparse.csr_matrix((terms.ravel(),((ix[...,None]*3+np.arange(3)).ravel()),np.arange(len(row)+1)*6),shape=(len(row),len(self.m)*size*3))
        diag=self.K[row,row]*(G[u,u]*(terms[:,:3]**2).sum(1)+G[v,v]*(terms[:,3:]**2).sum(1)+2*G[u,v]*(terms[:,:3]*terms[:,3:]).sum(1))
        ridge=np.maximum(1.e-11,diag*self.scale)
        P=1./np.sqrt(np.maximum(diag,1.e-10))
        if getattr(self,'factored',False) and 2.*self.F.shape[1]<len(self.m):
            # H acts on the low-dimensional control basis. Contract that
            # basis first so time and storage grow linearly in pose count.
            projection=self.H@self.F.T
            def recover(x):
                f=(A.T@x).reshape(len(self.m),size*3)
                low=(projection@f).reshape(-1,size,3)
                result=(low.transpose(0,2,1)@G).transpose(0,2,1).reshape(len(projection),-1)
                return (self.F@result).ravel()
        elif DEFAULT_DEVICE=='cuda' and size>380:
            # Keep the Schur complement as a pair of factored products.
            # Use FP64 for overlapping constraints on very short segments.
            cK=torch.as_tensor(self.K,dtype=torch.float64,device='cuda')
            cG=torch.as_tensor(G,dtype=torch.float64,device='cuda')
            def recover(x):
                f=(A.T@x).reshape(len(self.m),size*3)
                t=torch.as_tensor(f,device='cuda',dtype=torch.float64)
                low=(cK@t).view(len(self.m),size,3)
                out=(low.transpose(1,2)@cG).transpose(1,2).contiguous()
                return out.cpu().numpy().ravel()
        else:
            def recover(x):
                f=(A.T@x).reshape(len(self.m),size*3)
                low=(self.K@f).reshape(len(self.m),size,3)
                return (low.transpose(0,2,1)@G).transpose(0,2,1).ravel()
        def objective(y):
            x=P*y
            h=A@recover(x)+ridge*x
            return x@(.5*h-b),P*(h-b)
        y0=np.zeros(len(b))
        if self.dual is not None:y0[:len(self.dual)]=self.dual/P[:len(self.dual)]
        res=minimize(objective,y0,jac=True,method='L-BFGS-B',bounds=[(0.,None)]*len(b),options=dict(maxiter=self.maxiter,maxcor=10,ftol=1.e-11,gtol=.00007))
        self.dual=res.x*P
        deficit=b-A@recover(self.dual)
        print('limits',len(b),'sites',size,'iterations',res.nit,'residual mm',round(float(deficit.max()),4),flush=True)
        f=(A.T@self.dual).reshape(len(self.m),size,3)
        B=self.response(f)
        result=np.zeros((self.p.n,3*len(B)))
        result[ids]=B.transpose(1,0,2).reshape(size,-1)
        y=np.concatenate([self.factor.solve(result[:,t:t+12])for t in range(0,result.shape[1],12)],axis=1)
        return np.ascontiguousarray(y.reshape(self.p.n,len(B),3).transpose(1,0,2),'f')
    def apply(self,q,d):
        dx=(self.F@d.reshape(len(d),-1)).reshape(q.shape)
        return q+np.einsum('rijk,rik->rij',self.R,dx).astype('f')

def stage_patch(a,p,m,w,rows,opt,folder):
    # Work on a cleanly bounded anatomical volume, and let three approach rings
    # participate in the regularizer even if their points cannot be moved.
    if p.group in ['Elbow','Knee']:
        base,tri=region(a,p.group,1 if p.side=='Left'else -1)
        lut=np.full(len(a.p),-1);lut[p.ix]=np.arange(p.n)
        fixed=lut[base]
        assert not np.any(fixed<0)
        surf=Surface(p.p,tri if np.array_equal(fixed,np.arange(len(base)))else fixed[tri])
        keep=np.zeros(p.n);keep[fixed]=1.
        p.mask*=keep
    else:
        surf=Surface(p.p,p.faces)
    full=Surface(p.p,p.faces)
    F=w[:,p.cols].astype(float)
    selected=np.unique(rows)
    if not len(selected):return
    print(a.who,p.id,'selected',len(selected),'of',len(m),flush=True)
    mm=m[selected];ww=w[selected]
    q=current(a,p,mm,ww)
    r,iv=scan(q,surf,np.arange(len(mm)))
    if opt.bound is not None:
        spans=np.linalg.norm(p.p[iv[:,:2]].mean(1)-p.p[iv[:,2:]].mean(1),axis=-1)
        invalid=np.unique(r[spans>opt.bound])
        if len(invalid):
            accept=np.setdiff1d(np.unique(r),invalid)
            print('excluding long-range contacts in',len(invalid),'frames',flush=True)
            q,mm,ww,selected=q[accept],mm[accept],ww[accept],selected[accept]
            r,iv=scan(q,surf,np.arange(len(mm)))
    if not len(r):
        print('already clean',flush=True)
        return
    print('contacts',len(r),'spans',np.percentile(np.linalg.norm(p.p[iv[:,:2]].mean(1)-p.p[iv[:,2:]].mean(1),axis=1),[0,50,100]),flush=True)
    safe=distance_planes(a,p,mm,ww,surf,q)
    K=prior(F,opt.ridge,weight=getattr(opt,'pose_weights',None))
    solver=Contact(a,p,full,mm,ww,F[selected],K,opt)
    d=None
    for k in range(opt.rounds):
        if not len(r):break
        if not solver.add(r,iv,q,safe,opt.margin):break
        d=solver.solve()
        new=solver.apply(q,d)
        r,iv=scan(new,surf,np.arange(len(mm)))
        print('step',k,'hits',len(r),'max shift',np.round(np.linalg.norm(new-q,axis=-1).max(),3),flush=True)
        if len(r)>5300 or (opt.maxshift and np.linalg.norm(new-q,axis=-1).max()>opt.maxshift):
            print('result outside allowed range, left unchanged',flush=True)
            return
    if d is None:return
    check=np.unique(np.r_[selected,diverse(F,98)])
    N=normal(a,p.ix,p.faces,m[check],w[check],F[check],d)
    used=(abs(d).max((0,2))>.00015)|(abs(N).max((0,2))>.0001)
    data=dict(ix=p.ix[used],rawIndex=a.first[p.ix[used]],names=p.names,p=d[:,used]*.001,n=N[:,used])
    file=folder/(opt.dest+'-'+p.id+'.npz')
    np.savez(file,**data)
    apply_patch(a,file)
    print('changes',int(used.sum()),'peak key',np.abs(d).max(),'normal',np.abs(N).max(),flush=True)
    val=current(a,p,mm,ww)
    print('final hits',len(scan(val,surf,np.arange(len(mm)))[0]),flush=True)

def select_movie(a,p,m,w,labels,movie,stride,limit):
    rows=np.array([i for i,s in enumerate(labels)if s.startswith(movie+'/')or s.startswith('intermediate/')])
    rows=rows[::stride]
    surf=Surface(p.p,p.faces)
    q=current(a,p,m[rows],w[rows])
    r,_=scan(q,surf,np.arange(len(rows)))
    if not len(r):return []
    counts=np.bincount(r,minlength=len(rows))
    hits=rows[np.unique(r)]
    if len(hits)<=limit:return hits
    F=w[hits][:,p.cols].astype(float)
    scores=np.sqrt(counts[counts>0])
    scores=scores/scores.max()
    d=np.full(len(hits),1.e10)
    ids=[int(np.argmax(scores))]
    for i in range(limit-1):
        d=np.minimum(d,((F-F[ids[-1]])**2).sum(1))
        u=d*(scores+.05)
        if u.max()<2.e-7:break
        ids.append(int(u.argmax()))
    return hits[ids]

def broad_rows(a,p,w,opt):
    tag=opt.study or opt.src
    study,step=('Hip',9) if p.group=='Pelvis' else ('Shoulder',5)
    file=W/'metrics'/f'{a.who}-{tag}-{opt.movie}-study-{study}-Left-{step}.json'
    key=p.id.replace('Pelvis','Hip').replace('Toes','Foot')
    data=json.loads(file.read_text())['areas'][key]['contacts']
    contacts=[v for s,v in data.items() if v['span']<=opt.span and v['span']>=opt.span_min and v['count']<=opt.maxcount]
    if not contacts:return []
    rows=np.array([v['row'] for v in contacts])
    X=w[rows][:,p.cols].astype(float)
    n=np.sqrt(np.array([v['count'] for v in contacts]))
    n=n/n.max()
    d=np.full(len(rows),1.e10)
    keys=[int(n.argmax())]
    for _ in range(min(len(rows),opt.extra)-1):
        d=np.minimum(d,((X-X[keys[-1]])**2).sum(1))
        score=d*(.18+n)
        if score.max()<2.e-7:break
        keys.append(int(score.argmax()))
    return rows[keys]

def run(opt):
    set_num_threads(9);torch.set_num_threads(4)
    for who in ([opt.who] if opt.who else PAIR):
        a,folder=start(who,opt.src,opt.dest)
        m,w,labels=bank(a,opt.movie)
        if opt.preserve:
            opt.pose_weights=np.array([opt.preserve if s.startswith(('palm2/','stage120/','intermediate/')) else 1.0 for s in labels])
        t=time.monotonic()
        for group in opt.groups:
            for side in (['']if group=='Pelvis'else opt.sides):
                p=collection(a,group,side,opt.wide)
                if group=='Toes' and opt.link:
                    ankle=Patch(a,'Ankle',side)
                    p.cols+=ankle.cols
                    p.names+=ankle.names
                if group in ('Elbow','Knee')and not opt.film:
                    file=W/'metrics'/f'{who}-{opt.src}-{opt.movie}-study-Elbow-Left-1.json'
                    info=json.loads(file.read_text())['areas'][p.id]
                    rows=[v['row']for v in info['contacts'].values()]
                else:
                    rows=select_movie(a,p,m,w,labels,opt.movie,opt.step,opt.limit) if opt.limit>0 else []
                    if opt.extra:
                        rows=np.unique(np.asarray(list(rows)+list(broad_rows(a,p,w,opt)),int))
                if not len(rows):
                    print(who,p.id,'clean',flush=True);continue
                with threadpool_limits(limits=1,user_api='blas'):
                    stage_patch(a,p,m,w,rows,opt,folder)
                print('elapsed',round(time.monotonic()-t,2),flush=True)
        del a
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('src')
    parser.add_argument('dest')
    parser.add_argument('--who',choices=PAIR)
    parser.add_argument('--movie',default='palm1')
    parser.add_argument('--groups',nargs='+',default=['Elbow','Knee'])
    parser.add_argument('--sides',nargs='+',default=SIDES)
    parser.add_argument('--ridge',type=float,default=.0075)
    parser.add_argument('--stretch',type=float,default=45.)
    parser.add_argument('--bend',type=float,default=970.)
    parser.add_argument('--tol',type=float,default=.0008)
    parser.add_argument('--margin',type=float,default=.52)
    parser.add_argument('--iters',type=int,default=340)
    parser.add_argument('--rounds',type=int,default=9)
    parser.add_argument('--step',type=int,default=6)
    parser.add_argument('--limit',type=int,default=10)
    parser.add_argument('--film',action='store_true')
    parser.add_argument('--study')
    parser.add_argument('--extra',type=int,default=0)
    parser.add_argument('--span',type=float,default=97.)
    parser.add_argument('--span-min',type=float,default=0.)
    parser.add_argument('--maxcount',type=int,default=610)
    parser.add_argument('--bound',type=float)
    parser.add_argument('--maxshift',type=float)

    parser.add_argument('--preserve',type=float,default=0.,help='Relative stiffness on the filmed exercise range')
    parser.add_argument('--wide',action='store_true')
    parser.add_argument('--link',action='store_true')
    run(parser.parse_args())
