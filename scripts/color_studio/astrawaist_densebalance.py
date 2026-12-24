"""Minimum-change shape correction by solving active contact planes in the dual.

All quantities are posed millimetres except the saved shape deltas, in metres.
The spatial regularizer and pose covariance are separable. This keeps a very
small active set of edge/triangle signs tractable across all of the rig keys.
"""
from astrawaist_denseclock import *
from astrawaist_densepack import publish_trial
from scipy import optimize,linalg

torch.set_num_threads(2)
set_num_threads(2)


def kernel(a,r,F,G,p,source,o):
    U=F.astype(float);V=G.astype(float)
    C=V.T@V/len(V)+o.hold*U.T@U/len(U)
    if o.stress:
        _,c,_=battery(a)
        B=c[:,controls(a)[1]].astype(float)
        C+=o.stress*(B.T@B)/len(B)
        if o.bank_anchors:
            A=B[o.bank_anchors]
            C+=o.bank_pin*(A.T@A)/len(A)
    if o.anchors:
        B=V[o.anchors]
        C+=o.pin*B.T@B/len(B)
    B=V[source]
    C+=.9*B.T@B/len(B)+np.eye(len(B.T))*o.ridge
    e,P=np.linalg.eigh(C)
    H=P/np.sqrt(e[None,:])
    left,right=p.edges.T
    weights=1./np.maximum(1.,p.L.numpy())
    W0=sparse.csr_matrix((weights,(left,right)),shape=(p.n,)*2)
    W0+=W0.T
    D=W0.sum(1).A1
    L=sparse.eye(p.n)-sparse.diags(1./D.clip(.001))@W0
    active=np.flatnonzero(p.active)
    top=(sparse.eye(p.n)+o.lap*(L.T@L)+o.lap*.12*(sparse.diags(D)-W0)).tocsc()[active][:,active]
    inv=np.zeros((p.n,p.n),float)
    inv[np.ix_(active,active)]=linalg.inv(top.toarray())
    return H,inv


def local_pose(a,p,cache,r,rows):
    s,base,after=cache
    old=[];cur=[];normals=[];rot=[]
    for k in range(0,len(rows),49):
        key=rows[k:k+49]
        m,c=read(a,r,key)
        mats=dual_skin(tensor(m[:,:,:3,:]),tensor(quat(m[:,:,:3,:3])),s.j,s.w,s.d)
        q0,n0=pose(s,base,tensor(c),mats)
        q1,n1=pose(s,after,tensor(c),mats)
        old.append(to_np(q0));cur.append(to_np(q1))
        normals.append(to_np(n1));rot.append(to_np(mats[...,:3]))
    p.original=np.concatenate(old).astype(float)
    p.q=np.concatenate(cur).astype(float)
    p.N=np.concatenate(normals).astype(float)
    p.R=np.concatenate(rot).astype(float)
    p.rows=rows
    p.ft=to_np(p.A)>.47
    p.et=to_np(p.L)>.72


def detect(p,q):
    return collect(q,p.surface,np.arange(len(q)))


def support_planes(p,q,ri,iv,o):
    if not len(ri):return []
    axis,gap=separating(q,iv,ri)
    safe,dist=separating(p.original,iv,ri)
    proj=np.einsum('ijk,ik->ij',q[ri[:,None],iv],safe)
    alt=proj[:,:2].max(1)-proj[:,2:].min(1)
    use=(dist>.00012)&(alt<o.reserve-gap)
    axis[use]=safe[use]
    target=np.full(len(gap),o.opening)
    if o.clear:
        # A previously cleared trial is feasible. Retain its sheet ordering
        # even if a local change of curvature makes a reversed axis cheaper.
        baseline,free=separating(p.q,iv,ri)
        feasible=free>.00002
        axis[feasible]=baseline[feasible]
        target[feasible]=np.minimum(o.opening,.76*free[feasible])
    # Store all endpoint inequalities in coordinates relative to the initial trial.
    result=[]
    for l,h in [(0,2),(0,3),(0,4),(1,2),(1,3),(1,4)]:
        x=iv[:,l];y=iv[:,h]
        diff=p.q[ri,y]-p.q[ri,x]
        v=target-np.sum(diff*axis,axis=1)
        ids=np.c_[x,y,x]
        grad=np.stack([-axis,axis,np.zeros_like(axis)],1)
        result.append((ri,ids,grad,v,np.full(len(v),o.slack)))
    return result


def orientation_planes(p,q,o):
    i,j,k=p.faces.T
    n=p.N[:,i]+p.N[:,j]+p.N[:,k]
    n/=np.linalg.norm(n,axis=2,keepdims=True).clip(1e-9)
    u=q[:,j]-q[:,i];v=q[:,k]-q[:,i]
    tri=np.cross(u,v)
    area=p.A.numpy()[None]
    b=np.sum(tri*n,axis=2)/area
    d=np.linalg.norm(tri,axis=2)/area
    count=[int(np.sum((b<x)&p.ft)) for x in (0.,.13)]
    count.append(int(np.sum((d<.1)&p.ft)))
    count.append(float(np.square(np.minimum(b[:,p.ft]-.07,0)).sum()))
    if not o.orient:return count,[]
    barrier=[]
    def add(ri,ids,grad,rhs,slack):
        base=p.q[ri[:,None],ids]
        x=q[ri[:,None],ids]
        corrected=rhs+np.sum((x-base)*grad,axis=(1,2))
        barrier.append((ri,ids,grad,corrected,np.full(len(ri),slack)))
    for x,target,slack in [(b,o.orient,o.shape_slack),(d,o.area,o.area_slack)]:
        if target<=0:continue
        hit=(x<target+.018)&p.ft
        if x is d and not getattr(o,'expand_inside',False):hit&=(b>.008)
        ri,ti=np.where(hit)
        if not len(ri):continue
        ids=p.faces[ti]
        if x is b:nr=n[ri,ti]
        else:nr=tri[ri,ti]/np.linalg.norm(tri[ri,ti],axis=1,keepdims=True).clip(1.e-7)
        nr=nr/p.A.numpy()[ti,None]
        gj=np.cross(v[ri,ti],nr);gk=np.cross(nr,u[ri,ti])
        grad=np.stack([-gj-gk,gj,gk],1)
        pressure=target-x[ri,ti]
        if getattr(o,'maintain',0.):
            healthy=((p.b0[ri,ti]>=0.) if x is b else (p.d0[ri,ti]>=.1))
            weight=np.where(healthy,o.maintain,1.)
            grad*=weight[:,None,None]
            pressure*=weight
        add(ri,ids,grad,pressure,slack)
    if o.edges:
        l,h=p.edges.T
        e=q[:,h]-q[:,l]
        L=np.linalg.norm(e,axis=2)
        ratio=L/p.L.numpy()[None]
        ri,ti=np.where(((ratio<.376)|(ratio>1.96))&p.et)
        if len(ri):
            ids=p.edges[ti]
            sgn=np.where(ratio[ri,ti]>1.,-1.,1.)
            rhs=np.where(sgn<0.,ratio[ri,ti]-1.97,.361-ratio[ri,ti])
            dr=e[ri,ti]*(sgn/(L[ri,ti].clip(1.e-7)*p.L.numpy()[ti]))[:,None]
            add(ri,np.c_[ids,ids[:,0]],np.stack([-dr,dr,np.zeros_like(dr)],1),rhs,o.edge_slack)
    return count,barrier


def solve_contact(p,all_rows,H,Y,M,o):
    width=max(part[1].shape[1] for part in all_rows)
    if width>3:
        lifted=[]
        for ri,ids,g,b,s in all_rows:
            n=width-ids.shape[1]
            if n:
                ids=np.pad(ids,((0,0),(0,n)),mode='edge')
                g=np.pad(g,((0,0),(0,n),(0,0)))
            lifted.append((ri,ids,g,b,s))
        all_rows=lifted
    ri,ids,grad,rhs,slack=[np.concatenate(z) for z in zip(*all_rows)]
    keep=p.active[ids].any(1)
    ri,ids,grad,rhs,slack=[z[keep] for z in (ri,ids,grad,rhs,slack)]
    assert len(ri)<3700
    g=np.einsum('abij,abi->abj',p.R[ri[:,None],ids],grad)
    X=Y[ri]
    gram=np.zeros((len(ri),len(ri)))
    for i in range(width):
        for j in range(i,width):
            u=M[ids[:,i,None],ids[None,:,j]]*(g[:,i]@g[:,j].T)
            gram+=u
            if i!=j:gram+=u.T
    gram*=X@X.T
    if o.abs_shape:
        gram.flat[::len(gram)+1]+=np.where(slack>o.slack,o.abs_shape,0.)
    scale=1./np.sqrt(np.diag(gram).clip(1.e-8))
    gram*=scale[:,None]*scale[None,:]
    gram.flat[::len(gram)+1]+=slack
    b=rhs*scale
    def value(x):
        t=gram@x
        return float(.5*(x@t)-x@b),t-b
    z=optimize.minimize(value,np.zeros(len(ri)),method='L-BFGS-B',jac=True,
                 bounds=[(0.,None)]*len(ri),options=dict(maxiter=500,ftol=2.e-14,gtol=3.e-10,maxcor=15))
    impulse=np.zeros((p.n,len(H),3))
    for i in range(width):
        np.add.at(impulse,ids[:,i],((z.x*scale)[:,None]*X)[:,:,None]*g[:,i,None])
    dx=(M@impulse.reshape(p.n,-1)).reshape(p.n,len(H),3)
    val=np.einsum('ij,vjk->ivk',H,dx)
    w=(Y@dx.transpose(1,0,2).reshape(len(H),-1)).reshape(len(Y),p.n,3)
    diff=np.einsum('nvij,nvj->nvi',p.R,w)
    peak=np.linalg.norm(diff,axis=2).max()
    scale=min(1.,o.limit/max(peak,1.e-9))
    print('  dual',len(rhs),'iterations',z.nit,'motion',round(float(peak),4),'capped',round(scale,3),flush=True)
    return p.q+diff*scale,val*scale


def run(o):
    assert o.dest.startswith(PREFIX)
    a,folder=start(o.who,o.reference,o.dest)
    t=stacked(a,[o.layer]);assert not t.added and not np.any(t.n)
    r=Reader(a,o.timeline)
    F,G=basis(a,r)
    p=measure_patch(a,t,0.,False)
    src=archive(path(o.who,o.audit,'library-new.npz'))
    rows=np.empty(0,int)
    if 'rows' in src:
        keep=(src['bound']<75.)&(src['spread']<10.)
        rows=np.unique(src['rows'][keep])
    hard=(src['stats'][:,2:5].sum(1)>0.)
    if o.strain:hard|=(src['stats'][:,:2].sum(1)>0.)
    rows=np.union1d(rows,src['which'][hard])
    rows=np.union1d(rows,archive(path(o.who,o.focus,'library-new.npz'))['which'])
    if o.watch:
        for test in o.watch:
            d=archive(path(o.who,test,'library-new.npz'))
            if 'rows' in d:rows=np.union1d(rows,d['rows'][d['bound']<75.])
    if o.anchors:rows=np.union1d(rows,o.anchors)
    assert len(rows)<2300
    print(a.who,'selection',len(rows),'corrected surface',len(t.ix),'vertices',flush=True)
    cache=target_fields(a,p,t,True)
    local_pose(a,p,cache,r,rows)
    H,M=kernel(a,r,F,G,p,rows,o)
    Y=G[rows]@H
    best=np.inf
    q=p.q
    previous=[]
    known=set()
    add=np.zeros((len(H),p.n,3))
    for turn in range(o.rounds+1):
        ri,iv=detect(p,q)
        count,barrier=orientation_planes(p,q,o)
        score=1000.*len(np.unique(ri))+10.*len(ri)+3.*count[0]+.025*count[1]+.13*count[2]+count[3]
        print('round',turn,'cuts',len(iv),'frames',np.unique(rows[ri])[:25].tolist(),
              'projected,area',count[:3],round(count[3],5),'score',round(score,4),flush=True)
        if score<best:best=score;selected=add.copy()
        if turn==o.rounds or (not len(ri) and not o.orient):break
        if len(ri):
            fresh=[]
            for k,key in enumerate(np.c_[ri,iv]):
                item=tuple(key)
                if item not in known:fresh.append(k)
                known.add(item)
            if not len(fresh) and not o.orient:break
            if fresh:previous.extend(support_planes(p,q,ri[fresh],iv[fresh],o))
        if not previous and not barrier:break
        q,add=solve_contact(p,previous+barrier,H,Y,M,o)
    idx=p.lut[t.ix]
    t.p+=selected[:,idx]*.001
    t.p[np.max(abs(t.p),axis=2)<.00000020]=0.
    live=np.any(t.p!=0.,axis=(0,2))
    t.p=t.p[:,live];t.n=t.n[:,live];t.ix=t.ix[live]
    publish_trial(a,t,folder,o.dest)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dest')
    ap.add_argument('--who',default='ms-color')
    ap.add_argument('--layer',default='waistAstraDenseCrease178c')
    ap.add_argument('--audit',default='Full178c')
    ap.add_argument('--focus',default='Chart178')
    ap.add_argument('--reference',default='figure177')
    ap.add_argument('--timeline',default='set178')
    ap.add_argument('--watch',nargs='+')
    ap.add_argument('--anchors',nargs='+',type=int)
    ap.add_argument('--bank-anchors',nargs='+',type=int)
    ap.add_argument('--bank-pin',type=float,default=75.)
    ap.add_argument('--hold',type=float,default=240000.)
    ap.add_argument('--stress',type=float,default=3.)
    ap.add_argument('--pin',type=float,default=3000.)
    ap.add_argument('--ridge',type=float,default=.0012)
    ap.add_argument('--lap',type=float,default=9.)
    ap.add_argument('--reserve',type=float,default=.018)
    ap.add_argument('--opening',type=float,default=.008)
    ap.add_argument('--slack',type=float,default=.000013)
    ap.add_argument('--orient',type=float,default=0.)
    ap.add_argument('--shape-slack',type=float,default=.11)
    ap.add_argument('--area',type=float,default=0.)
    ap.add_argument('--abs-shape',type=float,default=0.)
    ap.add_argument('--area-slack',type=float,default=.32)
    ap.add_argument('--edges',action='store_true')
    ap.add_argument('--clear',action='store_true')
    ap.add_argument('--edge-slack',type=float,default=.18)
    ap.add_argument('--limit',type=float,default=.27)
    ap.add_argument('--rounds',type=int,default=10)
    ap.add_argument('--strain',action='store_true')
    run(ap.parse_args())
