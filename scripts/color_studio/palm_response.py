"""Resolve the residual edge/face pairs where fingers meet the palm.
The separating planes come from easing the actual grip toward an open hand.
The film poses constrain the fitted response at both hands.
"""
from finger_web import *
from elastic import Contact,normal,distance_planes
from collections import Counter

def small(p,r,v,o):
    span=np.linalg.norm(p.p[v[:,:2]].mean(1)-p.p[v[:,2:]].mean(1),axis=-1)
    good=span<o.bound
    return r[good],v[good]

def refs(a,p,A,X,D,base,o):
    m=A[D];w=X[D];q=current(a,p,m,w)
    r,v=small(p,*scan(q,base,np.arange(len(m))),o)
    if not len(r):return None
    # Relax only within the same joint family, so the separating plane
    # retains the true material normal when the forearm is rotated.
    safe=distance_planes(a,p,m,w,base,q,steps=(.995,.977,.935,.86,.76,.63,.4,.0))
    return q,safe,m,w,r,v

def polish(a,p,A,X,cut,D,o):
    surf=Surface(p.p,p.faces)
    F=X[:,p.cols].astype(float)
    K=F[cut:].T@F[cut:]/(len(F)-cut)+np.eye(F.shape[1])*o.ridge+o.hold_film*(F[:cut].T@F[:cut])/cut
    K=np.linalg.inv(K)
    # The multi-pose covariance keeps nearly repeated frames from
    # producing large oscillating weights on the individual poses.
    arr=refs(a,p,A,X,D,surf,o)
    if arr is None:return
    q,safe,m,w,r,v=arr
    solver=Contact(a,p,surf,m,w,F[D],K,o)
    best=(len(r),float('inf'),None)
    for i in range(o.iters_plane):
        if not len(r):break
        if not solver.add(r,v,q,safe,o.margin):break
        d=solver.solve()
        new=solver.apply(q,d)
        r,v=small(p,*scan(new,surf,np.arange(len(D))),o)
        upper=np.max(np.linalg.norm(new-q,axis=-1))
        print('round',i,'hits',len(r),'poses',len(np.unique(r)),'shift',round(upper.item(),4),flush=True)
        if upper>o.limit or len(r)>2000:break
        if (len(r),upper)<best[:2]:best=(len(r),upper,d)
    return best[2]

def run(o):
    torch.set_num_threads(3);set_num_threads(5)
    a,folder=start(o.who,o.source,o.dest)
    m0,w0,l0=bank(a,o.cap)
    m,w,l=take_data(a,o.motion)
    cut=len(m)
    rows=np.flatnonzero([s.startswith(('test/holdout/','secondary/capture/'))for s in l0])
    M=np.concatenate((m,m0[rows]))
    X=np.concatenate((w,w0[rows]))
    for side in o.sides:
        A=a.canonical(M.astype(float),side+'Hand').astype('f')
        I=[];Q=[];cats=[]
        from pressure import whole
        ids,f=whole(a,'Wrist',side)
        surf=Surface(a.p[ids],f)
        hand=Skin(a,ids,normals=False)
        for j in range(cut,len(A),24):
            q=to_np(hand.evaluate(A[j:j+24],X[j:j+24],False)[0])*1000.
            r,v=scan(q,surf,np.arange(len(q)))
            if len(v):I.extend(j+r);Q.extend(ids[v])
        del hand
        print(o.who,side,'initial',len(np.unique(I)),Counter(cats),flush=True)
        if not I:continue
        iv=np.asarray(Q)
        x=a.p[iv]*1000.
        span=np.linalg.norm(x[:,:2].mean(1)-x[:,2:].mean(1),axis=-1)
        sel=span<o.bound
        if not sel.any():continue
        seed=iv[sel]
        p=choose_patch(a,side,'ContactWeb',seed,['Thumb','Ring','Middle','Index','Pinky','Wrist'],o.radius)
        print(side,'vertices',p.n,'core',(p.mask>.5).sum(),'rows',len(np.unique(np.array(I)[sel])),flush=True)
        F=X[:,p.cols].astype(float)
        dp=np.zeros((len(p.cols),p.n,3),'f')
        hot=report(a,p,A,X,cut)
        first=hot.copy()
        for step in range(o.rounds):
            hot=hot[hot>=cut]
            if not len(hot):break
            if len(hot)>o.maxrows:hot=hot[diverse(F[hot],o.maxrows)]
            dx=polish(a,p,A,X,cut,hot,o)
            if dx is None:break
            a.morphs()[np.ix_(p.cols,p.ix)]+=dx*.001
            dp+=dx
            hot=report(a,p,A,X,cut)
        if not np.any(dp):continue
        a.morphs()[np.ix_(p.cols,p.ix)]-=dp*.001
        check=np.unique(np.r_[first,hot,diverse(F[:cut],72),diverse(F[cut:],141)+cut])
        dn=normal(a,p.ix,p.faces,A[check],X[check],F[check],dp,np.where(check<cut,6.,1.))*o.shade
        sel=(np.abs(dn).max((0,2))>.00008)|(np.abs(dp).max((0,2))>.000042)
        path=folder/(o.dest+'-'+p.id+'.npz')
        np.savez_compressed(path,ix=p.ix[sel],rawIndex=p.vertices[sel],names=p.names,p=dp[:,sel]*.001,n=dn[:,sel])
        for x1,x2 in [(0,cut),(cut,len(A))]:
            shifts=[];lamps=[]
            for k in range(x1,x2,64):
                for res,U in [(shifts,dp),(lamps,dn)]:
                    v=F[k:min(x2,k+64)]@U.reshape(len(F[0]),-1)
                    res.extend(np.linalg.norm(v.reshape(len(v),-1,3),axis=-1).max(1))
            print(side,'film' if not x1 else 'live','max mm per pose',np.percentile(shifts,[50,90,99,100]).round(4),
                  'shade',round(float(np.max(lamps)),5),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who',choices=PAIR);p.add_argument('source');p.add_argument('dest')
    p.add_argument('--sides',nargs='+',choices=SIDES,default=SIDES)
    p.add_argument('--cap',default='wrist37');p.add_argument('--motion',default='staged34')
    for k,v in [('bound',14.),('radius',4.5),('ridge',.00075),('shade',.84),('hold-film',77.),('limit',1.7),('margin',.018),('tol',.00024),('stretch',11.),('bend',67.)]:
        p.add_argument('--'+k,type=float,default=v)
    for k,v in [('iters',197),('maxrows',26),('iters-plane',7),('rounds',4)]:
        p.add_argument('--'+k,type=int,default=v)
    with threadpool_limits(limits=1,user_api='blas'):
        run(p.parse_args())
