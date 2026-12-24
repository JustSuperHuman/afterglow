"""Estimate a local clearance manifold from nearby intact joint configurations.

The nearest valid pose is found in material coordinates in a moving bone frame.
This keeps the contact normal near the correct side of the crease, including
at very deep angles, where simply opening the hinge can invert that direction.
"""
from elastic import *


def surfaces(a,p):
    ids,f=region(a,p.group,1 if p.side=='Left'else -1)
    lut=np.full(len(a.p),-1);lut[p.ix]=np.arange(p.n)
    fixed=lut[ids]
    assert np.all(fixed>=0)
    keep=np.zeros(p.n)
    keep[fixed]=1.;p.mask*=keep
    return fixed,Surface(a.p[ids],f),Surface(p.p,p.faces)

def closest(a,p,m,w,q,ids,bad,iv,poses,opt):
    # On a 5 to 12 cm band around the crease, use a small number of points
    # on either side plus actual contact sites to compare nearby poses.
    safe=np.setdiff1d(np.arange(len(q)),np.unique(bad))
    rows=[]
    for j in poses:
        pts=np.unique(iv[bad==j].ravel())
        if len(pts)>58:pts=pts[np.linspace(0,len(pts)-1,58,dtype=int)]
        seg1,seg2=[a.idx[k]for k in p.bones[1:3]]
        orient_dist=np.mean(np.square(m[:,seg2,:3,:3]-m[j,seg2,:3,:3]),axis=(1,2))
        candidates=safe[np.argsort(orient_dist[safe])[:430]]
        err=q[candidates[:,None],pts]-q[j,pts][None]
        score=np.square(err).sum(-1).mean(1)+orient_dist[candidates]*71.
        rows.append(candidates[np.argmin(score)])
    return np.asarray(rows)

def envelope(a,p,m,w,labels,opt,folder):
    ids,surf,full=surfaces(a,p)
    M=a.canonical(m,p.bones[1]).astype('f')
    base=time.monotonic()
    # Scan without allocating poses for the peripheral blend rings.
    q=tests(a,p,M,w,p.ix[ids])
    active=np.arange(len(q))
    bad,iv=scan(q,surf,active)
    describe(a.who+' '+p.id,bad,labels)
    if not len(bad):return
    F=w[:,p.cols].astype(float)
    guard=np.array([opt.guard if s.startswith(('latest96/','intermediate/','palm2/')) else 1. for s in labels])
    K=prior(F,opt.ridge,guard)
    pick=np.unique(bad)
    if len(pick)>opt.limit:
        importance=np.sqrt(np.bincount(bad,minlength=len(q))[pick])
        feat=F[pick];weight=.3+importance/importance.max()
        u=np.full(len(pick),1.e9);indices=[]
        for j in range(opt.limit):
            x=int(np.argmax(u*weight))
            indices.append(x)
            u=np.minimum(u,((feat-feat[x])**2).sum(1))
            if u.max()<1.e-8:break
        pick=pick[indices]
    refs=closest(a,p,M,w,q,ids,bad,iv,pick,opt)
    print('reference spread mm',np.percentile(np.linalg.norm(q[pick]-q[refs],axis=2).mean(1),[0,50,90,100]).round(3),flush=True)
    # Refine each reference toward the folded sample along a continuous
    # segment in the skinned surface, stopping before the first crossing.
    q0=q[pick]
    ref=q[refs]
    lo=np.zeros(len(pick),'f');hi=np.ones(len(pick),'f')
    for _ in range(6):
        blend=(lo+hi)*.5
        cloud=ref+(q0-ref)*blend[:,None,None]
        row,contacts=scan(cloud,surf,np.arange(len(pick)))
        failed=np.zeros(len(pick),bool);failed[row]=True
        lo[~failed]=blend[~failed];hi[failed]=blend[failed]
    ref+=(q0-ref)*(.78*lo)[:,None,None]
    valid,_=scan(ref,surf,np.arange(len(pick)))
    if len(valid):ref[np.unique(valid)]=q[refs[np.unique(valid)]]
    safe=np.zeros((len(pick),p.n,3),'f')
    origin=np.zeros_like(safe);origin[:,ids]=q0
    safe[:,ids]=ref
    solver=Contact(a,p,full,M[pick],w[pick],F[pick],K,opt)
    X=q0.copy()
    best=None
    best_loss=1.e16
    for j in range(opt.rounds):
        rows,contacts=scan(X,surf,np.arange(len(pick)))
        if not len(rows):break
        if not solver.add(rows,ids[contacts],origin,safe,opt.margin):break
        d=solver.solve()
        dx=solver.apply(origin,d)[:,ids]-q0
        peak=np.linalg.norm(dx,axis=-1).max()
        if not np.isfinite(peak):break
        scale=min(1.,opt.maxshift/max(peak,.0001))
        X=q0+dx*scale
        hits,_=scan(X,surf,np.arange(len(pick)))
        sample=(F[guard>1.]@d.reshape(len(d),-1)).reshape(-1,p.n,3) if opt.guard>1 else d
        largest=np.linalg.norm(sample,axis=-1).max()*scale
        del sample
        loss=len(hits)+len(np.unique(hits))*10+largest*.6
        print('step',j,'hits',len(hits),'rows',len(np.unique(hits)),'peak shift',round(float(peak),3),'motion peak',round(largest,3),flush=True)
        if loss<best_loss:
            best=d*scale
            best_loss=loss
        if scale<.685 or not len(hits):break
    if best is None:return
    d=best
    check=np.unique(np.r_[pick,refs,diverse(F,72),np.where(guard>1.)[0][::19]])
    n=normal(a,p.ix,p.faces,M[check],w[check],F[check],d)
    used=(np.abs(d).max((0,2))>.00016)|(np.abs(n).max((0,2))>.0001)
    data=dict(ix=p.ix[used],rawIndex=a.first[p.ix[used]],names=p.names,p=d[:,used]*.001,n=n[:,used])
    file=folder/(opt.dest+'-'+p.id+'.npz')
    np.savez(file,**data)
    apply_patch(a,file)
    # A sequential scan confined to faces that changed can reuse the
    # old broad phase without truncating the contact pairs themselves.
    bones=p.ix[ids];change=d[:,ids].astype('f')
    pos=np.any(np.abs(change)>.00001,axis=(0,2))
    for j in range(0,len(M),48):
        sel=slice(j,j+48)
        r=maps(a,M[sel],bones[pos])
        dx=(tensor(F[sel])@tensor(change[:,pos].reshape(len(d),-1))).view(-1,pos.sum(),3)
        q[sel,pos]+=to_np(mul3(r,dx))
    rows,iv=scan(q,surf,active)
    describe('after',rows,labels)
    np.savez(W/'metrics'/f'{a.who}-{opt.dest}-{p.id}-contacts.npz',rows=rows,iv=iv,labels=labels)
    print('time',round(time.monotonic()-base,2),flush=True)

def run(opt):
    set_num_threads(8);torch.set_num_threads(3)
    for who in ([opt.who] if opt.who else PAIR):
        a,folder=start(who,opt.src,opt.dest)
        m,w,labels=bank(a,opt.cap)
        for g in opt.groups:
            for side in opt.sides:
                p=Patch(a,g,side)
                with threadpool_limits(limits=1,user_api='blas'):
                    envelope(a,p,m,w,labels,opt,folder)
        del a
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('src')
    parser.add_argument('dest')
    parser.add_argument('--cap',default='broad1')
    parser.add_argument('--groups',nargs='+',default=['Elbow','Knee'])
    parser.add_argument('--who',choices=PAIR)
    parser.add_argument('--sides',nargs='+',default=SIDES)
    parser.add_argument('--guard',type=float,default=15.)
    parser.add_argument('--maxshift',type=float,default=4.95)
    parser.add_argument('--limit',type=int,default=75)
    parser.add_argument('--ridge',type=float,default=.0051)
    parser.add_argument('--stretch',type=float,default=39.)
    parser.add_argument('--bend',type=float,default=870.)
    parser.add_argument('--tol',type=float,default=.00082)
    parser.add_argument('--iters',type=int,default=286)
    parser.add_argument('--margin',type=float,default=.415)
    parser.add_argument('--rounds',type=int,default=6)
    run(parser.parse_args())
