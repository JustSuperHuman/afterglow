"""Pose-driven local clearance with a floor guard and no extra rig channels."""
from astraleg_densepack import *
from elastic import Contact,relax,normal,diverse,scan,separating
from grounded import transfer_toes
from types import SimpleNamespace as NS


def saved(out,a,side,group):
    return folder(out,a.who)/f'legAstraDense{side}{group}.npz'


def capture(a,side,group,iv,film,opt):
    ids,_,_=area(a,side,group)
    center=a.p[a.welded[np.unique(iv)]]
    distance=cKDTree(center).query(a.p[ids])[0]*1000.
    foot=group=='Foot'
    radius=opt.radius or (18. if foot else 48.)
    feather=radius*.76
    inside=distance<radius+(11. if foot else 31.)
    ids=ids[inside]
    d=distance[inside]
    lut,f=graph(a,ids)
    names=control_names(a,'Knee',side)if not foot else control_names(a,'Ankle',side)+control_names(a,'Toes',side)
    if foot and opt.calf:
        names+=['Response'+side+'KneeTurn','Response'+side+'KneeCross','Bend'+side+'Knee155','Bend'+side+'Knee158']
    cols=[a.names.index(n)for n in names]
    X=1000.*a.p[ids]
    support=step((radius-d)/feather)
    if foot:
        M,G,L=film
        nail=(a.first>=a.offsets[4])&(a.first<a.offsets[5])&(a.p[:,1]<.1)
        limit=cKDTree(1000.*a.p[nail]).query(X)[0]
        support*=step((limit-.95)/5.5)
        low=(support>0)&(X[:,1]<100.)
        if low.any():
            actor=Live(a,ids[low])
            height=np.full(low.sum(),np.inf)
            for i in range(0,len(M),40):
                h=actor.pose(M[i:i+40],G[i:i+40])[:,:,1].min(0)*1000.
                height=np.minimum(height,h)
            support[low]*=step((height-opt.floor)/4.)
        support*=step((X[:,1]+5.)/7.5)*step((207.-X[:,1])/52.)
    else:
        support*=step((a.knee*1000.+111.-X[:,1])/40.)*step((X[:,1]-142.)/42.)
    support[support<.001]=0.
    p=NS(ix=ids,p=X,n=len(ids),mask=support,cols=cols,names=names,side=side,group='Toes'if foot else 'Knee',
         faces=f,relax=[side+'Foot',side+'ToeBase']if foot else [side+'Leg'])
    p.bones=('','',p.relax[0])
    surf=Surface(X,f)
    print('field',a.who,side,group,len(ids),'active',np.count_nonzero(support),'min active endpoints',
          round(float(support[lut[a.welded[iv]]].max(1).min()),4),flush=True)
    return p,surf


def clean(a,p,surf,m,live):
    remaining=np.arange(len(m))
    result=np.empty((len(m),p.n,3),'f')
    scale=np.zeros(len(m))
    for k in (.978,.94,.88,.81,.73,.60,.45,.25,0.):
        if not len(remaining):break
        relaxed=relax(a,p,m[remaining],k)
        if p.group=='Toes':transfer_toes(a,relaxed)
        coefs=np.stack([a.weights(v)for v in relaxed])
        q=live.all(relaxed,coefs)*1.e3
        result[remaining]=q
        scale[remaining]=k
        remaining=remaining[surf.count(q)>0]
    print('reference',np.unique(scale,return_counts=True),'remaining',len(remaining),flush=True)
    return result


def selection(F,rows,counts,n):
    n=min(n,len(rows))
    if n==len(rows):return np.arange(n)
    weight=np.sqrt(counts/counts.max())
    t=np.argmin(counts)
    chosen=[int(np.argmax(counts))]
    d=np.full(len(rows),1.e6)
    while len(chosen)<n:
        d=np.minimum(d,np.sum((F-F[chosen[-1]])**2,axis=1))
        score=d*(.25+weight)
        if score.max()<1.e-6:break
        chosen.append(int(np.argmax(score)))
    return np.sort(chosen)


def cov(A):
    return A.T@A/len(A)


def prior(D,G,F,opt):
    E=D[diverse(D,84)]
    U=G[diverse(G,38)]
    base=cov(D)+opt.exposure*cov(E)+.025*cov(F)+np.eye(D.shape[1])*opt.ridge
    protect=.7*cov(G)+.3*cov(U)
    H=np.linalg.inv(base+opt.penalty*protect)
    if opt.anchor is not None:
        from astraleg_denseprior import minimax
        row=opt.anchor
        x=D[row]
        target=minimax(D,G,row,opt.cap,opt_dense=False,maxcoeff=opt.key)
        assert target is not None
        weight=H@x
        scale=x@weight
        H+=scale*np.outer(target,target)-np.outer(weight,weight)/scale
        print('pilot',row,'max',np.max(np.abs(D@target)).round(4),'shot',np.max(np.abs(G@target)).round(4),'vector',target.round(3),flush=True)
    return H


def lengths(solver,p,surf,rest,posed,opt):
    # Keep the source material from pinching during a clearance change. A
    # lower bound along the current edge direction is conservative. For upper
    # limits re-evaluate the tangent direction on the following iteration.
    l,r=surf.edges.T
    size=np.linalg.norm(p.p[r]-p.p[l],axis=-1)
    good=(size>=1.5)&(size<40.)&((p.mask[l]>.03)|(p.mask[r]>.03))
    l,r,size=l[good],r[good],size[good]
    base=rest[:,r]-rest[:,l]
    trial=posed[:,r]-posed[:,l]
    old=np.linalg.norm(base,axis=-1)
    new=np.linalg.norm(trial,axis=-1)
    lo=np.minimum(np.where(old<size*.39,old+.018,old-.005),size*.386)
    hi=np.maximum(np.where(old>size*1.91,old-.018,old+.005),size*1.91)
    needs=((new<lo-.004)|(new>hi+.004))&(abs(new-old)>.01)
    if not needs.any():return 0
    row,id=np.where(needs)
    direction=norm(trial[row,id]).astype(float)
    low=new[row,id]<lo[row,id]
    goal=np.where(low,lo[row,id],hi[row,id])
    sign=np.where(low,1.,-1.)
    b=sign*(goal-np.sum(base[row,id]*direction,axis=1))
    solver.data.append((row,l[id],r[id],direction*sign[:,None],b))
    print('compression guards',int(low.sum()),'stretch guards',int((~low).sum()),flush=True)
    return len(row)


def response(F,d):
    return (F.astype('f')@d.reshape(len(d),-1)).reshape(len(F),-1,3)


def peak(F,d):
    amp=np.empty(len(F))
    for i in range(0,len(F),64):
        dx=response(F[i:i+64],d)
        amp[i:i+len(dx)]=np.max(np.einsum('rvk,rvk->rv',dx,dx),axis=1)**.5
    j=int(np.argmax(amp))
    return round(float(amp[j]),4),j


def solve(a,p,surf,live,m,w,F,H,idx,q,ref,opt):
    pick=np.arange(len(idx))
    solver=Contact(a,p,surf,m[idx],w[idx],F[idx],H,opt)
    base=q[idx]
    safe=ref[idx]
    posed=base
    d=np.zeros((len(p.cols),p.n,3),'f')
    guards=0
    for k in range(opt.rounds+opt.contour):
        rows,iv=scan(posed,surf,pick)
        if len(rows)>4500:break
        if len(rows):
            if not solver.add(rows,iv,base,safe,opt.margin):break
        elif guards<opt.contour:
            if not lengths(solver,p,surf,base,posed,opt):break
            guards+=1
        else:break
        d=solver.solve()
        d[:,p.mask<=0]=0.
        posed=solver.apply(base,d)
        mx=np.linalg.norm(posed-base,axis=2).max()
        print('pass',k,'hits',len(rows),'max mm',np.round(mx,4),flush=True)
        if mx>opt.limit:break
    return d


def check(a,p,surf,live,m,w,F,d):
    out=[]
    for i in range(0,len(m),40):
        s=slice(i,i+40)
        q,R=live.pose(m[s],w[s],maps=True)
        dx=np.einsum('rvij,rvj->rvi',R,response(F[s],d))
        g=surf.count(q*1.e3+dx)
        out.append(g)
    return np.concatenate(out)


def fit(a,r,side,group,film,records,opt):
    rows,iv,span=records
    if not len(rows):return
    start=time.monotonic()
    p,surf=capture(a,side,group,iv,film,opt)
    live=Live(a,p.ix)
    R,counts=np.unique(rows,return_counts=True)
    if opt.extra:
        src=folder(opt.extra,a.who)/f'legAstraDense{side}{group}Report.json'
        if src.exists():
            extra=json.loads(src.read_text())['contacts']
            R=np.unique(np.r_[R,[int(i)for i in extra]]).astype(int)
    if opt.include:
        R=np.union1d(R,opt.include)
    D=drivers(a,r,p.cols)
    F=D[R]
    G=film[1][:,p.cols].astype(float)
    m,w=motion(a,r,R)
    q=live.all(m,w)*1000.
    counts=surf.count(q)
    print('matched',len(R),'poses /',len(rows),'initial pairs /',counts.sum(),'current pairs',flush=True)
    if not counts.sum():return
    ref=clean(a,p,surf,m,live)
    H=prior(D,G,F,opt)
    idx=selection(F,R,counts,opt.pick)
    for j in range(opt.epochs):
        print('cycle',j,'poses',len(idx),flush=True)
        d=solve(a,p,surf,live,m,w,F,H,idx,q,ref,opt)
        val=check(a,p,surf,live,m,w,F,d)
        mx,where=peak(F,d)
        filmpeak,l=peak(G,d)
        print('residual',int(val.sum()),'in',np.count_nonzero(val),'frames',R[val>0][:15],
              'max shift',mx,'at',R[where],'shot',filmpeak,film[2][l],
              'peak key',round(float(np.linalg.norm(d,axis=2).max()),4),
              'seconds',round(time.monotonic()-start,2),flush=True)
        if mx>opt.limit:break
        add=np.setdiff1d(np.flatnonzero(val),idx)
        if not len(add):break
        pick=selection(F[add],R[add],val[add],opt.add)
        idx=np.union1d(idx,add[pick])
    used=(np.max(np.abs(d),axis=(0,2))>opt.cut)&(p.mask>0.)
    d[:,~used]=0.
    if not used.any():return
    print('dense peak, row',peak(D,d[:,used]),flush=True)
    N=np.zeros_like(d)
    if opt.normal:
        test=np.unique(np.r_[R,diverse(D,96)])
        MM,WW=motion(a,r,test)
        s=diverse(G,48)
        K=np.r_[D[test],G[s]]
        weights=np.r_[np.ones(len(test)),np.full(len(s),opt.nweight)]
        N=normal(a,p.ix,p.faces,np.concatenate([MM,film[0][s]]),np.concatenate([WW,film[1][s]]),K,d,weights)
        N[:,~used]=0.
    file=saved(opt.out,a,side,group)
    ids=p.ix[used]
    assert np.all(a.p[ids,1]<a.knee+.112)
    assert np.isfinite(d).all() and np.isfinite(N).all()
    np.savez_compressed(file,ix=ids,rawIndex=a.first[ids],names=p.names,p=d[:,used]*.001,n=N[:,used])
    print('saved',file.name,len(ids),'vertices, key normal',round(float(np.linalg.norm(N,axis=2).max()),4),
          'film normal',peak(G,N)[0],'seconds',round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    parser=parse()
    parser.add_argument('out')
    parser.add_argument('--extra')
    parser.add_argument('--radius',type=float)
    parser.add_argument('--stretch',type=float,default=24.)
    parser.add_argument('--bend',type=float,default=390.)
    parser.add_argument('--tol',type=float,default=.00014)
    parser.add_argument('--iters',type=int,default=330)
    parser.add_argument('--rounds',type=int,default=6)
    parser.add_argument('--pick',type=int,default=8)
    parser.add_argument('--epochs',type=int,default=4)
    parser.add_argument('--add',type=int,default=4)
    parser.add_argument('--margin',type=float,default=.085)
    parser.add_argument('--penalty',type=float,default=700.)
    parser.add_argument('--ridge',type=float,default=.001)
    parser.add_argument('--limit',type=float,default=18.)
    parser.add_argument('--floor',type=float,default=1.6)
    parser.add_argument('--normal',action='store_true')
    parser.add_argument('--nweight',type=float,default=65.)
    parser.add_argument('--cut',type=float,default=.0025)
    parser.add_argument('--contour',type=int,default=0)
    parser.add_argument('--exposure',type=float,default=.05)
    parser.add_argument('--anchor',type=int)
    parser.add_argument('--calf',action='store_true')
    parser.add_argument('--cap',type=float,default=1.1)
    parser.add_argument('--key',type=float,default=4.)
    parser.add_argument('--include',nargs='+',type=int)
    opt=parser.parse_args()
    for who in opt.who:
        a,r=asset(who)
        t=table(who)
        film=take_data(a,'staged34')
        for group in opt.group:
            for side in opt.side:fit(a,r,side,group,film,groups(t,side,group),opt)
        del a,r,t,film
        gc.collect()
