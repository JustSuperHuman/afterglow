"""CPU pose-space correction for compact local crease patches.

Use material graph support, film-preserving whitened coefficients and an
adaptive strain set. Contacts here are between adjacent regions of shorts
or a highly compressed local fold, not one moving limb against another.
"""
from astrawaist_denseplanes import *
from elastic import diverse
from astrawaist_flow import sample_skin
from fit import Linear, indices, dot, apply_patch
from touch_up import start
from form_support import selection,install
from motion_polish import lock
from scipy.sparse.csgraph import dijkstra

torch.set_num_threads(2)
set_num_threads(2)


def archive(filename):
    with np.load(filename) as d:return {k:v for k,v in d.items()}


def subset(mapping,keep):
    return {k:v[keep] for k,v in mapping.items()}


def supports(a,folder,r,plane,tag,n):
    # The descriptor selector only sees actual hot samples and a reference
    # slice. Handle the full motion covariance in the following fit.
    m,c,l=take_data(a,'staged34')
    hot=np.unique(plane['rows'][(plane['bound']<86.)&(plane['peak']<8.)])
    poses=np.unique(np.r_[hot,np.arange(0,r.steps[-1],38)])
    M,Y=read(a,r,poses)
    active=np.searchsorted(poses,hot)+len(m)
    desc=selection(a,np.concatenate([m,M]),np.concatenate([c,Y]),len(m),active,
                   count=n,ridge=.00024,hold=800.)
    for i,d in enumerate(desc):
        side='Left' if i%2==0 else 'Right'
        d['shape']=f'Response{side}HipAstraDense{i//2+1:02}'
    assert len(set(d['shape'] for d in desc))==len(desc)
    install(a,folder,tag,desc)


def whitening(F,G,chosen,o):
    U=F.astype(float)
    X=G.astype(float)
    Y=X[chosen]
    cov=.73*(X.T@X)/len(X)+.27*(Y.T@Y)/len(Y)
    if getattr(o,'stress',0.)>0.:
        cov+=o.stress*o.extra_cov
    # A near-null subspace of the 840 staged poses preserves exercise form.
    cov+=o.hold*(U.T@U)/len(U)+o.ridge*np.eye(len(X.T))
    e,P=np.linalg.eigh(cov)
    return P/np.sqrt(e[None,:])


def sample(G,ids,n,priority=None):
    if n>=len(ids):return ids
    if n<=0:return np.empty(0,int)
    x=G[ids]
    if priority is None:return ids[diverse(x,n)]
    dist=np.full(len(ids),1.e6)
    seq=[]
    value=priority[ids].copy()
    for _ in range(n):
        idx=np.argmax(dist**.63*value)
        if dist[idx]<.0002:break
        seq.append(ids[idx]);value[idx]=0.
        dist=np.minimum(dist,((x-x[idx])**2).sum(1))
    return np.array(seq,int)


def sampling(F,G,plane,o,risk=None):
    hot=np.unique(plane['rows'])
    H=whitening(F,G,hot,o)
    X=(G@H).astype('f')
    # Closely spaced samples from a 60 Hz motion can have nearly identical
    # joint rotations. Fit the most demanding sample of each such cluster.
    count=np.bincount(plane['rows'],minlength=len(G))
    debt=np.zeros(len(G))
    np.maximum.at(debt,plane['rows'],plane['peak'])
    interest=1.+count.astype(float)**.29+debt*.44
    special=sample(X,hot,o.hot,interest)
    pool=np.arange(0,len(X),2)
    add=sample(X,pool,o.guard)
    if risk is not None:add=np.r_[add,risk]
    selected=np.unique(np.r_[special,add])
    return selected,H


def patch(a,keys,iv,o,extra=None):
    # Graph-distance taper avoids dragging a nearby opposing thigh.
    active=np.unique(iv)
    if extra is not None:active=np.union1d(active,extra)
    x,y=a.edges.T
    length=np.linalg.norm(a.p[x]-a.p[y],axis=-1)*1000.
    S=sparse.csr_matrix((length,(x,y)),shape=(len(a.p),)*2)
    D=dijkstra(S+S.T,indices=active,limit=o.radius+21.,min_only=True)
    r=((o.radius-D)/max(o.radius-3.,1.)).clip(0,1)
    support=r*r*(3.-2.*r)*boundary(a)
    if getattr(o,'central',False):
        # Keep a full margin between the crease treatment and the
        # independent lateral hip fan above the joint.
        pad=np.maximum(84.-abs(a.p[:,0])*1000.,(a.hy-a.p[:,1])*1000.-12.)
        upper=np.maximum.reduce([38.-abs(a.p[:,0])*1000.,(a.hy-a.p[:,1])*1000.+28.,
                                 110.-a.p[:,2]*1000.])
        pad=np.minimum(pad,upper)
        f=(pad/12.).clip(0.,1.)
        support*=f*f*(3.-2.*f)
    # Keep an outer ring to measure slopes at the pinned boundary.
    outer=support>.002
    outer[active]=True
    for _ in range(2):
        outer[a.edges[outer[a.edges].any(1)]]=True
    ids,lut,tri,edg=area(a,outer)
    n=len(ids)
    names,cols=controls(a)
    p=SimpleNamespace(id='+'.join(keys),ix=ids,lut=lut,faces=tri,edges=edg,p=a.p[ids]*1000.,
                      mask=support[ids],names=names,cols=cols,n=n,group='Pelvis')
    opened=outer[a.edges]
    rim=a.edges[opened.any(1)&~opened.all(1)]
    p.outer=np.isin(ids,np.unique(rim))
    u,v=edg.T
    L=np.linalg.norm(p.p[u]-p.p[v],axis=1)
    i,j,k=tri.T
    A=np.linalg.norm(np.cross(p.p[j]-p.p[i],p.p[k]-p.p[i]),axis=1)
    p.L=tensor(L).clamp_min(.06)
    p.A=tensor(A).clamp_min(.04)
    p.et=indices((support[ids[edg]].max(1)>.001)&(L>.72)).bool()
    p.ft=indices((support[ids[tri]].max(1)>.001)&(A>.47)).bool()
    p.uv=indices(edg.T)
    p.ijk=indices(tri.T)
    v=1./np.maximum(2.,L)
    R=sparse.csr_matrix((v,(edg[:,0],edg[:,1])),shape=(n,n));R+=R.T
    R=sparse.diags(1./np.maximum(np.asarray(R.sum(1)).ravel(),1.e-7))@R
    p.lap=Linear(sparse.eye(n)-R)
    return p


def scene(a,p,r,sel,H,library):
    m,c=read(a,r,sel)
    q,N,R=sample_skin(a,p,m,c,np.arange(len(m)))
    s=SimpleNamespace(m=m,c=c,q=q,N=N,R=R,sel=sel,H=tensor(H),G=tensor(library[sel]@H))
    return s


def append_guards(a,p,r,s,H,o):
    if not o.extreme:return
    M,C=o.battery
    score=(C[:,p.cols]@H).astype('f')
    indices=diverse(score,o.extreme)
    if getattr(o,'force',None) is not None:indices=np.union1d(indices,o.force)
    q,N,R=sample_skin(a,p,M,C,indices)
    s.q=torch.cat([s.q,q])
    s.N=torch.cat([s.N,N])
    s.R=torch.cat([s.R,R])
    s.G=torch.cat([s.G,tensor(score[indices])])
    s.sel=np.r_[s.sel,r.steps[-1]+np.arange(len(indices))]
    s.bank=indices
    print('  additional pose guards',len(indices),flush=True)


def measure(p,q,N):
    u,v=p.uv
    i,j,k=p.ijk
    e=(q[:,u]-q[:,v]).norm(dim=-1)/p.L
    n=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
    area=n.norm(dim=-1).clamp_min(.00001)
    proj=dot(n,unit(N[:,i]+N[:,j]+N[:,k]))
    return e,proj/p.A,proj/area,area/p.A


@torch.no_grad()
def inspect(p,q,N,quiet=False,expand=1.):
    totals=[]
    bad_e=[];bad_t=[]
    risk=[]
    for start in range(0,len(q),48):
        sl=slice(start,start+48)
        e,b,c,d=measure(p,q[sl],N[sl])
        et,ft=p.et,p.ft
        totals.append(torch.stack([((e>2.)&et).sum(1),((e<.35)&et).sum(1),
            ((b<0.)&ft).sum(1),((b<.13)&ft).sum(1),((d<.10)&ft).sum(1),((c<.60)&ft).sum(1)],1))
        danger=(((e-1.925).relu()+(.395-e).relu())*et).square().sum(1)
        danger+=((.185-b).relu()*ft).square().sum(1)+.18*((.5-c).relu()*ft).square().sum(1)
        risk.append(danger)
        re,ix=torch.nonzero((((e>1.91-.16*expand)|(e<.40+.14*expand))&et),as_tuple=True)
        bad_e.append(to_np(re+start)*len(p.L)+to_np(ix))
        rf,ix=torch.nonzero((((b<.20+.14*expand)|(c<.51+.14*expand)|(d<.16+.11*expand))&ft),as_tuple=True)
        bad_t.append(to_np(rf+start)*len(p.A)+to_np(ix))
    S=to_np(torch.cat(totals))
    E=np.concatenate(bad_e);T=np.concatenate(bad_t)
    score=to_np(torch.cat(risk))
    if not quiet:print('  edges hi lo / flip projected area cos',S.sum(0).tolist(),'rows',np.any(S[:,:5],1).sum(),
                        'active',len(E),len(T),'cost',round(float(score.sum()),3),flush=True)
    return E,T,S,score


def geometry(p,s,val):
    return s.q+mul3(s.R,(s.G@val.flatten(1)).view(len(s.sel),p.n,3))


def gather(p,s,plane,E,T):
    # Compress all active sample-vertex pairs before the objective. The
    # remaining geometry only needs skinning in the next active-set sweep.
    re,e=np.divmod(E,len(p.L))
    rf,t=np.divmod(T,len(p.A))
    ix=np.searchsorted(s.sel,plane['rows'])
    assert np.array_equal(s.sel[ix],plane['rows'])
    edges=p.edges[e]+(re*p.n)[:,None]
    tris=p.faces[t]+(rf*p.n)[:,None]
    contact=p.lut[plane['iv']]
    assert np.all(contact>=0)
    pairs=contact+(ix*p.n)[:,None]
    fair=getattr(s,'fair',None)
    pick=np.unique(np.r_[edges.ravel(),tris.ravel(),pairs.ravel(),fair.ids if fair is not None else np.empty(0,int)])
    J=indices(pick)
    x=SimpleNamespace(idx=J,q=s.q.view(-1,3)[J],R=s.R.reshape(-1,3,3)[J],
           edge=indices(np.searchsorted(pick,edges).T),face=indices(np.searchsorted(pick,tris).T),
           contact=indices(np.searchsorted(pick,pairs)),axis=tensor(plane['axis']),
           margin=tensor(plane['opening']).clamp_min(.042),length=p.L[indices(e)],area=p.A[indices(t)])
    N=s.N.view(-1,3)[J]
    i,j,k=x.face
    x.norm=unit(N[i]+N[j]+N[k])
    x.weight=tensor(plane.get('weight',np.ones(len(ix))))
    if fair is not None:
        from astrawaist_densefair import compressed
        x.fair=compressed(s,pick)
    return x


def solve(p,s,plane,E,T,initial,o,pressure,active_film):
    t=time.monotonic()
    g=gather(p,s,plane,E,T)
    scale=tensor(p.mask)[:,None]
    U=torch.nn.Parameter(initial.clone())
    F=tensor(active_film)
    supplied=getattr(o,'film_offset',None)
    baseline=tensor(supplied).view(-1,3) if supplied is not None else 0.
    u,v=g.edge
    i,j,k=g.face
    scale_prior=o.prior*max(.75,len(s.sel)/92.)**.65
    def objective(log=False):
        V=U*scale
        d=(s.G@V.flatten(1)).view(-1,3)[g.idx]
        q=g.q+mul3(g.R,d)
        length=(q[u]-q[v]).norm(dim=-1)/g.length
        face=torch.linalg.cross(q[j]-q[i],q[k]-q[i])
        area=face.norm(dim=-1).clamp_min(.00005)
        orient=dot(face,g.norm)
        B=orient/g.area
        C=orient/area
        D=area/g.area
        edge=3.5*((length-1.922).relu().square()+(.40-length).relu().square())
        edge+=.05*((length-1.784).relu().square()+(.509-length).relu().square())
        tri=4.5*(.18-B).relu().square()+1.4*(.146-D).relu().square()
        tri+=.21*(.50-C).relu().square()+.012*(.67-C).relu().square()
        te=o.strain*edge.sum()
        tf=o.strain*tri.sum()
        proj=dot(q[g.contact],g.axis[:,None])
        sep=g.margin+proj[:,:2].amax(1)-proj[:,2:].amin(1)
        raw=(proj[:,:2,None]-proj[:,None,2:]+g.margin[:,None,None]).relu()
        def loss(y):
            return y.square()-(y-o.soft).relu().square() if o.soft>0. else y.square()
        tc=pressure*((.55*loss(sep.relu())+.45*loss(raw).sum((1,2)))*g.weight).sum()
        lap=p.lap(V.transpose(0,1).reshape(p.n,-1))
        sm=scale_prior*(.019*U.square().sum()+.088*lap.square().sum())
        if hasattr(g,'fair'):
            ff=g.fair
            sm+=((ff.L(q-g.q)+ff.residue).square()*ff.wt).sum()
        limit=d.square().sum(-1)
        sm+=.037*o.prior*(limit.clamp_min(1.e-10).sqrt()-o.limit).relu().square().sum()
        if F.shape[0]:
            film=((F@V.flatten(1)).view(-1,3)+baseline).norm(dim=1)
            sm+=o.film_strength*(film-o.film_margin).relu().square().sum()
        if log:
            delta=(s.H@V.flatten(1)).view_as(V)
            return np.round([float(x) for x in [te,tf,tc,sm,sep.max() if len(sep) else 0.,limit.max().sqrt(),
                                  delta.norm(dim=-1).max()]],4).tolist()
        return te+tf+tc+sm
    optimizer=torch.optim.LBFGS([U],lr=.91,max_iter=o.iters,history_size=13,line_search_fn='strong_wolfe',
               tolerance_grad=1.e-7,tolerance_change=1.e-8)
    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss=objective()
        loss.backward()
        return loss
    with torch.no_grad():before=objective(True)
    if o.fast:
        from astrawaist_densefast import minimize
        minimize(p,s,g,o,pressure,active_film,scale_prior,U,objective)
    else:
        optimizer.step(closure)
    with torch.no_grad():
        after=objective(True)
        print('  E T cuts reg gap motion key',before,'to',after,
              'seconds',round(time.monotonic()-t,1),flush=True)
        assert torch.isfinite(U).all()
        return U.detach()


def local(a,p,rows,q,o,verbose=False):
    if not hasattr(p,'surface'):
        p.surface=Surface(p.p,p.faces)
    z=[]
    for start in range(0,len(q),56):
        sl=slice(start,start+56)
        h,iv=collect(to_np(q[sl]),p.surface,rows[sl])
        if len(h):
            z.append(np.c_[h,p.ix[iv]])
    if not len(z):
        print('  local clear',len(rows),'poses',flush=True)
        return None
    z=np.concatenate(z)
    d=classify(a,z[:,0],z[:,1:])
    cluster,spread=zones(a,d['iv'],d)
    if verbose:summary(a,d)
    cap=d['bound']
    affected=(p.mask[p.lut[d['iv']]].max(1)>.004)
    # A local chart can split a long leg crossing into short apparent cuts.
    # Do not let such fragments drive additional pressure constraints.
    incomplete=p.outer[p.lut[d['iv']]].any(1)
    truncated=np.isin(d['cc'],d['cc'][incomplete])
    keep=(cap<=o.cap)&(spread<10.)&affected&~truncated
    print('  contact cuts/poses',[(x,int((keep&(cap<=x)).sum()),len(np.unique(d['rows'][keep&(cap<=x)])))
          for x in [20,35,55,75,int(o.cap)]],'large',len(np.unique(d['rows'][~keep])),flush=True)
    if not keep.any():return None
    return subset(d,keep)


def protect(a,r,p,s,plane,live,o):
    keys={tuple(v) for v in np.c_[plane['rows'],plane['iv']]}
    if live is None:return plane
    new=np.array([tuple(v) not in keys for v in np.c_[live['rows'],live['iv']]])
    if not np.any(new):return plane
    data=subset(live,new)
    rr=np.searchsorted(s.sel,data['rows'])
    iv=p.lut[data['iv']]
    axis,gap=separating(to_np(s.q),iv,rr)
    clear=gap>.006
    # For an initially safe pair, use its initial material ordering.
    # Reuse a coherent contact sheet when pressure moves to adjacent faces.
    margin=np.minimum(.17,.7*np.maximum(gap,0.))
    trouble=(~clear if o.first>=1. else np.ones(len(clear),bool))&(data['rows']<r.steps[-1])
    if np.any(trouble):
        comp=subset(data,trouble)
        ref=constraints(a,r,comp['rows'],comp['iv'],comp['cc'],first=o.first)
        axis[trouble]=ref['axis']
        margin[trouble]=ref['opening']
    valid=margin>.00001
    if getattr(o,'new_only',False):valid&=clear
    if not np.any(valid):return plane
    extend=dict(rows=data['rows'],iv=data['iv'],axis=axis,opening=margin,
                weight=np.where(clear,o.add,1.))
    print('  extra planes',valid.sum(),'previously safe',clear.sum(),flush=True)
    return {k:np.concatenate([plane[k],extend[k][valid]]) for k in plane}


def choose_planes(data,keys,o):
    keep=(np.isin(data['zone'],keys))&(data['bound']<=o.cap)&(data['peak']<=o.peak)&(data['opening']>0.)
    return subset(data,keep)


def check(a,p,r,sel,patch,o,extra=False):
    s=Skin(a,p.ix)
    hot=[];counts=[]
    for start in range(0,len(sel),56):
        rows=sel[start:start+56]
        m,c=read(a,r,rows)
        q,N=s.evaluate(m,c)
        q=q*1.e3
        hot.append(q)
        counts.append(inspect(p,q,N,quiet=True)[2])
    detail=np.concatenate(counts)
    print('  check strain',len(sel),detail.sum(0).tolist(),'hard rows',np.any(detail[:,:5],1).sum(),flush=True)
    return local(a,p,sel,torch.cat(hot),o,extra)


def run_group(a,folder,r,full,F,G,keys,o):
    t=time.monotonic()
    raw=choose_planes(full,keys,o)
    if not len(raw['rows']):return
    sel,H=sampling(F,G,raw,o)
    p=patch(a,keys,raw['iv'],o)
    s=scene(a,p,r,sel,H,G)
    append_guards(a,p,r,s,H,o)
    use=np.isin(raw['rows'],sel)
    plane={k:raw[k][use] for k in ('rows','iv','axis','opening')}
    plane['weight']=np.minimum(1.,(3.5/np.maximum(.1,raw['peak'][use]))**1.18)
    print('region',p.id,'n',p.n,'mutable',(p.mask>.01).sum(),'poses',len(sel),'cols',len(H),'planes',use.sum(),'of',len(use),
          'setup',round(time.monotonic()-t,1),flush=True)
    E,T,S,score=inspect(p,s.q,s.N)
    local(a,p,s.sel,s.q,o)
    U=torch.zeros((len(H),p.n,3))
    film=np.empty(0,int)
    for step in range(o.rounds):
        U=solve(p,s,plane,E,T,U,o,o.pressure*(1.+step*.37),F[film]@H)
        V=U*tensor(p.mask)[:,None]
        q=geometry(p,s,V)
        e,t0,counts,cost=inspect(p,q,s.N,expand=.61)
        E=np.union1d(E,e);T=np.union1d(T,t0)
        live=local(a,p,s.sel,q,o)
        delta=to_np((s.H@V.flatten(1)).view_as(V))
        film_rows=np.linalg.norm((F@delta.reshape(len(H),-1)).reshape(len(F),-1,3),axis=-1).max(1)
        film=np.union1d(film,np.argsort(-film_rows)[:32][film_rows[np.argsort(-film_rows)[:32]]>.069])
        print('  film',round(float(film_rows.max()),4),'watches',len(film),flush=True)
        if step<o.rounds-1:
            plane=protect(a,r,p,s,plane,live,o)
    if film_rows.max()>.093:delta=lock(F,G,delta,.090,True)
    assert np.isfinite(delta).all()
    delta[np.max(np.abs(delta),axis=-1)<o.truncate]=0.
    valid=np.abs(delta).max((0,2))>0.
    ids=p.ix[valid]
    d=delta[:,valid]*.001
    if folder:
        where=folder/(o.dest+'-'+p.id+'.npz')
        np.savez_compressed(where,ix=ids,rawIndex=a.first[ids],p=d,n=np.zeros_like(d),names=p.names)
        apply_patch(a,where)
    else:
        a.morphs('POSITION')[np.ix_(p.cols,ids)]+=d
    if o.verify:
        audit=archive(path(a.who,o.stamp))
        scan=np.unique(np.r_[audit['checked'],sel])
        check(a,p,r,scan,d,o,True)
    print('done',p.id,len(ids),'controlled vertices','elapsed',round(time.monotonic()-t,1),flush=True)


def parse():
    ap=argparse.ArgumentParser()
    ap.add_argument('--who',choices=PAIR,default='ms-color')
    ap.add_argument('--src')
    ap.add_argument('--dest')
    ap.add_argument('--stamp',default='Raw')
    ap.add_argument('--groups',nargs='+',default=['seam'])
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--fast',action='store_true')
    ap.add_argument('--film-strength',type=float,default=25.)
    ap.add_argument('--film-margin',type=float,default=.077)
    for k,v in [('pairs',0),('hot',136),('guard',48),('rounds',3),('iters',72),('extreme',0)]:
        ap.add_argument('--'+k,type=int,default=v)
    for k,v in [('hold',4300.),('ridge',.00035),('radius',24.),('pressure',.42),
                ('strain',1.),('prior',1.),('limit',3.8),('cap',75.),('peak',6.5),('truncate',.00030),
                ('first',1.),('soft',0.),('add',1.5),('stress',0.)]:
        ap.add_argument('--'+k,type=float,default=v)
    return ap


def run(o):
    t=time.monotonic()
    assert torch.get_num_threads()<=2
    src=o.src or BASE[o.who]
    folder=None
    if o.dest:
        assert o.dest.startswith(PREFIX)
        a,folder=start(o.who,src,o.dest)
    else:a=ready(o.who,src)
    r=Reader(a,'set100')
    data=archive(path(o.who,o.stamp,'planes.npz'))
    if o.pairs:
        assert folder and o.pairs<=(4 if o.who=='mr-color' else 6)
        supports(a,folder,r,data,o.dest,o.pairs)
    F,G=basis(a,r)
    if o.stress>0. or o.extreme:
        with np.load(W/'perform'/'battery'/'pathTrialJ'/(a.who+'-long.npz')) as data0:
            assert a.joints==list(data0['joints'])
            cached=data0['mat']
            extra=complete_weights(a,cached,data0['w'],data0['keys'])
            X0=extra[:,controls(a)[1]].astype(float)
        o.extra_cov=X0.T@X0/len(X0)
        if o.extreme:o.battery=(a.canonical(cached.astype(float)).astype('f'),extra)
    print('loaded',a.who,src,'film',F.shape,'motion',G.shape,'ready',round(time.monotonic()-t,2),flush=True)
    for row in o.groups:
        run_group(a,folder,r,data,F,G,row.split('+'),o)
    print('total',round(time.monotonic()-t,1),flush=True)


if __name__=='__main__':
    run(parse().parse_args())
