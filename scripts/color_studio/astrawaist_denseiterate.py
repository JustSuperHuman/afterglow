"""Use exact sampled residuals and guards on a previously fitted motion layer."""
from astrawaist_denseverify import *
import astrawaist_densefair as fairness

torch.set_num_threads(2)
set_num_threads(2)


def measure_crease(a,r,o):
    """Seed from every affected material element in a named motion window."""
    x,y,z=a.p.T
    region=boundary(a)&(abs(x)<.094)&(y>a.hy-.229)&(y<a.hy+.013)&(z>-.134)
    if o.posterior:
        # Distinct from the upper lateral fan response. The short leg
        # underneath the gluteal fold rotates deep into this contact.
        region=boundary(a)&(x>.075)&(x<.212)&(z<.002)&(y>a.hy-.202)&(y<a.hy-.012)
    if o.anterior:
        region=boundary(a)&(abs(x)<.080)&(z>.047)&(y>a.hy-.180)&(y<a.hy-.020)
    ids=np.flatnonzero(region)
    p=measure_patch(a,SimpleNamespace(ix=ids),0.,False)
    s=Skin(a,p.ix)
    chosen=np.unique(o.targets)
    m,c=read(a,r,chosen)
    q,N=s.evaluate(m,c)
    e,b,h,d=measure(p,q*1000.,N)
    strained=(((e>1.96)|(e<.36))&(p.L>.72)).any(0)
    creased=(((b<.145)|(d<.115)|(h<.315))&(p.A>.47)).any(0)
    vertices=np.unique(np.r_[p.ix[p.edges[to_np(strained)]].ravel(),
                               p.ix[p.faces[to_np(creased)]].ravel()])
    vertices=vertices[region[vertices]]
    print('crease selection',len(vertices),'hot sites on',len(chosen),'source frames',flush=True)
    if len(vertices):
        print('  limits mm',np.round(1000.*a.p[vertices].min(0),1),
              np.round(1000.*a.p[vertices].max(0),1),flush=True)
    return vertices


def select_seed(a,t,d,original,keys,o):
    initial=np.unique(original['iv'][np.isin(original['zone'],keys)])
    if not len(initial):return None
    use=np.isfinite(cKDTree(a.p[initial]).query(a.p,distance_upper_bound=.001*o.around)[0])
    keep=np.zeros(len(a.p),bool)
    keep[t.ix]=True
    use&=keep
    use[a.edges[use[a.edges].any(1)]]=True
    edge=use[d['top_edge']].any(1)
    tri=use[d['top_tri']].any(1)
    e0=(d['stats'][:,14]>.00015)&edge
    f0=(d['stats'][:,15]>.0001)&tri
    if o.focus_hard:
        e0&=d['stats'][:,:2].sum(1)>0.
        f0&=d['stats'][:,2:5].sum(1)>0.
    hot=np.unique(np.r_[d['top_edge'][e0].ravel(),d['top_tri'][f0].ravel()])
    if o.preserve:
        aux=o.guard_data
        active=aux['stats'][:,:5].sum(1)>0.
        for field in ('top_edge','top_tri'):
            element=aux[field]
            marked=active&use[element].any(1)
            if np.any(marked):hot=np.union1d(hot,element[marked].ravel())
        if 'rows' in aux:
            cmask=(aux['bound']<=o.aux_cap)&use[aux['iv']].any(1)&(aux['spread']<10.)
            if np.any(cmask):hot=np.union1d(hot,aux['iv'][cmask].ravel())
    contact=None
    if 'rows' in d:
        sel=(d['bound']<=o.cap)&(d['spread']<10.)&np.isin(d['zone'],keys)
        if o.targets:sel&=np.isin(d['rows'],o.targets)
        if o.central and 'clipped' in d:sel&=~d['clipped']
        if np.any(sel) and not o.contact_only:
            active=use[d['iv']].any(1)
            connected=np.isin(d['cc'],np.unique(d['cc'][active&sel]))
            sel&=connected
        if np.any(sel):
            contact={k:d[k][sel] for k in ('rows','iv','cc')}
            hot=np.union1d(hot,contact['iv'].ravel())
    if o.contact_only:
        if contact is None:return None
        hot=np.unique(contact['iv'])
    elif o.targets:
        at=np.isin(d['which'],o.targets)
        hot=np.unique(np.r_[d['top_edge'][at&e0].ravel(),d['top_tri'][at&f0].ravel(),
                            contact['iv'].ravel() if contact is not None else np.empty(0,int)])
    if o.densify:hot=np.union1d(hot,o.spots)
    if o.posterior or o.anterior:
        hot=o.spots
        contact=None
        use=np.zeros(len(a.p),bool)
        use[hot]=True
        for _ in range(2):use[a.edges[use[a.edges].any(1)]]=True
        edge=use[d['top_edge']].any(1)
        tri=use[d['top_tri']].any(1)
    if not len(hot):return None
    score=np.zeros(int(d['which'].max())+1)
    e=d['stats'][:,12];f=d['stats'][:,13]
    score[d['which']]=np.sqrt(np.maximum(e*edge+f*tri,0.))
    o.reversed=d['which'][(d['stats'][:,2]>0.)&tri] if o.include_reversed else np.empty(0,int)
    return hot,score,contact


def planes(a,r,delta,o):
    if delta is not None:
        obs=constraints(a,r,delta['rows'],delta['iv'],delta['cc'],margin=o.margin)
        if o.immediate:
            # At a barely grazing crease the current separating normal is
            # much more reliable than an axis found after opening the hip.
            rows,rr=np.unique(delta['rows'],return_inverse=True)
            ids,iv=lookup(delta['iv'])
            m,c=read(a,r,rows)
            q=samples(a,m,c,ids)
            axis,gap=separating(q,iv,rr)
            peak=np.zeros(delta['cc'].max()+1)
            np.maximum.at(peak,delta['cc'],-gap)
            shallow=peak[delta['cc']]<o.immediate
            margin=min(.084,o.margin)
            obs['axis'][shallow]=axis[shallow]
            obs['opening'][shallow]=margin
            obs['peak'][shallow]=margin-gap[shallow]
            print('  near contacts',int(shallow.sum()),'of',len(gap),flush=True)
        allowed=(obs['peak']<o.peak)&(obs['opening']>0.)
        raw={k:obs[k][allowed] for k in ('rows','iv','axis','opening')}
    else:
        raw=dict(rows=np.empty(0,int),iv=np.empty((0,5),int),axis=np.empty((0,3)),opening=np.empty(0))
    raw['weight']=np.ones(len(raw['rows']))
    return raw


def training(a,r,F,G,hot,score,raw,o):
    coverage=np.flatnonzero(score>0.)
    if not len(coverage):coverage=np.arange(0,len(G),35)
    H=whitening(F,G,coverage,o)
    # A small set of neighboring source frames is already fitted by the
    # path solver. Suppress responses along these combinations of controls.
    hold=np.empty(0,int)
    if o.anchors:
        hold=np.unique(np.add.outer(o.anchors,np.arange(-o.wing,o.wing+1)).clip(0,len(G)-1))
        pinned=G[hold].astype(float)@H
        e,P=np.linalg.eigh((pinned.T@pinned)*(o.pin_weight/len(hold)))
        H=(H@P)/np.sqrt(1.+np.maximum(e,0.))[None,:]
    X=(G@H).astype('f')
    risk=sample(X,coverage,o.hot,.15+score)
    guards=sample(X,np.arange(0,len(G),3),o.guard)
    trim=np.asarray(o.trim_rows or [],dtype=int)
    targets=np.asarray(o.targets or [],dtype=int)
    return np.unique(np.r_[risk,guards,raw['rows'],hold,o.reversed,trim,targets]),H


def grade(r,sel,S,score,live,o):
    main=sel<r.steps[-1]
    w=np.where(main,1.,max(.16,o.shield*.47))
    penalties=np.array([.32,.42,5.6,.14,.91,.0017])
    val=np.sum(w*(S@penalties+score*2.3))
    if live is not None:
        active=live['rows']<r.steps[-1]
        small=live['bound']<=35.
        val+=o.contact_cost*len(np.unique(live['rows'][active]))
        val+=.065*np.sum(active)+.12*np.sum(active&small)
        if o.preserve:val+=o.shield*len(np.unique(live['rows'][~active&small]))
    return val


def stress_sites(p,o):
    o.force=None
    if not o.preserve:return
    d=o.guard_data
    use=(p.lut[d['top_edge']]>=0).all(1)|(p.lut[d['top_tri']]>=0).all(1)
    penalty=np.where(use,d['stats'][:,12]+d['stats'][:,13],0.)
    hot=np.flatnonzero(penalty>.0006)
    chosen=d['which'][hot[np.argsort(-penalty[hot])[:o.preserve]]]
    if 'rows' in d:
        inside=(p.lut[d['iv']]>=0).all(1)
        active=(d['spread']<10.)&(d['bound']<=o.aux_cap)&inside
        active&=~np.isin(d['rows'],o.guard_exclude)
        more=np.unique(d['rows'][active])
        chosen=np.union1d(chosen,more)
    o.force=chosen


def preserve(p,s,prior,plane,o):
    # In an earlier library where this patch was already clear, retain the
    # original side of the cloth under the newly added motion response.
    if not o.preserve or 'rows' not in o.guard_data:return plane
    d=o.guard_data
    inside=(p.lut[d['iv']]>=0).all(1)
    active=(d['spread']<10.)&(d['bound']<=o.aux_cap)&inside&np.isin(d['rows'],s.bank)
    active&=~np.isin(d['rows'],o.guard_exclude)
    if not np.any(active):return plane
    offset=len(s.sel)-len(s.bank)
    motion=o.battery[1][s.bank][:,p.cols]@prior.reshape(len(p.cols),-1)
    original=s.q[offset:]-mul3(s.R[offset:],tensor(motion.reshape(len(s.bank),-1,3)))
    slot=np.searchsorted(s.bank,d['rows'][active])
    iv=d['iv'][active]
    axis,gap=separating(to_np(original),p.lut[iv],slot)
    keep=gap>.004
    opening=np.minimum(.68*gap,.17)
    add=dict(rows=s.sel[offset+slot],iv=iv,axis=axis,opening=opening,weight=np.ones(len(iv))*.72)
    print('  reference preservation',keep.sum(),'pairs on',len(np.unique(slot[keep])),'poses',flush=True)
    return {k:np.concatenate([v,add[k][keep]]) for k,v in plane.items()}


def strengthen(p,s,values,n,o):
    if not o.shield or not o.preserve:return values
    eligible=o.guard_data['stats'][s.bank,:5].sum(1)>0.
    boost=np.r_[np.zeros(len(s.sel)-len(s.bank),bool),eligible]
    keep=boost[values//n]
    # Repeated constraints increase the penalty only on previously difficult
    # stress samples. Motion and material coordinates are still shared.
    return np.r_[values,np.tile(values[keep],o.shield)]


def guard_planes(a,r,p,plane,o):
    """Keep a known clean pair in its starting material order."""
    pools=[]
    for test in o.guard_cuts:
        d=archive(path(a.who,test,'library-new.npz'))
        if 'rows' not in d:continue
        keep=(d['bound']<=o.cap)&(d['spread']<10.)
        ix=p.lut[d['iv']]
        keep&=(ix>=0).all(1)&(p.mask[ix].max(1)>.025)
        if 'clipped' in d:keep&=~d['clipped']
        if keep.any():pools.append(np.c_[d['rows'][keep],d['iv'][keep]])
    if not pools:return plane
    found=np.unique(np.concatenate(pools),axis=0)
    rows=found[:,0];iv=found[:,1:]
    idx,rr=np.unique(rows,return_inverse=True)
    ids,ii=lookup(iv)
    m,c=read(a,r,idx)
    q=samples(a,m,c,ids)
    axis,gap=separating(q,ii,rr)
    safe=gap>.002
    if not safe.any():return plane
    add=dict(rows=rows,iv=iv,axis=axis,opening=np.minimum(.18,.82*gap),
             weight=np.ones(len(gap))*o.guard_gain)
    print('  tested ready contacts',int(safe.sum()),'on',len(np.unique(rows[safe])),'poses',flush=True)
    return {k:np.concatenate([v,add[k][safe]]) for k,v in plane.items()}


def run_pass(a,folder,t,r,F,G,data,source,keys,o):
    start=time.monotonic()
    chosen=select_seed(a,t,data,source,keys,o)
    if chosen is None:return
    hot,score,contact=chosen
    plane=planes(a,r,contact,o)
    p=patch(a,keys,hot,o)
    if o.guard_cuts:plane=guard_planes(a,r,p,plane,o)
    selected,H=training(a,r,F,G,hot,score,plane,o)
    s=scene(a,p,r,selected,H,G)
    stress_sites(p,o)
    append_guards(a,p,r,s,H,o)
    if o.fair:fairness.fair_field(a,p,s,o)
    if o.trim_rows:
        # Restrict an isolated extrapolation of the previous update in a
        # non-contact pose. Retain the existing reference shape and motion.
        assert not o.fair
        prior_file=W/'work'/o.src/a.who/(o.src+'-Crease.npz')
        last=archive(prior_file)
        loc=p.lut[last['ix']]
        live=loc>=0
        tid=np.searchsorted(s.sel,o.trim_rows)
        U=G[o.trim_rows][:,[t.names.index(k) for k in last['names']]]
        diff=(U@last['p'][:,live].reshape(len(U.T),-1)).reshape(len(tid),-1,3)*1000.
        size=np.linalg.norm(diff,axis=2)
        ri,vi=np.where((size>o.trim_limit)&(p.mask[loc[live]]>.12))
        if len(vi):
            j=loc[live][vi]
            source=diff[ri,vi]*(1.-o.trim_limit/size[ri,vi])[:,None]
            goal=np.einsum('nij,nj->ni',s.R.numpy()[tid[ri],j],source)
            ids=tid[ri]*p.n+j
            s.fair=SimpleNamespace(ri=np.arange(len(j)),data=np.ones(len(j)),ids=ids,
                                   residue=goal.astype('f'),weight=np.ones((len(j),1),'f')*o.trim_weight,
                                   samples=ids)
            print('  controlled extrapolation',len(ids),'points',float(size.max()),flush=True)
    print('region',p.id,'hot spots',len(hot),'vertices',p.n,'poses',len(s.sel),
          'planes',len(plane['rows']),'setup',round(time.monotonic()-start,2),flush=True)
    # Restrict the emergency exercise cap to all locally affected frames.
    prior=np.zeros((len(F.T),p.n,3),'f')
    match=p.lut[t.ix]
    idx=match>=0
    prior[:,match[idx]]=t.p[:,idx]*1000.
    plane=preserve(p,s,prior,plane,o)
    film=(F@prior.reshape(len(F.T),-1)).reshape(len(F),p.n,3)
    film_rows=np.linalg.norm(film,axis=2).max(1)
    watch=np.argsort(-film_rows)[:32]
    watch=watch[film_rows[watch]>.069]
    E,T,S,loss=inspect(p,s.q,s.N,expand=.66)
    live=local(a,p,s.sel,s.q,o)
    best=grade(r,s.sel,S,loss,live,o)+fairness.score(s,s.q)
    print('  initial score',round(best,2),flush=True)
    U=torch.zeros((len(H),p.n,3))
    result=None
    for step in range(o.rounds):
        o.film_offset=film[watch]
        if not len(E)+len(T)+len(plane['rows']):break
        Ee=strengthen(p,s,E,len(p.L),o)
        Tt=strengthen(p,s,T,len(p.A),o)
        U=solve(p,s,plane,Ee,Tt,U,o,o.pressure*(1.+step*.48),F[watch]@H)
        V=U*tensor(p.mask)[:,None]
        q=geometry(p,s,V)
        e0,t0,counts,cost=inspect(p,q,s.N,expand=.44)
        E=np.union1d(E,e0);T=np.union1d(T,t0)
        live=local(a,p,s.sel,q,o)
        delta=to_np((s.H@V.flatten(1)).view_as(V))
        changed=(F@delta.reshape(len(H),-1)).reshape(len(F),p.n,3)
        film_rows=np.linalg.norm(changed+film,axis=2).max(1)
        pick=np.argsort(-film_rows)[:32]
        watch=np.union1d(watch,pick[film_rows[pick]>.068])
        quality=grade(r,s.sel,counts,cost,live,o)+fairness.score(s,q)
        print('  step',step,'film',round(float(film_rows.max()),4),'score',round(float(quality),2),flush=True)
        if quality<best:
            best=quality
            result=delta
        if step<o.rounds-1:plane=protect(a,r,p,s,plane,live,o)
    if result is None:
        print('  no material improvement',flush=True)
        return
    result[np.abs(result).max(2)<o.truncate]=0.
    mask=np.max(np.abs(result),axis=(0,2))>0.
    d=result[:,mask]*.001
    where=folder/(o.dest+'-'+p.id+'.npz')
    ix=p.ix[mask]
    np.savez_compressed(where,ix=ix,rawIndex=a.first[ix],p=d,n=np.zeros_like(d),names=t.names)
    apply_patch(a,where)
    keep=np.union1d(t.ix,ix)
    total=np.zeros((len(t.names),len(keep),3),'f')
    total[:,np.searchsorted(keep,t.ix)]=t.p
    total[:,np.searchsorted(keep,ix)]+=d
    t.ix=keep;t.p=total
    print('  material update',len(ix),'score',round(float(best),2),'sec',round(time.monotonic()-start,1),flush=True)


def refine(o):
    assert o.dest.startswith(PREFIX)
    assert o.src==o.layers[-1]
    a,folder=start(o.who,o.src,o.dest)
    r=Reader(a,o.timeline)
    F,G=basis(a,r)
    if o.stress or o.extreme:
        M,C,L=battery(a)
        B=C[:,controls(a)[1]].astype(float)
        o.extra_cov=B.T@B/len(B)
        if o.extreme:o.battery=(M,C)
    names,cols=controls(a)
    corrective=[]
    for layer in o.layers:
        for where in sorted(folder.glob(layer+'-*.npz')):
            d=archive(where)
            # A final sub-millimetre guard leaves the previously fitted
            # custom normals untouched. The loaded actor already has them.
            assert o.keep_light or not np.any(d['n'])
            corrective.append(d)
    ids=np.unique(np.concatenate([d['ix'] for d in corrective]))
    delta=np.zeros((len(names),len(ids),3),dtype='f')
    for d in corrective:
        delta[np.ix_([names.index(k) for k in d['names']],np.searchsorted(ids,d['ix']))]+=d['p']
    t=SimpleNamespace(p=delta,ix=ids,names=names)
    data=archive(path(o.who,o.audit,'library-new.npz'))
    if o.densify:
        assert o.targets and o.central and len(o.groups)==1
        o.spots=measure_crease(a,r,o)
    if o.contact_audit:
        belt=archive(path(o.who,o.contact_audit,'library-new.npz'))
        for k in ('rows','iv','span','dist','bound','cc','xyz','group','zone','spread','clipped','edited'):
            data.pop(k,None)
            if k in belt:data[k]=belt[k]
    if o.preserve:
        assert o.extreme
        o.guard_data=archive(path(o.who,o.bank_audit or o.audit,'bank-new.npz'))
        old=archive(path(o.who,o.bank_audit or o.audit,'bank-old.npz'))
        o.guard_exclude=old['rows'][old['bound']<=o.aux_cap] if 'rows' in old else np.empty(0,int)
    source=archive(path(o.who,'Raw','planes.npz'))
    for k in o.groups:run_pass(a,folder,t,r,F,G,data,source,k.split('+'),o)


if __name__=='__main__':
    ap=parse()
    ap.add_argument('--layers',required=True,nargs='+')
    ap.add_argument('--audit',required=True)
    ap.add_argument('--bank-audit')
    ap.add_argument('--contact-audit')
    ap.add_argument('--guard-cuts',nargs='+')
    ap.add_argument('--guard-gain',type=float,default=3.)
    ap.add_argument('--timeline',default='set100')
    ap.add_argument('--include-reversed',action='store_true')
    ap.add_argument('--central',action='store_true')
    ap.add_argument('--densify',action='store_true')
    ap.add_argument('--posterior',action='store_true')
    ap.add_argument('--anterior',action='store_true')
    ap.add_argument('--targets',nargs='+',type=int)
    ap.add_argument('--anchors',nargs='+',type=int)
    ap.add_argument('--wing',type=int,default=4)
    ap.add_argument('--pin-weight',type=float,default=325000.)
    ap.add_argument('--trim-rows',nargs='+',type=int)
    ap.add_argument('--trim-weight',type=float,default=1.72)
    ap.add_argument('--trim-limit',type=float,default=2.08)
    ap.add_argument('--around',type=float,default=24.)
    ap.add_argument('--margin',type=float,default=.16)
    ap.add_argument('--immediate',type=float,default=0.)
    ap.add_argument('--preserve',type=int,default=0)
    ap.add_argument('--contact-only',action='store_true')
    ap.add_argument('--keep-light',action='store_true')
    ap.add_argument('--focus-hard',action='store_true')
    ap.add_argument('--new-only',action='store_true')
    ap.add_argument('--contact-cost',type=float,default=7.8)
    ap.add_argument('--shield',type=int,default=0)
    ap.add_argument('--aux-cap',type=float,default=35.)
    ap.add_argument('--fair',type=float,default=0.)
    ap.add_argument('--width',type=float,default=3.85)
    ap.add_argument('--relief',type=float,default=.56)
    ap.add_argument('--max-fair',type=int,default=7000)
    refine(ap.parse_args())
