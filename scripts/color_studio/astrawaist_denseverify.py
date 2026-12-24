"""Verify differential motion and crease geometry on exact library/shot samples."""
from astrawaist_densefit import *
from studio import dual_skin,quat
from astrawaist_verify import hands

torch.set_num_threads(2)
set_num_threads(2)


def stacked(a,tags):
    layers=[]
    declared=[]
    for tag in tags:
        assert tag.startswith(PREFIX)
        folder=W/'work'/tag/a.who
        for f in sorted(folder.glob('02-'+tag+'*.npz')):
            with np.load(f) as d:
                names=list(d['names'])
                assert not set(names).intersection(a.names)
                declared+=names
            apply_patch(a,f)
        for f in sorted(folder.glob(tag+'-*.npz')):
            d=archive(f)
            assert np.array_equal(a.first[d['ix']],d['rawIndex'])
            assert not {'baseP','baseN'}.intersection(d)
            layers.append(d)
    names,cols=controls(a)
    assert set(declared).issubset(names)
    live=np.unique(np.concatenate([v['ix'] for v in layers]))
    p=np.zeros((len(cols),len(live),3),dtype='f')
    n=np.zeros_like(p)
    for d in layers:
        rows=[names.index(name) for name in d['names']]
        idx=np.ix_(rows,np.searchsorted(live,d['ix']))
        p[idx]+=d['p']
        n[idx]+=d['n']
    return SimpleNamespace(ix=live,p=p,n=n,names=names,cols=cols,added=declared)


def measure_patch(a,t,halo,exact):
    use=np.zeros(len(a.p),bool)
    use[t.ix]=True
    if exact:
        near=np.isfinite(cKDTree(a.p[t.ix]).query(a.p,distance_upper_bound=halo*.001)[0])
        near&=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
    else:near=use.copy()
    for _ in range(2):
        near[a.edges[near[a.edges].any(1)]]=True
    ids,lut,faces,edges=area(a,near)
    edge=edges[use[ids[edges]].any(1)]
    tri=faces[use[ids[faces]].any(1)]
    p=a.p[ids]*1000.
    u,v=edge.T
    i,j,k=tri.T
    L=np.linalg.norm(p[u]-p[v],axis=1)
    A=np.linalg.norm(np.cross(p[j]-p[i],p[k]-p[i]),axis=1)
    return SimpleNamespace(n=len(ids),ix=ids,lut=lut,edges=edge,faces=tri,uv=indices(edge.T),ijk=indices(tri.T),
              L=tensor(L).clamp_min(.06),A=tensor(A).clamp_min(.04),surface=Surface(p,faces),
              active=use[ids],p=p,full=faces)


def effects(t,F):
    out=[]
    for start in range(0,len(F),168):
        U=F[start:start+168]
        vals=[]
        for x in (t.p*1000.,t.n):
            v=(U@x.reshape(len(U.T),-1)).reshape(len(U),-1,3)
            vals.append(np.sqrt(np.einsum('ijk,ijk->ij',v,v).max(1)))
        out.append(np.stack(vals,1))
    return np.concatenate(out)


def report_delta(a,t,film,motion,pose):
    neutral=coefficients(a,a.bind())[:,t.cols].astype('f')
    print('controls',len(t.cols),'names',len(a.names),'added',t.added,flush=True)
    print('active',len(t.ix),'key mm peak',np.round(np.linalg.norm(t.p*1000.,axis=2).max(),4),
          'norm peak',np.round(np.linalg.norm(t.n,axis=2).max(),4),'neutral',effects(t,neutral)[0],flush=True)
    assert not np.any(neutral)
    for label,basis0 in [('film',film),('library',motion)]:
        v=effects(t,basis0)
        print(label,'peak change quantiles',np.percentile(v,[50,90,99,100],axis=0).round(5).tolist(),
              'worst frame',v.argmax(0),flush=True)
        if label=='library':
            for k in np.argsort(-v[:,0])[:4]:
                print('  ',k,pose.name(k),round(float(v[k,0]),3),flush=True)
    return v


def battery(a):
    file=W/'perform'/'battery'/'pathTrialJ'/(a.who+'-long.npz')
    with np.load(file) as d:
        assert a.joints==list(d['joints'])
        m=d['mat'].astype(float)
        c=complete_weights(a,m,d['w'],d['keys'])
        return a.canonical(m).astype('f'),c,d['labels']


def skin_eval(s,m,c,t):
    M=dual_skin(tensor(m[:,:,:3,:]),tensor(quat(m[:,:,:3,:3])),s.j,s.w,s.d)
    R=M[...,:3]
    U=tensor(c)
    q=s.p+(U@s.fields[0]).view(len(m),-1,3)
    n=s.n+(U@s.fields[1]).view(len(m),-1,3)
    v=(mul3(R,q)+M[...,3])*1000.
    N=unit(mul3(R,n))
    if t is None:return v,N,None,None
    B=U[:,t.cols]
    q[:,t.loc]+=(B@t.pmat).view(len(m),-1,3)
    n[:,t.loc]+=(B@t.nmat).view(len(m),-1,3)
    return v,N,(mul3(R,q)+M[...,3])*1000.,unit(mul3(R,n))


def quality(p,q,N):
    e,b,c,d=measure(p,q,N)
    values=[]
    for eps1,eps2 in ((.72,.47),(1.5,2.5)):
        A=p.A>eps2;L=p.L>eps1
        values+=[((e>2.)&L).sum(1),((e<.35)&L).sum(1),((c<0.)&A).sum(1),
                 ((b<.13)&A).sum(1),((d<.10)&A).sum(1),((c<.6)&A).sum(1)]
    le=(((e-1.92).relu()+(.395-e).relu())*(p.L>.72)).square()
    lt=((.18-b).relu().square()+.19*(.5-c).relu().square())*(p.A>.47)
    summary=torch.stack([*values,le.sum(1),lt.sum(1),le.max(1).values,lt.max(1).values],1)
    top=torch.stack([le.argmax(1),lt.argmax(1)],1)
    return to_np(summary),to_np(top)


def target_rows(a,r,P,step,n,effect):
    d=archive(path(a.who,'Raw'))
    risk=d['checked']
    around=(risk[:,None]+np.arange(-2,3)).clip(0,len(P)-1).ravel()
    U=P.astype(float)
    X=U.T@U/len(U)+np.eye(U.shape[1])*.0002
    x,v=np.linalg.eigh(X)
    V=(P@v/np.sqrt(x)).astype('f')
    buckets=np.arange(0,len(V),4)
    score=1.+np.sqrt(effect[:,0])
    pick=sample(V,buckets,n,score)
    subset=np.unique(np.r_[risk,pick,around,np.argsort(-effect[:,0])[:56],np.arange(0,len(V),step)])
    return subset


def audit(a,r,p,t,o,phase,rows,movie):
    start=time.monotonic()
    s=Skin(a,p.ix)
    t.loc=indices(p.lut[t.ix])
    t.pmat=tensor(t.p).flatten(1)
    t.nmat=tensor(t.n).flatten(1)
    groups=['old','new'] if o.before else ['new']
    data={k:[] for k in groups}
    top={k:[] for k in groups}
    contact={k:[] for k in groups}
    shift=[]
    for n in range(0,len(rows),48):
        ri=rows[n:n+48]
        if movie is not None:
            m,c=movie[0][ri],movie[1][ri]
        else:m,c=read(a,r,ri)
        q0,n0,q,N=skin_eval(s,m,c,t)
        pd=(q-q0).norm(dim=-1)
        nd=dot(N,n0)
        shift.append(to_np(torch.stack([pd.max(1).values,nd.min(1).values],1)))
        for group in groups:
            value,normal=(q0,n0) if group=='old' else (q,N)
            scores,idx=quality(p,value,normal)
            data[group].append(scores)
            top[group].append(idx)
            if o.scan and (group=='new' or phase=='film' or o.baseline):
                i,iv=collect(to_np(value),p.surface,ri)
                if len(i):contact[group].append(np.c_[i,p.ix[iv]])
        if (n%2400==0 or n+48>=len(rows)):
            print(phase,n,len(rows),'sec',round(time.monotonic()-start,1),flush=True)
    motion=np.concatenate(shift)
    angle=np.degrees(np.arccos(motion[:,1].clip(-1.,1.)))
    print(phase,'physical displacement and normal-angle peak',
          np.percentile(np.c_[motion[:,0],angle],[50,95,100],axis=0).round(5).tolist(),flush=True)
    for group in groups:
        stats=np.concatenate(data[group])
        sums=stats.sum(0)
        best=np.concatenate(top[group])
        detail=dict(stats=stats,which=rows,top_edge=p.ix[p.edges[best[:,0]]],
                    top_tri=p.ix[p.faces[best[:,1]]],motion=motion)
        power=stats[:,12]+stats[:,13]
        print(phase,group,'active fans',len(p.edges),len(p.faces),'strain counts',
              np.rint(sums[:12]).astype(int).tolist(),'overall losses',sums[12:].round(2).tolist(),flush=True)
        print('   hard poses',np.any(stats[:,:5],1).sum(),np.any(stats[:,6:11],1).sum(),
              'highest',rows[np.argsort(-power)[:8]],flush=True)
        if contact[group]:
            z=np.concatenate(contact[group])
            d=classify(a,z[:,0],z[:,1:])
            cluster,spread=zones(a,d['iv'],d)
            summary(a,d)
            use=spread<10.
            print('  local cuts A/B/poses',[(x,int((use&(d['bound']<=x)).sum()),len(np.unique(d['rows'][use&(d['bound']<=x)])))
                for x in [20,35,55,75,97,115]],flush=True)
            detail.update(**d,zone=cluster,spread=spread)
        elif o.scan and (group=='new' or phase=='film' or o.baseline):print('  crossings clear',flush=True)
        np.savez_compressed(path(a.who,o.tag,phase+'-'+group+'.npz'),**detail)


def run_verify(o):
    a=ready(o.who,BASE[o.who])
    r=Reader(a,'set100')
    t=stacked(a,o.layer)
    p=measure_patch(a,t,o.halo,o.halo>0.)
    F,G=basis(a,r)
    movement=report_delta(a,t,F,G,r)
    print('geometry',p.n,'vertices',len(p.full),'full faces',flush=True)
    if o.film:
        M,C,L=take_data(a,'staged34')
        movie=(a.canonical(M.astype(float)).astype('f'),C)
        audit(a,r,p,t,o,'film',np.arange(len(M)),movie)
    if o.battery:
        M,C,L=battery(a)
        y=effects(t,C[:,t.cols])
        print('old stress bank peak delta',np.percentile(y,[50,90,99,100],axis=0).round(4).tolist(),
              L[np.argmax(y[:,0])],flush=True)
        if o.battery>1:
            audit(a,r,p,t,o,'bank',np.arange(len(M)),(M,C))
    if o.library:
        if o.library=='full':rows=np.arange(len(G))
        elif o.library=='spread':rows=target_rows(a,r,G,o.interval,o.extra,movement)
        elif o.library=='risk':rows=archive(path(o.who))['checked']
        else:rows=archive(path(o.who,o.library,'library-new.npz'))['which']
        audit(a,r,p,t,o,'library',rows,None)
    if o.palms:
        a.morphs('POSITION')[np.ix_(t.cols,t.ix)]+=t.p
        report=hands(a,'staged34')
        path(a.who,o.tag,'hands.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--layer',required=True,nargs='+')
    ap.add_argument('--who',default='ms-color',choices=PAIR)
    ap.add_argument('--film',action='store_true')
    ap.add_argument('--battery',type=int,default=0)
    ap.add_argument('--library')
    ap.add_argument('--palms',action='store_true')
    ap.add_argument('--before',action='store_true')
    ap.add_argument('--scan',action='store_true')
    ap.add_argument('--baseline',action='store_true')
    ap.add_argument('--halo',type=float,default=0.)
    ap.add_argument('--interval',type=int,default=83)
    ap.add_argument('--extra',type=int,default=154)
    run_verify(ap.parse_args())
