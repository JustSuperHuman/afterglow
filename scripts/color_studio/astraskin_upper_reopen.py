"""Independent verification by studio.Skin of serialized cap payloads, including temporal coherence."""
from astraskin_upper_finish import *
from astraskin_digit_reopen import identity,basis,material,transport

def report_upper(name,data):
    (OUT/(name+'.json')).write_text(json.dumps(data,indent=2,default=lambda x:x.tolist()))
def compute_cov(q,n,rows,theta):
    k=np.diff(rows)==1
    if theta is None:
        dt=np.ones(len(k),float)
    else:
        dt=np.diff(theta)
        k=(dt>0.)&(theta[:-1]>=147.)
    v=(q[1:]-q[:-1])/dt[:,None,None]
    w=length(n[1:]-n[:-1])/dt[:,None]
    a=v[1:]-v[:-1]
    double=k[1:]&k[:-1]
    speed=length(v[k])
    prior=length(a[double])
    return dict(samples=int(k.sum()),maxSpeed=speed.max(),p99Speed=np.percentile(speed,99.),maxTurn=w[k].max(),
                p99Turn=np.percentile(w[k],99.),p99SpeedChange=np.percentile(prior,99.),maxSpeedChange=prior.max())
def replay(a,lib,p,label):
    d=result(p,label)
    mask=np.zeros(p.n,bool)
    mask[d.ids]=True
    f=p.f[mask[p.f].any(1)]
    region_ids=np.unique(f)
    index=np.full(p.n,-1,int);index[region_ids]=np.arange(len(region_ids))
    w=arm_weights(p)
    test=arm_weights(p)[f].max(1)>.115
    assert test.all()
    tri=index[f]
    src=lib.clock
    risk=shots(p)
    active=[a.names.index(k)for k in p.active]
    cover=np.flatnonzero(p.weights[:p.dense,list(p.active).index('Bend'+p.side+'Elbow158')]>0.)
    bands=np.unique(np.clip(cover[:,None]+np.arange(-3,4),0,p.dense-1).ravel())
    rows=np.unique(np.r_[bands,p.risk,p.exterior,np.arange(53610,53629),np.flatnonzero(risk.stats[:p.dense,0]<.044),
                         np.arange(0,p.dense,679)])
    assert np.array_equal(a.first[p.ids[d.ids]],p.raw[d.ids])
    assert np.array_equal(np.asarray(a.merged),p.source)
    assert list(p.labels)==lib.labels
    raw=SimpleNamespace(ids=region_ids,index=index)
    ref=posed_block(p,raw,d)
    zero=Skin(a,p.ids[region_ids],device='cpu')
    state=identity(a)
    apply_patch(a,d.source)
    assert state==identity(a)
    cooked=Skin(a,p.ids[region_ids],device='cpu')
    for sheet,expected in zip(cooked.fields,[ref.field,ref.shade]):
        assert np.max(abs(to_np(sheet)[active]-expected))<1.e-6
    m=src.matrices(rows)
    vals=complete_weights(a,m,src.coefs(rows),src.spec['shapes'])
    bind=a.bind(3)
    static=np.vstack([np.zeros(len(a.names)),np.asarray(a.mesh['weights']),coefficients(a,bind[:1],1)]).astype('f')
    order=np.argsort(p.angles)
    sections=[('rest',np.arange(3),bind,static),('library',rows,m,vals),
              ('staged34',p.film[:p.staged],lib.m[:p.staged],lib.w[:p.staged]),
              ('hinge',p.axis[order],lib.m[lib.h:][order],lib.w[lib.h:][order])]
    key=p.name+'-'+label
    metadata=dict(sha256=hashlib.sha256(d.source.read_bytes()).hexdigest(),vertices=len(d.ids),
                  controls=len(d.d),names=p.names.tolist(),originalCount=len(a.names),source=p.source.tolist(),
                  moving=int(np.any(d.d!=0.,axis=(0,2)).sum()),origin='unbaked build190'if p.name.endswith('set197')else 'unbaked figure177 + skinAstraElbowBest',
                  bounds=[p.b[d.ids].min(0),p.b[d.ids].max(0)],armWeight=w[d.ids].min())
    result_data=dict(manifest=metadata)
    moments=basis(p.b[region_ids],tri)
    tests=tables(p,f)
    t=(index[tests[0]],tests[1],tri,tests[3])
    mh=Surface(p.b[region_ids],tri)
    arm_region=(w>.54)&(p.offset[:,0]>0.)&(p.offset[:,0]<157.)
    for name,idx,M,T in sections:
        check=0.
        cuts=[[],[]];material_stats=[[],[]];health=[[],[]]
        shift=[];angle=[];center=[];squared=[]
        record=[[],[],[],[]]
        temporal_rows=[]
        for j in range(0,len(M),53):
            sl=slice(j,j+53)
            mm,tt=M[sl],T[sl]
            if name!='rest':
                pred=coefficients(a,mm,1)
                check=max(check,float(np.max(abs(tt[:,active]-pred[:,active]))))
            x,h=map(to_np,zero.evaluate(mm,tt))
            y,g=map(to_np,cooked.evaluate(mm,tt))
            x=x*1000.;y=y*1000.
            assert all(np.isfinite(item).all()for item in [x,h,y,g])
            for k,(q,n)in enumerate([(x,h),(y,g)]):
                cuts[k].append(mh.count(q))
                material_stats[k].append(transport(q,tri,moments))
                health[k].append(metrics(q,n,*t))
            delta=y-x
            shift.append(length(delta).max(1))
            angle.append(length(g-h).max(1))
            center.append(length(delta[:,arm_region[region_ids]].sum(1))/arm_region.sum())
            squared.append(dot(delta,delta).mean(1))
            if name in ('hinge','library'):
                use=np.isin(idx[sl],bands)if name=='library'else p.angles[idx[sl]-p.hinge]>=146.
                if np.any(use):
                    arm=mm[use,a.idx[p.side+'Arm']]
                    R=arm[:,:3,:3]
                    b=arm[:,:3,3]*1000.
                    for sheet,points,off in zip(record,[x,h,y,g],[b,b*0.,b,b*0.]):
                        sheet.append((points[use]-off[:,None])@R)
                    temporal_rows.append(idx[sl][use])
        drift=np.concatenate(shift);chord=np.concatenate(angle);mid=np.concatenate(center);s2=np.concatenate(squared)
        hit=[np.concatenate(group)for group in cuts];stats=[np.vstack(group)for group in health]
        def summarize(sel):
            if not np.any(sel):return None
            ids=idx[sel];sel=np.flatnonzero(sel)
            z=[group[sel]for group in stats]
            rate=drift[sel];a0=sel[rate.argmax()]
            marker='rest' if name=='rest'else source_name(p,int(idx[a0]))
            return dict(count=len(sel),beforeCuts=int(hit[0][sel].sum()),afterCuts=int(hit[1][sel].sum()),
                        beforeNeg=int(z[0][:,1].sum()),afterNeg=int(z[1][:,1].sum()),
                        beforeMin=z[0][:,0].min(),afterMin=z[1][:,0].min(),peakMm=rate.max(),peakRow=int(idx[a0]),peakLabel=marker,
                        rmsMm=np.sqrt(s2[sel].mean()),centerMm=mid[sel].max(),maxDegrees=np.rad2deg(2.*np.arcsin(chord[sel].max()*.5)),
                        materialBefore=material([np.vstack(material_stats[0])[sel]]),materialAfter=material([np.vstack(material_stats[1])[sel]]))
        data=summarize(np.ones(len(idx),bool))
        data.update(recomputedShapesMaxError=check)
        if name=='rest':
            assert not drift[:2].any()and not chord[:2].any()
            data.update(zeroDefault=bool(drift[:2].max()==0. and chord[:2].max()==0.))
        if name=='staged34':
            labels=p.labels[:p.staged]
            data['slugs']={slug:summarize(np.char.startswith(labels,'staged34/'+slug+'/'))for slug in sorted(set(x.split('/')[1]for x in labels))}
        if name in ('library','hinge') and temporal_rows:
            mask_rows=np.concatenate(temporal_rows)
            u,r,v,s=[np.concatenate(group)for group in record]
            theta=p.angles[mask_rows-p.hinge]if name=='hinge' else None
            data['temporalBefore']=compute_cov(u,r,mask_rows,theta)
            data['temporalAfter']=compute_cov(v,s,mask_rows,theta)
            if name=='library':data['strong']=summarize(np.isin(idx,cover))
            if name=='hinge':data['deep']=summarize(p.angles[idx-p.hinge]>=151.)
        result_data[name]=data
        print('direct',p.side,name,len(idx),'cuts',data['beforeCuts'],data['afterCuts'],'inv',data['beforeNeg'],data['afterNeg'],
              'shift',round(float(data['peakMm']),4),'center',round(float(data['centerMm']),4),
              'normal',round(float(data['maxDegrees']),3),'coeff',round(check,7),flush=True)
        np.savez(OUT/f'{key}-{name}-reopen.npz',rows=idx,before=stats[0],after=stats[1],cuts=hit,shift=drift,chord=chord,center=mid)
    report_upper(key+'-reopen',result_data)
if __name__=='__main__':
    cli=select_arguments();cli.add_argument('label')
    cli.add_argument('--bank',default='set181')
    args=cli.parse_args()
    a=combined(args.bank)
    lib=library(a,args.bank)
    for side in args.sides:
        p=upper(side,args.bank,keys='all')
        replay(a,lib,p,args.label)
        del p
        gc.collect()
