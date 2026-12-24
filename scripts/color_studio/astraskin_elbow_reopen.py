"""Re-open through studio.Skin. Validate unchanged defaults, film and motion drivers."""
from astraskin_elbow_finish import *
from astraskin_digit_reopen import identity,basis,material,transport

def check(a,lib,p,label):
    edit=from_patch(p,label)
    assert p.actor=='mr-color'
    assert np.array_equal(np.asarray(a.merged),p.source)
    assert np.array_equal(a.first[p.ids[edit.ids]],p.raw[edit.ids])
    t=scope(p,edit,'material')
    ids=p.ids[t.ids]
    before=Skin(a,ids,device='cpu')
    previous=identity(a)
    apply_patch(a,edit.source)
    assert identity(a)==previous
    after=Skin(a,ids,device='cpu')
    raw=posed_block(p,t,edit)
    active=[a.names.index(k)for k in p.active]
    for sheet,src in zip(after.fields,[raw.field,raw.shade]):
        difference=np.max(abs(to_np(sheet)[active]-src))
        assert difference<1.e-6
    film=lib.staged
    src=lib.clock
    assert list(p.labels)==lib.labels
    impact=travel(p,edit.d)
    facts=np.load(OUT/f'{p.name}-base-limb.npz')['stats'][:,0]
    rows=np.unique(np.r_[p.risk,np.arange(47870,47912),np.flatnonzero(facts[:p.dense,0]<.105),np.argsort(-impact[:p.dense])[:120],
                         np.linspace(0,p.dense-1,153,dtype=int)])
    mm=src.matrices(rows)
    ww=complete_weights(a,mm,src.coefs(rows),src.spec['shapes'])
    bind=a.bind(3)
    static=np.vstack([np.zeros(len(a.names)),np.asarray(a.mesh['weights']),coefficients(a,bind[:1],1)]).astype('f')
    items=[('rest',bind,static),('library',mm,ww),('staged34',lib.m[:film],lib.w[:film]),
           ('hinge',lib.m[lib.h:],lib.w[lib.h:])]
    result={}
    tracking=localgraph(t.ids,p.n,p.f)
    params=basis(p.b[t.ids],tracking)
    mesh=Surface(p.b[t.ids],tracking)
    for name,m,w in items:
        before_hits=[];after_hits=[];p0=[];p1=[];drift=[];chord=[];recheck=0.;u0=[];u1=[]
        for k in range(0,len(m),42):
            sel=slice(k,k+42)
            M=m[sel];W0=w[sel]
            if name!='rest':
                check=coefficients(a,M,1)
                recheck=max(recheck,float(np.max(np.abs(W0[:,active]-check[:,active]))))
            q,n=map(to_np,before.evaluate(M,W0))
            v,b=map(to_np,after.evaluate(M,W0))
            assert all(np.isfinite(x).all()for x in (q,n,v,b))
            before_hits.append(mesh.count(q))
            after_hits.append(mesh.count(v))
            drift.append(length(v-q).max(1)*1000.)
            chord.append(length(b-n).max(1))
            p0.append(metrics(q*1000.,n,*t.part))
            p1.append(metrics(v*1000.,b,*t.part))
            u0.append(transport(q*1000.,tracking,params))
            u1.append(transport(v*1000.,tracking,params))
        aa=np.concatenate(p0);bb=np.concatenate(p1)
        dis=np.concatenate(drift);ang=np.concatenate(chord)
        c0=np.concatenate(before_hits);c1=np.concatenate(after_hits)
        r=dict(count=len(m),shapeRecompute=recheck,before=int(c0.sum()),after=int(c1.sum()),
               oldInv=int(aa[:,1].sum()),newInv=int(bb[:,1].sum()),oldMin=aa[:,0].min(),newMin=bb[:,0].min(),
               peakMm=dis.max(),normalChord=ang.max(),materialBefore=material(u0),materialAfter=material(u1))
        print(p.name,name,len(m),'cuts',int(c0.sum()),int(c1.sum()),'neg',r['oldInv'],r['newInv'],'min',round(float(r['newMin']),4),
              'shift',round(float(dis.max()),6),'chord',round(float(ang.max()),5),'input',round(recheck,7),flush=True)
        if name=='rest':
            assert not np.any(dis[:2])and not np.any(ang[:2])
            r['zeroDefaultMm']=dis[:2].max();r['zeroDefaultNormal']=ang[:2].max()
        if name=='hinge':
            for key in ('151','155','158'):
                i=int(key);r['angle'+key]=dict(mm=dis[i],chord=ang[i],min=bb[i,0])
        result[name]=r
    result['manifest']=dict(vertices=len(edit.ids),names=list(map(str,p.names)),totalControls=len(a.names),
                            sha=hashlib.sha256(edit.source.read_bytes()).hexdigest())
    report(f'{p.name}-{label}-reopen',result)

if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('label')
    parser.add_argument('--bank',default='set181')
    parser.add_argument('--stack',default='figure177')
    args=parser.parse_args()
    actor=PAIR[0]
    from astraskin_elbow_current import figure
    a=figure(actor,args.stack)
    lib=library(a,args.bank)
    for side in args.sides:
        p=locations(read(actor,side,args.bank))
        check(a,lib,p,args.label)
        del p
        gc.collect()
