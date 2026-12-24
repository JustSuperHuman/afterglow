"""Independent original Skin and coefficient replay against the serialized patch.
No source models are written. Use the welded unbaked high152 identity directly.
"""
import hashlib
from astraskin_digit_finish import *
from studio import Skin
from fit import apply_patch

def basis(b,f):
    a,c,d=f.T
    u=b[c]-b[a];v=b[d]-b[a]
    x=length(u)
    s=dot(u,v)/np.maximum(1.e-7,x)
    h=np.sqrt(np.maximum(1.e-12,dot(v,v)-s*s))
    return np.stack([1./x,1./h,s/x,x*h],1)

@njit(cache=True,parallel=True)
def transport(q,f,b):
    # Principal linear stretch of material in the posed surface.
    # Normalizing by bind metric accounts for UV chart scale.
    out=np.zeros((len(q),6))
    for i in prange(len(q)):
        v=q[i]
        data=out[i]
        data[0]=1.e8
        for j in range(len(f)):
            a,c,d=f[j,0],f[j,1],f[j,2]
            aa=0.;ab=0.;bb=0.
            for k in range(3):
                s=v[c,k]-v[a,k]
                u=s*b[j,0]
                w=(v[d,k]-v[a,k]-s*b[j,2])*b[j,1]
                aa+=u*u
                ab+=u*w
                bb+=w*w
            h=np.sqrt((aa-bb)**2+4.*ab*ab)
            high=np.sqrt(max(.00000001,.5*(aa+bb+h)))
            low=np.sqrt(max(.00000001,.5*(aa+bb-h)))
            area=b[j,3]
            data[0]=min(data[0],low)
            data[1]=max(data[1],high)
            data[2]+=area*(np.log(low)**2+np.log(high)**2)
            data[3]+=area*(max(0.,.30-low)**2+max(0.,high-2.)**2)
            if high>2.25 or low<.20:data[4]+=area
            data[5]+=area
    return out

def material(data):
    x=np.vstack(data)
    w=x[:,5].sum()
    return dict(min=x[:,0].min(),max=x[:,1].max(),strain=x[:,2].sum()/w,tail=x[:,3].sum()/w,
                severe=x[:,4].sum()/w)

def hasharray(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast('B')).hexdigest()

def identity(a):
    attrs=['P','N','J','W','D','f','first','welded','p']
    return (tuple(a.names),tuple(a.mesh['weights']),tuple(a.joints),[hasharray(getattr(a,k))for k in attrs])

def direct_test(a,p,label):
    edit=packed(p,label)
    z=marked(p)
    t=topology(z)
    ids=p.ids[t.ids]
    span=localgraph(t.ids,p.n,p.f)
    uv=basis(p.b[t.ids],span)
    mesh=Surface(p.b[t.ids],span)
    before=Skin(a,ids,device='cpu')
    assert np.array_equal(a.first[ids],p.raw[t.ids])
    assert len(edit.ids)==len(np.unique(edit.ids))
    old=identity(a)
    apply_patch(a,edit.source)
    assert identity(a)==old
    after=Skin(a,ids,device='cpu')
    editblk=posed_block(p,t,edit)
    for sheet,field in zip(after.fields,[editblk.field,editblk.shade]):
        assert np.isfinite(to_np(sheet)).all()
        match=[a.names.index(k)for k in p.active]
        assert np.max(np.abs(to_np(sheet)[match]-field))<1.e-6
        omit=np.setdiff1d(np.arange(len(a.names)),match)
        assert np.max(np.abs(to_np(sheet)[omit]),initial=0.)==0.
    labels,fm,fw=motions(a,['staged34','fashion148'])
    assert list(p.labels)==labels
    fs=p.staged
    rows=np.arange(len(fm))
    test=[]
    neutral=np.vstack([np.zeros(len(a.names),'f'),np.asarray(a.mesh['weights'],'f'),coefficients(a,a.bind(1),1)])
    test.append(('rest',a.bind(len(neutral)),neutral,None))
    test.append(('staged34',fm[:fs],fw[:fs],None))
    test.append(('fashion148',fm[fs:],fw[fs:],None))
    inputs=['set150','set163']
    # Pair the unchanged skeleton, controls, and clip clocks.
    # Sample each recorded contact, top excursions, and all differing wrist inputs.
    changed=np.flatnonzero(np.max(abs(rebind(p,'set163').F-p.F),axis=1)>1.e-5)
    drift=np.load(OUT/f'{p.name}-{label}-drift.npz')
    sel=np.unique(np.r_[z.risk,changed,np.argsort(-drift['motion'])[:123],np.argsort(-drift['normals'])[:124],
                        np.linspace(0,p.dense-1,162,dtype=int)])
    assert sel.max()<p.dense
    for tag in inputs:
        clock=Reader(a,tag)
        m=clock.matrices(sel)
        w=complete_weights(a,m,clock.coefs(sel),clock.spec['shapes'])
        test.append((tag,m,w,sel))
    result={}
    for key,m,w,rows in test:
        dmax=0.;nmax=0.;oldhits=[];newhits=[];newproj=[];oldproj=[];code_error=0.;positions=[];directions=[]
        initial=[];final=[]
        for i in range(0,len(m),45):
            sub=slice(i,i+45)
            M=m[sub];W0=w[sub]
            if key!='rest':
                fresh=coefficients(a,M,1)
                match=[a.names.index(k)for k in p.active]
                code_error=max(code_error,float(np.max(abs(fresh[:,match]-W0[:,match]))))
            else:fresh=W0
            q,n=[to_np(v)for v in before.evaluate(M,W0)]
            v,b=[to_np(u)for u in after.evaluate(M,W0)]
            assert all(np.isfinite(x).all()for x in (q,n,v,b))
            positions.append(length(v-q).max(1)*1000.)
            directions.append(length(n-b).max(1))
            oldhits.append(mesh.count(q))
            newhits.append(mesh.count(v))
            initial.append(transport(q*1000.,span,uv))
            final.append(transport(v*1000.,span,uv))
            oldproj.append(np.stack([metrics(q*1000.,n,*g)for g in t.parts],1))
            newproj.append(np.stack([metrics(v*1000.,b,*g)for g in t.parts],1))
        P=np.concatenate(positions);N=np.concatenate(directions)
        st0=np.concatenate(oldproj);st1=np.concatenate(newproj)
        oldhits=np.concatenate(oldhits);newhits=np.concatenate(newhits)
        item=dict(frames=len(m),maxMm=P.max(),p95Mm=np.percentile(P,95),normalChord=N.max(),
                  severeFrame=int(rows[P.argmax()]if rows is not None else P.argmax()),
                  shapeRecompute=code_error,before=int(oldhits.sum()),after=int(newhits.sum()),
                  beforeFlips=int(st0[...,1].sum()),afterFlips=int(st1[...,1].sum()),
                  srcProj=st0[...,0].min(),finalProj=st1[...,0].min(),dotMin=st1[...,3].min(),
                  minBefore=st0[...,6].min(),minAfter=st1[...,6].min(),maxBefore=st0[...,7].max(),maxAfter=st1[...,7].max())
        item['materialBefore']=material(initial)
        item['materialAfter']=material(final)
        result[key]=item
        print(p.name,key,len(m),'mm',round(float(P.max()),6),'chord',round(float(N.max()),6),
              'wErr',round(code_error,7),'cuts',int(oldhits.sum()),int(newhits.sum()),'inv',
              int(st0[...,1].sum()),int(st1[...,1].sum()),'minP',round(float(st1[...,0].min()),4),flush=True)
        if key=='rest':
            keys=[a.names.index(k)for k in p.names]
            print('rest detail',P.tolist(),N.tolist(),[(str(p.names[k]),float(neutral[2,keys[k]]))
                  for k in range(len(keys)) if abs(neutral[2,keys[k]])>1.e-10],flush=True)
            item['zeroDefaultsMm']=P[:2].max()
            item['zeroDefaultsNormal']=N[:2].max()
            assert not np.any(P[:2]) and not np.any(N[:2])
            assert P.max()<1.e-5 and N.max()<1.e-6
        if np.any(newhits):print('remaining',np.flatnonzero(newhits)[:12],flush=True)
    result['manifest']=dict(controls=len(a.names),shapeKeys=len(p.names),first=int(ids.min()),last=int(ids.max()),
                            ix=len(edit.ids),sha=hashlib.sha256(edit.source.read_bytes()).hexdigest())
    report(f'{p.name}-{label}-direct',result)
    return result

if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('label')
    args=parser.parse_args()
    for actor in args.who:
        a=ready(actor,'high152')
        for side in args.sides:direct_test(a,read(actor,side),args.label)
        del a
        gc.collect()
