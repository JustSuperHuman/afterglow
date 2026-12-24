"""Patch portability, staged chain margins, closeups and local contact proof."""
import gc,hashlib,time
from astraskin_dense_finish import *
from astraskin_dense_neck import PAIR
from astraleg_densecpu import Quick,differential
from chain import get_links,coordinates,summarize as chain_dist
from studio import complete_weights

def fetch(a,name,part):
    path=W/name/a.who/(name+'-'+part.title()+'.npz')
    with np.load(path) as npz:original=dict(npz)
    raw=original['rawIndex']
    inds=a.welded[raw]
    assert np.array_equal(a.first[inds],raw) and len(np.unique(inds))==len(inds)
    changed=int(np.count_nonzero(inds!=original['ix']))
    print(part,'weld id changes',changed,'of',len(inds),'raw range',raw.min(),raw.max(),flush=True)
    if changed:
        original['ix']=inds
        out=W/(name+'Fit')/a.who
        out.mkdir(exist_ok=True,parents=True)
        path=out/path.name
        if not path.exists():np.savez(path,**original)
        else:
            with np.load(path) as z:
                assert all(np.array_equal(z[k],v)for k,v in original.items())
    with np.load(OUT/(name+'-'+part+'-gate.npz'))as file: gate=dict(file)
    assert np.array_equal(gate['rawIndex'],raw)
    cols=np.array([a.names.index(k)for k in original['names']])
    assert all(a.names[k].startswith('ResponseCervical')for k in cols)
    return SimpleNamespace(file=path,ix=inds,cols=cols,changed=changed,sha=hashlib.sha256(path.read_bytes()).hexdigest(),
                           gate=gate['gate'],field=gate['field'],d=original)
def parts(a,name):
    return [part for part in ('nape','chest','throat') if (W/name/a.who/(name+'-'+part.title()+'.npz')).exists()]
def apply_both(a,name):
    layers={p:fetch(a,folder,p)for folder in name.split('+') for p in parts(a,folder)}
    assert layers
    if 'nape' in layers:
        for p in ('chest','throat'):
            if p in layers:assert len(np.intersect1d(layers['nape'].ix,layers[p].ix))==0
    for u in layers.values():apply_patch(a,u.file)
    return layers
def target_proof(a,name,tag):
    results={}
    for key in parts(a,name):
        if key=='throat':continue
        layer=fetch(a,name,key)
        p=region(a,key)
        reader=Reader(a,'set100')
        m=reader.matrices(p.rows)
        w=coefficients(a,m,2)
        d=SimpleNamespace(m=a.canonical(m,'Spine2'),w=w)
        info=dict(file=str(layer.file.relative_to(W)),digest=layer.sha,ids=len(layer.ix),changed=layer.changed)
        count=Surface(p.b,p.faces)
        active=np.isin(p.ids,layer.ix)
        affected=active[p.faces].any(1)
        for post in (False,True):
            if post:apply_patch(a,layer.file)
            q,n,_=current(a,p,d)
            contacts=count.count(q.astype('f'))
            src=nearest(p,q,True)[2].min(1)
            dst=nearest(p,q,False)[2].min(1)
            pair=np.minimum(src,dst)
            area,_,bind=pose_areas(SimpleNamespace(faces=p.faces,b=p.b,n=n),q)
            mask=(bind>.072)&affected
            signed=area[:,mask]
            geo=np.array([vertex_normals(z,p.faces) for z in q])
            err=angle(geo[:,active],n[:,active])
            label='after' if post else 'before'
            info[label]=dict(rotations=p.rows.tolist(),contacts=contacts.tolist(),minDistanceMm=pair.round(4).tolist(),
                             minArea=float(signed.min()),flips=int(np.count_nonzero(signed<0.)),
                             normalDeg=np.percentile(err,[50,90,95,99,100]).round(3).tolist())
            print(key,label,info[label],flush=True)
        results[key]=info
    return results
def snapshots(a,name,tag):
    rows=np.array([15601,57118,53190])
    r=Reader(a,'set100')
    m=a.canonical(r.matrices(rows),'Spine2')
    w=coefficients(a,m,2)
    x,y,z=a.p.T
    ids=np.flatnonzero((a.first<a.offsets[2])&(abs(x)<.209)&(y>1.320))
    f=mapped_faces(a,ids)
    before=Live(a,ids,normals=True)
    layers=apply_both(a,name)
    after=Live(a,ids,normals=True)
    image=[]
    for j,(px,angles,center,span) in enumerate([
        (326,[-115,108,167],np.array([-.015,1.546,-.048]),.248),
        (326,[-78,-40,25],np.array([-.043,1.522,.073]),.267),
        (326,[-99,-141,161],np.array([.0,1.563,.008]),.272)]):
        for label,b in [('Original',before),('Revised',after)]:
            V,N=b.pose(m[j:j+1],w[j:j+1])
            frames=[]
            for yaw in angles:
                theta=np.radians(yaw)
                axis=[np.sin(theta),.09 if j==0 else -.11,np.cos(theta)]
                img=render(V[0],N[0],f,np.zeros(len(f)),center,np.asarray(axis),np.array([0.,1.,0.]),span,px,1)
                cv2.putText(img,f'{label}   /   {rows[j]}   /   {yaw}',(8,18),cv2.FONT_HERSHEY_DUPLEX,.41,(87,204,247),1,cv2.LINE_AA)
                frames.append(img)
            image.append(np.hstack(frames))
    assert cv2.imwrite(str(OUT/(name+'-'+tag+'-views.png')),np.vstack(image))
def chain_check(a,name,tag):
    # The old frame-by-frame distances are a rigorous lower bound after
    # subtracting the maximum moved-point distance. Re-test every link within
    # 0.15 mm of that bound against the actual articulated surface.
    ref=W/'metrics'/('mr-color-'+tag+'-staged34-chain-1.npz')
    layers=apply_both(a,name)
    ids,points=get_links(a)
    ix,surf=coordinates(a)
    live=Quick(a,ix)
    results={}
    baseline=dict(np.load(ref))
    for slug,orig in baseline.items():
        clip=dict(np.load(W/'perform'/'staged34'/a.who/(slug+'.npz')))
        M=clip['mat']
        X=complete_weights(a,M,clip['w'],clip['shapes'])
        original=np.asarray(orig,float)
        def peak(k):
            if k.field.ndim==2:return length(k.field).max()*np.abs(X[:,k.cols]@k.gate)
            d=X[:,k.cols]@k.field.reshape(len(k.cols),-1)
            return length(d.reshape(len(d),-1,3)).max(1)
        limit=np.maximum.reduce([peak(k) for k in layers.values()])+.002
        unknown=original-limit[:,None]
        test=unknown<.15
        cols=np.flatnonzero(test.any(0))
        rows=np.flatnonzero(test.any(1))
        counts=0
        if len(cols):
            offset=np.cumsum([0]+[len(points[j])for j in cols])[:-1]
            for k in range(0,len(rows),16):
                rr=rows[k:k+16]
                m=a.canonical(M[rr],'Spine2')
                q=np.ascontiguousarray(live.fast(m,X[rr]).astype(float)*1000.)
                pt=np.concatenate([points[j]@m[:,ids[j],:3,:3].transpose(0,2,1)+m[:,ids[j],None,:3,3]*1000. for j in cols],axis=1)
                direct=chain_dist(offset,q,surf,pt)
                unknown[np.ix_(rr,cols)]=direct
                counts+=len(rr)*len(cols)
        rec=dict(frames=len(orig),tested=counts,total=int(orig.size),restMin=float(orig.min()),safestBound=float(unknown.min()),
                 peakShape=float(limit.max()-.002),worst=np.unravel_index(unknown.argmin(),unknown.shape))
        rec['worst']=list(map(int,rec['worst']))
        print(slug,rec,flush=True)
        results[slug]=rec
    return results
if __name__=='__main__':
    u=argparse.ArgumentParser()
    u.add_argument('tag');u.add_argument('name')
    u.add_argument('checks',nargs='+',choices=['view','contact','chain'])
    opt=u.parse_args()
    a=ready('mr-color',opt.tag)
    WIP=[fetch(a,folder,item)for folder in opt.name.split('+') for item in parts(a,folder)]
    base={(key,j):a.morphs(key)[np.ix_(p.cols,p.ix)].copy()
          for key in ('POSITION','NORMAL') for j,p in enumerate(WIP)}
    for item in opt.checks:
        for (key,j),f in base.items():a.morphs(key)[np.ix_(WIP[j].cols,WIP[j].ix)]=f
        result=dict(view=snapshots,contact=target_proof,chain=chain_check)[item](a,opt.name,opt.tag)
        if result:save_summary(opt.name+'-'+opt.tag+'-'+item,result)
