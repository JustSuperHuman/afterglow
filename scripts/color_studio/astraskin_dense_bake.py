"""Bake local cervical residuals through the existing keys and preserve neutral shading."""
from astraskin_dense_restore import *
from astraskin_dense_finish import angle
import hashlib

def face_unit(q,f):
    return np.stack([vertex_normals(x,f) for x in q])
def normal_delta(a,p,delta,prior=None,training_count=132):
    r=Reader(a,'set100')
    if prior is None:
        source=np.zeros_like(delta)
        baseN=np.zeros_like(delta)
    else:source,baseN=prior
    extra=delta-source
    impact=length(extra).max(0)
    changed=(impact>.0001)
    active=changed.copy()
    for _ in range(2):active[np.unique(p.faces[active[p.faces].any(1)])]=True
    ii=np.flatnonzero(active)
    ids=p.ids[ii]
    f=mapped_faces(a,ids)
    smooth=step(impact[ii]/.22)
    for _ in range(2):
        edge_max=smooth[f].max(1)
        for k in range(3):np.maximum.at(smooth,f[:,k],edge_max*.53)
    cols=p.cols
    driver=p.bank
    sample=diverse(driver[::14],training_count)*14
    training=np.unique(np.r_[p.rows,sample])
    raw=r.matrices(training)
    X=r.coefs(training)
    labels,M,U=motions(a,['staged34'])
    studio=diverse(U[:,cols],48)
    m=a.canonical(np.concatenate([raw,M[studio]]),'Spine2')
    w=np.concatenate([X,U[studio]])
    F=w[:,cols]
    weight=np.r_[np.where(np.isin(training,p.rows),1.9,1.),np.full(len(studio),9.)]
    body=Live(a,ids,normals=True)
    base=body.normal.numpy()
    field=body.fields[1].numpy()
    ys=[]
    for j in range(0,len(m),14):
        sl=slice(j,j+14)
        V,R=body.pose(m[sl],w[sl],maps=True)
        n=len(V)
        V=V.astype('f')*1000.
        carry=lambda x:(F[sl]@x[:,ii].reshape(len(cols),-1)).reshape(n,-1,3)
        norm0=base+(w[sl][:,body.active]@field).reshape(n,-1,3)+carry(baseN)
        emit=lambda x:np.einsum('bvij,bvj->bvi',R,x)
        before=V+emit(carry(source))
        after=V+emit(carry(delta))
        displacement=after-before
        old=norm(emit(norm0))
        geom0=face_unit(before,f)
        geom1=face_unit(after,f)
        err=step((angle(geom0,old)-9.)/20.)*step(length(displacement)/.36)
        corrected=norm(geom1+(old-geom0)*(1.-err[...,None]))
        transported=norm(np.einsum('bvij,bvj->bvi',np.linalg.inv(R),corrected))*length(norm0)[...,None]
        diff=transported-norm0
        diff*=np.clip(.5/(length(diff)+1.e-6),0.,1.)[...,None]
        ys.append((diff*smooth[None,:,None]).reshape(n,-1))
    design=F.T*weight
    fit=np.linalg.solve(design@F+.32*np.eye(len(cols)),design)
    adjusted=baseN.copy()
    adjusted[:,ii]+=.90*(fit@np.concatenate(ys)).reshape(len(cols),len(ii),3)
    return adjusted
def source_data(a,p):
    origin=fetch(a,'skinAstraDense2',p.kind)
    dest=np.zeros((len(a.p),),int)-1
    dest[p.ids]=np.arange(len(p.ids))
    valid=dest[origin.ix]
    assert np.min(valid)>=0
    links=[]
    for key,scale in [('p',1000.),('n',1.)]:
        y=np.zeros((len(origin.cols),len(p.ids),3),float)
        y[:,valid]=origin.d[key]*scale
        links.append(y)
    return links
def persist(a,p,delta,normals,name,caption):
    out=W/name/a.who
    out.mkdir(parents=True,exist_ok=True)
    used=(length(delta).max(0)>.00012)|(length(normals).max(0)>1.e-5)
    ids=p.ids[used]
    names=[a.names[j]for j in p.cols]
    path=out/f'{name}-{caption}.npz'
    if path.exists():raise FileExistsError(path)
    np.savez(path,ix=ids,rawIndex=a.first[ids],p=np.float32(delta[:,used]*.001),n=np.float32(normals[:,used]),names=names)
    print('new patch',caption,len(ids),'vertices',round(float(length(delta).max()),4),'mm peak coefficient',
          round(float(length(normals).max()),4),'normal delta',flush=True)
    bounds={}
    for key,F in [('staged',p.staged),('sample',p.k),('dense',p.bank[::61])]:
        peaks=[];angles=[]
        points=delta[:,used].reshape(len(p.cols),-1).astype('f')
        shade=normals[:,used].reshape(len(p.cols),-1).astype('f')
        for j in range(0,len(F),80):
            keys=np.float32(F[j:j+80])
            peaks.extend(length((keys@points).reshape(len(keys),-1,3)).max(1))
            angles.extend(length((keys@shade).reshape(len(keys),-1,3)).max(1))
        bounds[key]=dict(rows=len(F),peak=np.percentile(peaks,[0,50,95,100]).tolist(),
                         normal=np.percentile(angles,[0,50,95,100]).tolist())
        print(key,'p50/95/100',np.round(bounds[key]['peak'][1:],4),'normal',np.round(bounds[key]['normal'][1:],4),flush=True)
    save_summary(name+'-'+caption+'-movement',bounds)
    # Retain the actual coefficient matrix at the active vertices for
    # independently bounded accessory checks.
    np.savez(OUT/(name+'-'+p.kind+'-gate.npz'),rawIndex=a.first[ids],field=delta[:,used],gate=np.eye(len(p.cols)))
    print('path',path,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
def bake_nape(a,name):
    p=all_cases('nape')
    with np.load(OUT/'folded-nape.npz')as z:
        assert np.array_equal(p.raw,z['raw'])
        delta=z['p']
    prior=source_data(a,p)
    normals=normal_delta(a,p,delta,prior)
    persist(a,p,delta,normals,name,'Nape')
if __name__=='__main__':
    u=argparse.ArgumentParser();u.add_argument('name')
    opt=u.parse_args()
    bake_nape(ready('mr-color','shoot101'),opt.name)
