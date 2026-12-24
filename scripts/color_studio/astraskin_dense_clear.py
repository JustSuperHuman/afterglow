"""Contact, strain, and targeted shape corrections on the Mr Color nape and clavicle."""
import argparse,json
import numpy as np
from astraskin_dense_neck import (W,PAIR,OUT,Reader,Skin,ready,norm,to_np,coefficients,cv2,
                                 length,render,vertex_normals,Surface,position,mapped_faces)
from film_check import motions
from scipy.spatial import cKDTree
from closest import evaluate
from elastic import maps,normal,diverse
from fit import apply_patch
from studio import step
from types import SimpleNamespace

def save_summary(name,results):
    (OUT/(name+'.json')).write_text(json.dumps(results,indent=2))
def region(a,kind):
    x,y,z=a.p.T*1000
    ix=(abs(x)<158)&(a.first<a.offsets[2])
    if kind=='nape':
        ix&=(y>1453)&(y<1728)&(z<21)
        rows=np.arange(15597,15607)
        # The rear scalp is nearly rigid. Keep it as a contact target.
        source=(abs(x)<89)&(y>1592)&(y<1720)&(z<-19)
        target=(abs(x)<111)&(y>1469)&(y<1556)&(z<-10)
    elif kind=='chest':
        ix&=(x<33)&(y>1350)&(y<1609)&(z>32)
        rows=np.arange(57115,57123)
        source=(abs(x)<65)&(y>1554)&(y<1598)&(z>97)
        target=(abs(x)<143)&(y>1360)&(y<1498)&(z>40)
    else:raise ValueError(kind)
    ids=np.flatnonzero(ix)
    cols=np.array([j for j,k in enumerate(a.names)if k.startswith('ResponseCervical')])
    p=SimpleNamespace(ids=ids,b=a.p[ids]*1e3,faces=mapped_faces(a,ids),
                      raw=a.first[ids],src=source[ids],dst=target[ids],kind=kind,rows=rows,cols=cols)
    return p
def dense(a,p):
    reader=Reader(a,'set100')
    mat=a.canonical(reader.matrices(p.rows),'Spine2')
    X=coefficients(a,mat,2)
    names=reader.spec['shapes']
    assert list(a.names[:len(names)])==list(names)
    rF=reader.store[:,reader.num+p.cols].astype(float)
    assert np.max(abs(rF[p.rows]-X[:,p.cols]))<1.e-6
    labels,m,w=motions(a,['staged34'])
    return SimpleNamespace(m=mat,w=X,rows=p.rows,bank=rF,staged=w[:,p.cols].astype(float),
                           labels=labels,reader=reader)
def current(a,p,d):
    field=Skin(a,p.ids,normals=True,device='cpu')
    q,n=map(to_np,field.evaluate(d.m,d.w,True))
    rot=to_np(maps(a,d.m,p.ids))
    return q.astype(float)*1000.,n.astype(float),rot.astype(float)
def nearest(p,q,forward=True):
    mask1,mask2=(p.src,p.dst) if forward else (p.dst,p.src)
    ids=np.flatnonzero(mask1)
    f=p.faces[mask2[p.faces].all(1)]
    ix,rev=np.unique(f,return_inverse=True)
    surf=Surface(p.b[ix],rev.reshape(-1,3).astype(np.int32))
    c=evaluate(np.ascontiguousarray(q[:,ix],float),surf.f,surf.nodes,np.ascontiguousarray(q[:,ids],float))
    near=c[:,:,0]
    e=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[0,2]]]),axis=1)
    e,ct=np.unique(e,axis=0,return_counts=True)
    rim=np.unique(e[ct==1])
    for j,k in enumerate(near):
        cand=np.flatnonzero((k<2.)&(k>-35.))
        if len(cand):
            g=cKDTree(q[j,rim]).query(q[j,ids[cand]])[0]
            outside=cand[g<abs(k[cand])+1.]
            near[j,outside]=1.e4
        near[j,k<-35.]=1.e4
    return ids,ix,near,c[:,:,1:]
def inspect(a,p,d):
    q,n,rot=current(a,p,d)
    np.set_printoptions(suppress=True,precision=3)
    for forward in (True,False):
        ids,ix,gap,axis=nearest(p,q,forward)
        print('kind',p.kind,'forward',forward,'ids',len(ids),len(ix),'min gap',gap.min(1),flush=True)
        for j,r in enumerate(d.rows):
            y=np.argmin(gap[j])
            idx=ids[y]
            g=gap[j,y]
            if g>0: continue
            x=p.b[idx]
            t=ix[np.argmin(length(q[j,ix]-(q[j,idx]-g*axis[j,y])))]
            b=np.linalg.solve(rot[j,idx],axis[j,y])
            c=np.linalg.solve(rot[j,t],-axis[j,y])
            nn=a.N[p.raw[idx]]
            print(int(r),'p',np.rint(x).astype(int),'t',np.rint(p.b[t]).astype(int),'gap',round(g,2),'bind delta',b,'n',nn,'nn dot',round(nn@b,2),'n world dot',round(n[j,idx]@axis[j,y],2),'other',c)
            if g<-.5:
                pt=p.b[ids[gap[j]<-.05]]
                print(' bounds',np.rint(pt.min(0)).astype(int),np.rint(pt.max(0)).astype(int),len(pt))
if __name__=='__main__':
    u=argparse.ArgumentParser()
    u.add_argument('tag')
    u.add_argument('kinds',nargs='+',choices=['nape','chest'])
    o=u.parse_args()
    a=ready('mr-color',o.tag)
    for kind in o.kinds:
        p=region(a,kind)
        d=dense(a,p)
        inspect(a,p,d)
