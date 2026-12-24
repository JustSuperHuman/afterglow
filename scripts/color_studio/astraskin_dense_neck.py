"""CPU-only, read-only material transition and neck topology checks on selected poses."""
import os
os.environ.update(COLOR_DEVICE='cpu',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='2',MKL_NUM_THREADS='1')
import argparse
import numpy as np
import cv2,torch,numba
torch.set_num_threads(2)
numba.set_num_threads(2)
cv2.setNumThreads(1)
from studio import W,PAIR,Skin,norm,position,to_np
from cycle_eval import Reader
from bend_view import ready
from batched_response import coefficients
from attachments import head
from clay import render,vertex_normals
from collision import Surface

OUT=W/'skinAstraDenseQA'
OUT.mkdir(exist_ok=True)
def length(x):
    return np.linalg.norm(x,axis=-1)
def mapped_faces(a,ids):
    lut=np.full(len(a.p),-1)
    lut[ids]=np.arange(len(ids))
    f=lut[a.f]
    return np.ascontiguousarray(f[(f>=0).all(axis=1)],np.int32)
def body(a,whole=False):
    x,y,z=a.p.T
    mask=(a.first<a.offsets[4])|((a.who==PAIR[1])&(a.first>=a.offsets[5]))
    if not whole: mask&=(abs(x)<.31)&(y>1.25)
    ids=np.flatnonzero(mask)
    faces=mapped_faces(a,ids)
    slot=np.searchsorted(a.offsets,a.first[ids],side='right')-1
    return ids,faces,slot
def faces_edges(f):
    edges=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[0,2]]]),1)
    return np.unique(edges,axis=0,return_counts=True)
def neck_mask(a,b):
    x,y,z=b.T*1000.
    if a.who==PAIR[0]:return (abs(x)<79)&(y>1510)&(y<1592)&(z<84)
    return (abs(x)<72)&(y>1486)&(y<1595)&(z<122)
def diagnostic(a,ids,f,slot,q,N,out,row):
    b=a.p[ids];mask=neck_mask(a,b)
    geo=vertex_normals(q,f)
    ang=np.degrees(np.arccos(np.clip((N*geo).sum(-1),-1,1)))
    ix=np.flatnonzero(mask)
    print(row,len(ix),'normal deg P50 P95 P99 max',np.percentile(ang[ix],[50,95,99,100]).round(1), 'peak',np.rint(1e3*b[ix[ang[ix].argmax()]]).astype(int))
    edges,count=faces_edges(f)
    ix=edges[mask[edges].all(-1)]
    span=length(b[ix[:,0]]-b[ix[:,1]])
    ix=ix[span>.001]
    ratio=length(q[ix[:,0]]-q[ix[:,1]])/span[span>.001]
    amax=np.argmax(ratio); amin=np.argmin(ratio)
    print('stretch P0,1,50,99,100',np.percentile(ratio,[0,1,50,99,100]).round(3),'minmax bind',np.rint(1e3*b[ix[[amin,amax]]].mean(1)).astype(int).tolist(), 'boundary edges',np.count_nonzero((count==1)&mask[edges].all(-1)))
    hot=mask[f].all(1)
    rest=b[f[hot]]
    now=q[f[hot]]
    area=lambda v:np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
    V=area(now);ks=length(V)/np.maximum(length(area(rest)),1e-10);dot=(norm(V)*norm(N[f[hot]].mean(1))).sum(1)
    print('area P0,1,50,99,100',np.percentile(ks,[0,1,50,99,100]).round(3),'reversed triangles',np.count_nonzero(dot<0),'min dot',np.min(dot).round(3))
    return ang
def intersections(a,ids,f,slot,q,surf,row):
    b=a.p[ids]
    e,g=surf.pairs(q*1e3)
    u,v=b[e].mean(1),b[g].mean(1)
    if a.who==PAIR[0]:
        keep=((u[:,1]<1.555)|(v[:,1]<1.555))&((abs(u[:,0])<.16)|(abs(v[:,0])<.16))
    else:keep=(u[:,1]>1.42)&(v[:,1]>1.42)
    if not np.any(keep):
        print(row,'no collar crossings')
        return
    d=length(u-v)*1000
    label=np.sort(np.stack((slot[e].min(1),slot[g].min(1)),axis=1),axis=1)
    for pair in np.unique(label[keep],axis=0):
        sub=np.flatnonzero(keep&(label==pair).all(1))
        j=sub[np.argmax(d[sub])]
        print(row,'crossing',pair,'count',len(sub),'max span',round(float(d[j]),2),'bind centers',np.rint(1000*np.stack([u[j],v[j]])).astype(int).tolist(),'raw ids',a.first[ids[np.r_[e[j],g[j]]]].tolist())
def views(a,tag,rows,whole=False,px=355):
    data=Reader(a,'set100')
    ids,f,slot=body(a,whole)
    b=a.p[ids]
    k=head(a)
    fat=np.concatenate([f,k.f+len(b)],axis=0).astype(np.int32)
    face=(slot[f]==2).sum(1)>=2
    throat=f[(abs(b[f,0])<.123).all(1)&~face]
    throat=np.concatenate([throat,k.f+len(b)],axis=0).astype(np.int32)
    surf=Surface(b,f)
    s=Skin(a,ids,device='cpu',normals=True)
    m=data.matrices(np.array(rows))
    X=coefficients(a,m,2)
    Q,N=map(to_np,s.evaluate(m,X))
    hair=k.evaluate(m)
    print(tag,'body',len(b),'head attach',len(k.p),'faces',len(fat),'shapes',len(a.names),flush=True)
    for j,row in enumerate(rows):
        print(row,data.name(row))
        q=Q[j]
        intersections(a,ids,f,slot,q,surf,row)
        ang=diagnostic(a,ids,f,slot,q,N[j],OUT,row)
        R=m[j,a.idx['Spine2'],:3,:3]
        joint=position(m[j],a.jp)
        center=.5*(joint[a.idx['Neck']]+joint[a.idx['Head']])
        full=np.concatenate([q,hair[j]],axis=0)
        geo=vertex_normals(full,fat)
        game=np.concatenate([N[j],geo[len(q):]],0)
        image=[]
        variants=[('whole',fat,geo),('body',f,game),('throat',throat,game),('throat geo',throat,geo)] if a.who==PAIR[0] else [('whole',fat,geo),('whole game',fat,game),('body',f,game)]
        for label,tri,n in variants:
            strip=[]
            for yaw in [-86,-43,40,-150,160]:
                t=np.radians(yaw)
                axis=R@np.array([np.sin(t),-.16,np.cos(t)])
                frame=render(full,n,tri,np.zeros(len(tri)),center,axis,R[:,1],.303,px,1)
                cv2.putText(frame,f'{label} {yaw}',(7,20),cv2.FONT_HERSHEY_DUPLEX,.42,(97,195,245),1,cv2.LINE_AA)
                strip.append(frame)
            image.append(np.hstack(strip))
        path=OUT/(tag+'-'+str(row)+'-neck.png')
        assert cv2.imwrite(str(path),np.vstack(image))
        print(path,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('actor',choices=PAIR); p.add_argument('tag'); p.add_argument('rows',type=int,nargs='+')
    p.add_argument('--whole',action='store_true'); p.add_argument('--px',type=int,default=339)
    o=p.parse_args()
    views(ready(o.actor,o.tag),o.tag,o.rows,o.whole,o.px)
