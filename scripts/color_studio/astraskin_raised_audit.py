"""Raised-arm QA using the baked skin, with and without the high148 residual.
No source files or existing mesh fields are modified. Distances are in mm.
"""
import os
os.environ.update(COLOR_DEVICE='cpu',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
                  NUMBA_NUM_THREADS='2',MKL_NUM_THREADS='1')
from pathlib import Path
from types import SimpleNamespace
import json,gc,argparse
import numpy as np, torch,cv2
from numba import set_num_threads
torch.set_num_threads(2)
set_num_threads(2)
cv2.setNumThreads(1)
from studio import Model,W,PAIR,norm,to_np,position
from astraleg_densepack import Live
from clay import vertex_normals,render

OUT=W/'skinAstraRaisedQA'
OUT.mkdir(exist_ok=True)
def size(a):return np.linalg.norm(a,axis=-1)
def dot(a,b):return np.einsum('...i,...i->...',a,b)
def angle(a,b):return np.degrees(np.arccos(np.clip(dot(norm(a),norm(b)),-1.,1.)))
def local(who,hh,points):
    x,t,z=((points-[0.,hh,0.])*[1.,-1.,1.]).T
    px,py,pz,rad,wide=(212.,94.,19.,.805,.842)if who==PAIR[1]else(248.,116.,-11.,1.,1.)
    u=(abs(x)-px)/rad;v=(t-py)/rad
    q=u*.81-v*.59;across=u*.59+v*.81
    y=(z-pz)/wide+.236*q
    return np.stack([q,y,across],1)
def capture(a,tag='high148'):
    frames=[('curl',0)]+[(move,j)for move in ('press','arnold')for j in (0,30,34,45,59,82)]
    m=[];w=[]
    for move,j in frames:
        with np.load(W/'perform'/'fashion148'/a.who/(move+'.npz'))as clip:
            assert clip['shapes'].tolist()==a.names and clip['names'].tolist()==a.joints
            m.append(clip['mat'][j]);w.append(clip['w'][j])
    m=a.canonical(np.array(m,dtype=float),'Spine2')
    w=np.array(w,dtype='f')
    names=np.array([move+str(j)for move,j in frames])
    u,v,z=a.p.T
    sel=(a.first>=a.offsets[1])&(a.first<a.offsets[3])&(v>a.hh-.42)&(abs(u)<.588)
    ids=np.flatnonzero(sel)
    lookup=np.full(len(a.p),-1);lookup[ids]=np.arange(len(ids))
    b=a.p[ids]*1e3
    f=[];uv=[];slot=[]
    for k in [1,2]:
        prim=a.mesh['primitives'][k]
        rows=a.g.accessor(prim['indices']).reshape(-1,3).astype(int)
        coords=a.g.accessor(prim['attributes']['TEXCOORD_0'])[rows]
        welded=a.welded[rows+a.offsets[k]]
        keep=sel[welded].all(1)
        f.append(lookup[welded[keep]]);uv.append(coords[keep]-[k,0.])
        slot.append(np.full(np.sum(keep),k,np.int8))
    f=np.vstack(f).astype(np.int32);uv=np.vstack(uv).astype('f');slot=np.concatenate(slot)
    skin=Live(a,ids,normals=True)
    q,R=skin.pose(m,w,maps=True)
    q*=1.e3
    n0=skin.normal.numpy()+(w[:,skin.active]@skin.fields[1].numpy()).reshape(q.shape)
    n=norm(np.einsum('fvij,fvj->fvi',R,n0))
    off=np.zeros_like(q)
    dn=np.zeros_like(n0)
    support=np.zeros(len(ids),bool)
    for side in ['Left','Right']:
        with np.load(W/'work'/tag/a.who/(tag+'-'+side+'Raised.npz'))as d:
            raw=d['rawIndex']
            assert np.array_equal(a.first[a.welded[raw]],raw)
            ix=lookup[a.welded[raw]]
            assert ix.min()>=0 and len(ix)==len(np.unique(ix))
            support[ix]=True
            k=[a.names.index(str(t))for t in d['names']]
            dp=(w[:,k]@d['p'].reshape(3,-1)).reshape(len(w),-1,3)*1.e3
            off[:,ix]=np.einsum('fvij,fvj->fvi',R[:,ix],dp)
            dn[:,ix]=(w[:,k]@d['n'].reshape(3,-1)).reshape(len(w),-1,3)
    before=q-off
    nb=norm(np.einsum('fvij,fvj->fvi',R,n0-dn))
    assert not np.max(abs(off[0])) and not np.max(abs(dn[0]))
    hh=float(a.hh*1.e3)
    points=position(m[:,[a.idx['LeftArm'],a.idx['RightArm']]],a.jp[[a.idx['LeftArm'],a.idx['RightArm']]])*1.e3
    np.savez(OUT/(a.who+'-local.npz'),b=b.astype('f'),f=f,uv=uv,slot=slot,q=q,n=n,q0=before,nb=nb,
             support=support,c=local(a.who,hh,b).astype('f'),raw=a.first[ids],angles=m[:,a.idx['LeftArm'],:3,:3],
             hh=hh,names=names,points=points)
    print(a.who,'capture',len(b),len(f),'moved',support.sum(),'max mm',size(off).max(1).round(2),flush=True)

def read(who):
    with np.load(OUT/(who+'-local.npz'))as x:return SimpleNamespace(**dict(x),who=who)
def edges(v):
    return v[:,1]-v[:,0],v[:,2]-v[:,0]
def metric(b,q):
    # Generalized singular values of a deformed surface per triangle. These are
    # the major/minor texel-length changes relative to the same UVs at bind.
    u,v=edges(b.astype(float))
    U,V=edges(q.astype(float))
    a,c,e=dot(u,u),dot(v,v),dot(u,v)
    A,C,E=dot(U,U),dot(V,V),dot(U,V)
    det=np.maximum(a*c-e**2,1.e-14)
    trace=(A*c+a*C-2*E*e)/det
    prod=(A*C-E**2)/det
    diff=np.sqrt(np.maximum(trace**2-4*prod,0.))
    hi=np.sqrt(np.maximum(0.,.5*(trace+diff)))
    lo=np.sqrt(np.maximum(0.,.5*(trace-diff)))
    return hi,lo,np.sqrt(det)*.5
def weighted(x,weight,pct=(.5,.9,.99)):
    order=np.argsort(x)
    w=np.cumsum(weight[order])
    return np.interp(pct,w/w[-1],x[order]).round(3).tolist()
def region(p):
    ctr=p.c[p.f].mean(1)
    q,y,t=ctr.T
    zone=p.support[p.f].any(1)&(q>-116)&(q<93)&(abs(t)<51.)
    return {'hollow':zone&(abs(y)<25.),'front':zone&(y>=25.)&(y<80.),
            'back':zone&(y<=-25.)&(y>-80.),'distal':zone&(abs(y)<33.)&(q>35.)}
def report(p):
    summary={}
    zones=region(p)
    valid=p.support[p.f].any(1)
    for j,key in enumerate(p.names):
        after=p.q[j];before=p.q0[j]
        a,b,area=metric(p.b[p.f],after[p.f])
        x,y,_=metric(p.b[p.f],before[p.f])
        d,e,_=metric(before[p.f],after[p.f])
        dist=size(after-before)
        nv=angle(p.n[j],vertex_normals(after,p.f))
        n0=angle(p.nb[j],vertex_normals(before,p.f))
        ns=angle(p.n[j],p.nb[j])
        record={}
        for name,mask in zones.items():
            mask=mask&(area>.12)
            values=area[mask]
            def take(k):return weighted(k[mask],values)
            ix=np.unique(p.f[mask])
            record[name]=dict(areaMm2=round(float(values.sum()),2),
                before=take(x),after=take(a),minScale=take(b),change=take(d),compress=take(e),
                above2x=round(float(values[a[mask]>2].sum()/values.sum()*100.),1),
                above3x=round(float(values[a[mask]>3].sum()/values.sum()*100.),1),
                movementMm=np.round(np.percentile(dist[ix],[50,90,100]),2).tolist(),
                turnDegrees=take(ns[p.f].mean(1)),shadingError=take(nv[p.f].mean(1)),beforeShadingError=take(n0[p.f].mean(1)))
        summary[str(key)]=record
        if str(key) in ['curl0','press34','press59','arnold59']:
            for name in ('hollow','front','back','distal'):
                z=record[name]
                print(key,name,'major',z['after'],'>2',z['above2x'],'ratio',z['change'],'norm',z['shadingError'],flush=True)
    (OUT/(p.who+'-stretch.json')).write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
    t=argparse.ArgumentParser()
    t.add_argument('--who',nargs='+',choices=PAIR,default=PAIR)
    t.add_argument('--capture',action='store_true')
    cfg=t.parse_args()
    for who in cfg.who:
        if cfg.capture:
            capture(Model(who,'raised148'))
            gc.collect()
        p=read(who)
        report(p)
        del p
        gc.collect()
