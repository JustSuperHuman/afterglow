"""Read-only local hand bank from the unbaked high152 stack. Coordinates in mm."""
import os
os.environ.update(COLOR_DEVICE='cpu',OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',
                  NUMBA_NUM_THREADS='3',MKL_NUM_THREADS='1',OPENCV_FOR_THREADS_NUM='1')
import json,sys,gc,time,argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch,cv2
from numba import set_num_threads,njit,prange
torch.set_num_threads(3)
set_num_threads(3)
cv2.setNumThreads(1)
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy import sparse
from studio import (W,PAIR,SIDES,complete_weights,dual_skin,quat,tensor,to_np,norm,
                    position,tqmul)
from cycle_eval import Reader
from bend_view import ready
from motion_polish import region
from film_check import motions
from batched_response import coefficients
from collision import Surface
from clay import vertex_normals,render
from elastic import diverse
from astraleg_densecpu import evaluate as skin_fast
# The imported hand map kernel's shared limb module sets its own two-thread
# defaults. Keep the original Numba pool size stable for cache recompilation.
os.environ.update(OMP_NUM_THREADS='3',NUMBA_NUM_THREADS='3',MKL_NUM_THREADS='1')
set_num_threads(3)
torch.set_num_threads(3)

OUT=W/'skinAstraDigitQA'
OUT.mkdir(exist_ok=True)
def length(v):return np.linalg.norm(v,axis=-1)
def dot(x,y):return np.einsum('...i,...i->...',x,y)
def path(actor,side):return OUT/f'{actor}-{side}-bank.npz'
def report(name,stats):
    (OUT/(name+'.json')).write_text(json.dumps(stats,indent=2,default=lambda x:x.tolist()if hasattr(x,'tolist')else x))
def localgraph(ids,size,f):
    lut=np.full(size,-1,np.int32);lut[ids]=np.arange(len(ids))
    sub=lut[f]
    return sub[(sub>=0).all(1)]
def neighbors(n,f,focus,count):
    distance=np.full(n,1000,np.int32)
    distance[focus]=0
    for i in range(count):
        more=np.unique(f[(distance[f]<=i).any(1)])
        distance[more]=np.minimum(distance[more],i+1)
    return distance

def bank(a,src,side,cohort,labels,film,rawW,shapes):
    actor=a.who
    p=region(a,'Digits',side)
    j=a.idx[side+'Hand']
    ids=p.ix;raw=p.vertices
    assert np.array_equal(raw,a.first[ids])
    d=np.load(W/'metrics'/f'{actor}-raised152-set150-all152.npz')
    loc=np.full(len(a.P),-1,np.int32);loc[raw]=np.arange(len(raw))
    iv=loc[d['iv']]
    inside=(iv>=0).all(1)
    keep=(d['span']<10.)&inside&(p.mask[iv].max(1)>.12)
    ori=iv[keep];rows=d['rows'][keep]
    # Record longer same-hand cases separately, never optimize them away.
    long=(d['span']>=10.)&inside
    skinJ=a.J[raw].astype(int).copy()
    skinW=a.W[raw].astype('f');skinD=a.D[raw].astype('f')
    skinJ[skinW==0.]=j
    joints,local=np.unique(skinJ,return_inverse=True)
    local=local.reshape(skinJ.shape).astype(np.int32)
    data=[a.morphs(key)[:,ids].astype('f')for key in ('POSITION','NORMAL')]
    active=np.flatnonzero(np.logical_or.reduce([np.any(x!=0.,axis=(1,2))for x in data]))
    allcols=np.union1d(active,np.asarray(p.cols))
    cols=np.searchsorted(allcols,p.cols)
    total=len(src.store)
    old=src.spec['shapes']
    assert list(a.names[:len(old)])==list(old)
    matrices=[];weights=[]
    t0=time.monotonic()
    for j0 in range(0,total,1400):
        m=src.matrices(slice(j0,j0+1400))
        w=complete_weights(a,m,src.coefs(slice(j0,j0+1400)),old)
        weights.append(w[:,allcols].astype('f'))
        matrices.append((np.linalg.inv(m[:,j,None])@m[:,joints]).astype('f'))
    check=np.unique(np.r_[np.linspace(0,total-1,33,dtype=int),rows])
    err=np.abs(np.concatenate(weights)[check]-coefficients(a,src.matrices(check),1)[:,allcols]).max()
    matrices.append((np.linalg.inv(cohort[:,j,None].astype(float))@cohort[:,joints]).astype('f'))
    weights.append(rawW[:,allcols].astype('f'))
    w=np.concatenate(weights)
    data0=dict(actor=actor,side=side,ids=ids,raw=raw,normal=a.N[raw].astype('f'),j=local,w=skinW,d=skinD,
               joints=joints,joint_names=np.asarray(a.joints)[joints],b=p.p.astype(float),f=p.faces.astype(np.int32),
               mask=p.mask.astype('f'),names=p.names,cols=cols,active=np.asarray(a.names)[allcols],
               field=data[0][allcols],shade=data[1][allcols],mat=np.concatenate(matrices),
               weights=w,dense=total,staged=len(film),labels=labels,
               bankLabels=shapes,rows=rows,iv=ori,span=d['span'][keep],extra_iv=iv[long],extra_rows=d['rows'][long],
               groups=d['parts'],check_error=err,pivot=a.jp[j])
    print(actor,side,'verts',len(raw),'joints',len(joints),'D',np.percentile(skinD,[0,50,100]).round(2),
          'active',len(allcols),'rows',len(np.unique(rows)),len(rows),'long',long.sum(),
          'coefficient max delta',round(err,7),'time',round(time.monotonic()-t0,1),flush=True)
    np.savez(path(actor,side),**data0)
def capture(actor):
    a=ready(actor,'high152')
    src=Reader(a,'set150')
    labels,m,w=motions(a,['staged34'])
    extra,M,V=motions(a,['fashion148'])
    shape=np.array([src.name(i)for i in range(len(src.store))])
    for side in SIDES:
        bank(a,src,side,np.concatenate([m,M]),labels+extra,m,np.concatenate([w,V]),shape)
        gc.collect()
def read(actor,side):
    with np.load(path(actor,side),allow_pickle=False)as f:p=SimpleNamespace(**dict(f))
    for key in ['actor','side']:setattr(p,key,str(getattr(p,key)))
    for key in ['dense','staged']:setattr(p,key,int(getattr(p,key)))
    p.name=p.actor+'-'+p.side
    p.F=p.weights[:,p.cols].astype(float)
    p.n=len(p.b)
    p.focus=np.unique(p.iv)
    p.risk=np.unique(p.rows)
    return p

class Poses:
    def __init__(self,p,ids):
        self.p=p
        self.ids=np.asarray(ids)
        ids=self.ids
        self.b=p.b[ids].astype('f')*.001;self.n=p.normal[ids].copy()
        self.field=p.field[:,ids].reshape(len(p.field),-1).copy()
        self.shade=p.shade[:,ids].reshape(len(p.shade),-1).copy()
        self.j=np.ascontiguousarray(p.j[ids],np.int32)
        self.w=np.ascontiguousarray(p.w[ids],'f');self.d=np.ascontiguousarray(p.d[ids],'f')
        _,ix,rv=np.unique(np.c_[self.j,self.w,self.d],axis=0,return_index=True,return_inverse=True)
        self.J=torch.as_tensor(self.j[ix].astype(np.int64))
        self.W=tensor(self.w[ix]);self.D=tensor(self.d[ix])
        self.reverse=rv.ravel()
    def transform(self,rows,fast=False,normals=True):
        p=self.p
        m=p.mat[rows]
        weights=p.weights[rows]
        shape=(len(m),len(self.ids),3)
        x=self.b+(weights@self.field).reshape(shape)
        n=self.n+(weights@self.shade).reshape(shape) if normals else None
        U=tensor(m[:,:,:3,:]);Q=tensor(quat(m[:,:,:3,:3]))
        if fast:
            tv=torch.cat((torch.zeros_like(Q[...,:1]),U[...,3]),-1)
            args=torch.cat((Q,tqmul(tv,Q)*.5),-1)
            q=np.empty(shape,'f')
            skin_fast(self.j,self.w,self.d,to_np(U),to_np(args),x,q)
            if not normals:return q*1000.,None,None
            V=to_np(U).copy();V[...,3]=0.
            args[...,4:]=0.
            N=np.empty_like(q)
            skin_fast(self.j,self.w,self.d,V,to_np(args),n,N)
            return q*1000.,norm(N),None
        M=to_np(dual_skin(U,Q,self.J,self.W,self.D))[:,self.reverse]
        R=M[...,:3]
        q=(np.einsum('...ij,...j->...i',R,x)+M[...,3])*1000.
        if not normals:return q,None,R.copy()
        N=norm(np.einsum('...ij,...j->...i',R,n))
        return q,N,R.copy()
def select_arguments():
    c=argparse.ArgumentParser()
    c.add_argument('--who',nargs='+',choices=PAIR,default=PAIR)
    c.add_argument('--sides',nargs='+',choices=SIDES,default=SIDES)
    return c
if __name__=='__main__':
    opt=select_arguments().parse_args()
    for who in opt.who:
        capture(who)
        gc.collect()
