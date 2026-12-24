"""Temporal guard for the rigid arm solve. Bound extra acceleration measured
at three joint landmarks, not angular speeds in arbitrarily scaled channels.
Linearization points are recomputed from the active cones each pass.
"""
import numpy as np
from scipy import sparse as sp

def normguard(K,motion,active,delta,prev,u,cap,weight,lim):
    nxt=np.argsort(prev)
    n=len(prev);b=len(active)
    diag=np.asarray([.85,.66,.62])
    T=motion[:,:,:9].reshape(b,2,3,3,4)/diag[None,None,:,None,None]
    def travel(u):
        q=(K@u.reshape(-1,4)).reshape(n,2,4)
        x=(delta.reshape(n,2,3,3)/diag[None,None,:,None]).copy()
        x[active]+=np.einsum('nbijd,nbd->nbij',T,q[active])
        return x[prev]+x[nxt]-2.*x
    phase=travel(u)
    limit=np.array([cap,cap,cap*1.26])
    amount=np.linalg.norm(phase,axis=-1)/limit
    loc=np.nonzero(amount>.61)
    priority=amount[loc].argsort()[::-1][:lim]
    row,side,point=[j[priority]for j in loc]
    print('temporal cones',len(row),'peak',np.round(amount.max((0,1))*limit,1),flush=True)
    if not len(row):return None
    lookup=np.full(n,b,int);lookup[active]=np.arange(b)
    T=np.concatenate([T,np.zeros_like(T[:1])])
    J=None
    for ids,c in [(prev[row],1.),(row,-2.),(nxt[row],1.)]:
        parts=T[lookup[ids],side,point]*c
        B=K[ids*2+side]
        p=np.repeat(np.arange(len(row)),np.diff(B.indptr))
        block=sp.bsr_matrix((parts[p]*B.data[:,None,None],B.indices,B.indptr),shape=(len(row)*3,K.shape[1]*4))
        J=block if J is None else J+block
    J=J.tocsr()
    J.eliminate_zeros()
    raw=phase[row,side,point]-np.asarray(J@u).reshape(-1,3)
    scale=weight*diag[point]**2
    caps=limit[point]
    def scaled(D):
        M=(J@D).tocsr()
        MT=M.T.tocsr()
        def penalty(z):
            diff=raw+(M@z).reshape(-1,3)
            dist=np.sqrt(np.sum(diff*diff,axis=1)+1.e-10)
            excess=np.maximum(0.,dist-caps)
            factor=excess*scale
            value=np.dot(factor,excess)
            grad=MT@(diff*(factor/dist)[:,None]).ravel()
            return value,grad
        return penalty
    return scaled
