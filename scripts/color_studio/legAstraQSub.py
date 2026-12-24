"""Interpolate the raw skeletal transforms locally for finer probes of each crossing."""
from legAstraQDetail import *
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
from arm_local import radial


def interp(a,raw,u):
    # Barycentric position plus geodesic rotation on local joint frames.
    # Preserve the world pivots of the given original at both endpoints.
    ix=np.floor(u).astype(int);s=(u-ix)[:,None,None]
    source=raw.matrices(np.unique(np.r_[ix,ix+1]))
    li=np.searchsorted(np.unique(np.r_[ix,ix+1]),ix)
    R=source[:,:,:3,:3].copy()
    v=position(source,a.jp)
    n=np.array(a.parents)
    ids=np.where(n>=0)[0]
    B=R[:,n[ids]].swapaxes(2,3)
    R[:,ids]=B@R[:,ids]
    v[:,ids]=np.einsum('bsij,bsj->bsi',B,v[:,ids]-v[:,n[ids]])
    R0=R[li]
    axis=Rotation.from_matrix((R[li+1]@R0.swapaxes(2,3)).reshape(-1,3,3)).as_rotvec().reshape(len(ix),-1,3)
    M=Rotation.from_rotvec((axis*s).reshape(-1,3)).as_matrix().reshape(R0.shape)@R0
    p=v[li]+s*(v[li+1]-v[li])
    todo=n>=0
    while todo.any():
        j=np.flatnonzero(todo&~todo[n])
        assert len(j)
        par=n[j]
        p[:,j]=p[:,par]+np.einsum('bsij,bsj->bsi',M[:,par],p[:,j])
        M[:,j]=M[:,par]@M[:,j]
        todo[j]=False
    x=source[li].copy()
    x[:,:,:3,:3]=M
    x[:,:,:3,3]=p-np.einsum('bsij,sj->bsi',M,a.jp)
    return x


def zone(a,center,sign):
    ids=np.flatnonzero(mask(a,SIDES[sign]))
    toe=a.jp[a.idx[SIDES[sign]+'ToeBase']]
    ids=ids[(a.p[ids,1]<.09)&(a.p[ids,2]>toe[2]-.034)]
    ankle=np.flatnonzero(mask(a,SIDES[1-sign])&(a.p[:,1]<.214))
    return pair_mesh(a,ids,ankle,True)


def clearance(q,n,x,range_=10.):
    out=[]
    for i in range(len(q)):
        d,k=cKDTree(q[i,x:]).query(q[i,:x])
        k+=x
        axis=n[i,k]
        dot=np.einsum('ij,ij->i',axis,n[i,:x])
        dist=np.einsum('ij,ij->i',q[i,:x]-q[i,k],axis)
        good=(d<range_)&(dot<-.60)
        # Deepest approximation is useful for ranking candidates. Exact crossings
        # and a separate surface-to-surface gap are the acceptance criteria.
        sep=np.min(dist[good],initial=range_)
        worst=axis[np.argmin(np.where(good,dist,1.e6))]
        out.append(np.r_[d.min(),sep,worst])
    return np.asarray(out)


def load(a,center,sign,sub=8):
    times=center+np.arange(-2*sub,3*sub+1)/sub
    raw=interp(a,a.raw,times)
    v=a.route
    u=upstream(a,raw,v)
    act=arc.out(a,u,v.line['cross'])
    lim=np.asarray(v.line['cross']['limit'])
    y=arc.factors(a,u)*v.line['cross']['metric']
    rig=zone(a,center,sign)
    def evaluate(flow,verbose=False):
        moves=lim*np.tanh(np.arctanh(act/lim)+flow/lim)
        poses=surface(a,u,v,moves)
        c=coefficients(a,poses)
        q,n=rig.skin.pose(poses,c)
        h=exact(rig,q)
        g=clearance(q*1.e3,n,rig.split)
        if verbose:
            for j in np.flatnonzero((h>0)|(times%1==0.)):
                print('     ',times[j],int(h[j]),'closest, signed, axis',g[j].round(2),flush=True)
        d=g[:,1].argmin()
        print('   min',g[:,1].min().round(3),'time',times[d],'pairs',np.sum(h),'peak',h.max(),'count',np.count_nonzero(h),flush=True)
        return poses,h,g
    return times,y,evaluate


def test(a,origin,k):
    print('test',origin,a.Q.name(origin),'moving limb',SIDES[k],flush=True)
    times,x,replay=load(a,origin,k,sub=5)
    step=np.zeros((*x.shape[:2],5))
    m,h,g=replay(step,True)
    for action in ([0,0,-5,0,0],[0,0,-7,0,0],[0,0,-9,0,0],
                   [0,2,-5,0,0],[0,3,-6,0,0],[0,3,-7,0,0],
                   [0,2,-5,0,-.01],[0,3,-6,0,-.01]):
        step[:,k]=action
        print('   action',action,flush=True)
        t,H,Z=replay(step)
        diff=size(stations(a,t)[:,k]-stations(a,m)[:,k])
        print('   knee/ankle mm',diff.max(0).round(2),flush=True)


if __name__=='__main__':
    a=open_set('mr-color')
    for i,k in [(255694,0),(264334,1)]:test(a,i,k)
