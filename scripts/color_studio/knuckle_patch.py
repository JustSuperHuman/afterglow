"""Submillimetre local folds in dense recordings.

An inequality on each intersecting edge and face is expressed in the same
rig's control basis. Smooth the displacements on the surface, with the
recorded exercise grips forming a separate high-weight preservation set.
"""
from elastic import Contact,Surface,relax,scan,separating,current,normal,diverse
from studio import *
from light_direction import take_data
from motion_polish import region,live
from touch_up import start
from fit import apply_patch
from batched_response import coefficients
from cycle_eval import Reader
from critical import restrict
from numba import set_num_threads
from threadpoolctl import threadpool_limits
from scipy.spatial.transform import Rotation
import torch,time,argparse

def hits(p,surf,q,o):
    r,I=scan(q,surf,np.arange(len(q)))
    dist=np.linalg.norm(p.p[I[:,:2]].mean(1)-p.p[I[:,2:]].mean(1),axis=1)
    keep=(dist<o.bound)&(p.mask[I].max(1)>.01)
    return r[keep],I[keep]

def constraints(a,p,M,solver,base,rows,iv,history,o):
    # Three tests per edge end. Keep every half-space from previous rounds.
    pairs=np.c_[rows,iv]
    fresh=np.array([tuple(t)not in history for t in pairs],bool)
    if not fresh.any():return 0
    history.update(map(tuple,pairs[fresh]))
    todo=np.flatnonzero(fresh)
    total=0
    for step in [.989,.96,.91,.82,.735,.56,.32,.0]:
        if not len(todo):break
        e=iv[todo]
        r=rows[todo]
        unique,ix=np.unique(r,return_inverse=True)
        ref=relax(a,p,M[unique],step)
        # Strip out the global rotation from the relaxed hand. The axis
        # should follow the hand even when its wrist rotates 90 degrees.
        key=a.idx[p.side+('Hand'if p.group=='Digits' else 'Arm')]
        point=current(a,p,ref,coefficients(a,ref,2))
        axis,gap=separating(point,e,ix)
        good=gap>max(o.margin*.23,.000015)
        todo=todo[~good]
        if not good.any():continue
        r=r[good];e=e[good]
        rot=M[r,key,:3,:3]@ref[ix[good],key,:3,:3].transpose(0,2,1)
        axis=np.einsum('nij,nj->ni',rot,axis[good])
        gap=gap[good]
        delta=base[r[:,None],e]
        projection=np.einsum('ijk,ik->ij',delta,axis)
        i=np.array([0,0,0,1,1,1]);j=np.array([2,3,4,2,3,4])
        bound=projection[:,i]-projection[:,j]+np.minimum(o.margin,.53*gap)[:,None]
        solver.data.append((r.repeat(6),e[:,i].ravel(),e[:,j].ravel(),axis.repeat(6,axis=0),bound.ravel()))
        total+=len(e)
    return total

def run(a,folder,side,o):
    p=region(a,o.group,side)
    with np.load(W/'metrics'/(a.who+'-'+o.risk+'.npz'))as d:
        locate=np.full(len(a.P),-1,int);locate[p.vertices]=np.arange(p.n)
        iv=locate[d['iv']];r=d['rows']
        ok=(iv>=0).all(1)&(d['span']<o.bound)&(p.mask[iv].max(1)>.23)
        focus=np.unique(iv[ok])
        if not len(focus):return
        rows=np.unique(r[ok])
        print(a.who,p.id,'source',len(focus),'vertices',len(rows),'poses',int(ok.sum()),'cuts',flush=True)
    restrict(p,focus,o)
    surf=Surface(p.p,p.faces)
    src=Reader(a,o.library)
    M=src.matrices(rows)
    m,_,_=take_data(a,o.film)
    L=live(o.library,a.who)[0]
    basis=np.concatenate([m.astype(float),L.astype(float),M])
    matrix=a.canonical(basis,'Hips')
    W0=coefficients(a,matrix,3)
    M=matrix[-len(rows):]
    w=W0[-len(rows):]
    F=W0[:,p.cols].astype('d')
    med=F[len(m):]
    G=w[:,p.cols].astype('d')
    film=F[:len(m)]
    cov=med.T@med/len(med)+o.hold*(film.T@film)/len(m)+np.eye(len(p.cols))*o.ridge
    H=np.linalg.inv(cov)
    base=current(a,p,M,w)
    s=Contact(a,p,surf,M,w,G,H,o)
    s.factored=True
    history=set()
    q=base
    best=None;low=1.e11
    tic=time.monotonic()
    for loop in range(o.loops+1):
        rows0,iv=hits(p,surf,q,o)
        print(loop,'strikes',len(rows0),'poses',len(np.unique(rows0)),round(time.monotonic()-tic,1),'s',flush=True)
        value=len(rows0)+len(np.unique(rows0))*4
        if not loop:low=value
        elif value<low:
            delta=d.reshape(len(d),-1)
            drift=np.linalg.norm((film@delta).reshape(len(film),-1,3),axis=-1).max()
            new=np.linalg.norm((med@delta).reshape(len(med),-1,3),axis=-1).max()
            print('max change, grip and motion',drift.round(5),new.round(5),'mm',flush=True)
            if drift<=o.grip and new<=o.travel:low=value;best=d.copy()
        if not len(rows0)or loop==o.loops or len(rows0)>o.ceiling:break
        number=constraints(a,p,M,s,base,rows0,iv,history,o)
        if not number:break
        d=s.solve()
        q=s.apply(base,d)
        if np.linalg.norm(q-base,axis=-1).max()>o.travel*2.:break
    if best is None:
        print('No accepted repair',p.id,flush=True)
        return
    ix=np.unique(np.r_[diverse(film,36),len(film)+diverse(med,95),
                        len(F)-len(G)+diverse(G,43)])
    N=normal(a,p.ix,p.faces,matrix[ix],W0[ix],F[ix],best,np.where(ix<len(film),14.,1.))
    power=np.linalg.norm((film@N.reshape(len(N),-1)).reshape(len(film),-1,3),axis=2).max()
    if power>o.normal:N*=o.normal/power
    keep=(np.max(abs(best),axis=(0,2))>.000075)|(np.max(abs(N),axis=(0,2))>.00014)
    target=folder/(o.dest+'-'+p.id+'.npz')
    assert not target.exists()
    np.savez_compressed(target,ix=p.ix[keep],rawIndex=a.first[p.ix[keep]],names=p.names,
                   p=best[:,keep]*.001,n=N[:,keep]*o.shade)
    apply_patch(a,target)
    test,_=hits(p,surf,current(a,p,M,w),o)
    print('stored',p.id,int(keep.sum()),'after',len(test),'cuts',len(np.unique(test)),'poses',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for v in ['who','source','dest']:p.add_argument(v)
    p.add_argument('--sides',nargs='+',default=SIDES)
    p.add_argument('--group',default='Digits');p.add_argument('--film',default='staged34')
    p.add_argument('--library',default='set145');p.add_argument('--risk',default='raised148-set145-all149')
    for k,v in dict(stretch=1.95,bend=14.,bound=12.,margin=.004,loops=5,tol=.005,
        iters=82,hold=320.,ridge=.00044,rings=4,grip=.051,travel=.63,normal=.021,
        shade=.64,ceiling=6700,threads=2).items():
        p.add_argument('--'+k,type=type(v),default=v)
    o=p.parse_args()
    torch.set_num_threads(o.threads);set_num_threads(o.threads)
    with threadpool_limits(limits=1,user_api='blas'):
        a,folder=start(o.who,o.source,o.dest)
        for side in o.sides:run(a,folder,side,o)

