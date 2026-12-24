"""Resolve independent local folds even when an unrelated limb is also crossing.

Classify each connected set of segment/face contacts by material distance.
The opposite thigh may only be millimetres away in the standing mesh but is
far away along the garment. A separate motion solve must handle those cases.
"""
import time
import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from astrawaist_probe import intrinsic
from astrawaist_hold import (W,make_patch,inspect,choose,shrink,optimize,store,parse,
    run,threadpool_limits,indices,tensor,dot)
from clearance import scan,separating
from collision import Surface,set_num_threads
from elastic import current,relax


def components(r,iv):
    """A connected component can span multiple disjoint parts of one pose."""
    unique,counts=np.unique(r,return_counts=True)
    begin=0
    for row,n in zip(unique,counts):
        end=begin+n
        assert np.all(r[begin:end]==row)
        vs,j=np.unique(iv[begin:end],return_inverse=True)
        ix=j.reshape(-1,5)
        G=sparse.csr_matrix((np.ones(n*4),(ix[:,0].repeat(4),ix[:,1:].ravel())),shape=(len(vs),len(vs)))
        number,component=connected_components(G,directed=False)
        comp=component[ix[:,0]]
        for i in range(number):
            yield np.where(comp==i)[0]+begin
        begin=end


def candidates(a,p,m,w,rows,opt):
    rows=np.unique(rows)
    surf=Surface(p.p,p.faces)
    results=[]
    for n in range(0,len(rows),128):
        sub=rows[n:n+128]
        q=current(a,p,m[sub],w[sub])
        r,iv=scan(q,surf,np.arange(len(q)))
        if len(iv):
            results.append(np.c_[sub[r],iv])
    if not results:return None
    groups=np.concatenate(results)
    r=groups[:,0]
    iv=groups[:,1:]
    geod=intrinsic(p.p,p.edges,iv,opt.distance+1.)
    selected=[]
    for ids in components(r,iv):
        if p.mask[iv[ids]].min()<=opt.core:continue
        if geod[ids].max()>opt.distance:continue
        if opt.focus and geod[ids].max()>42. and int(r[ids[0]]) not in opt.focus:continue
        selected.append(ids)
    if not selected:return None
    keep=np.concatenate(selected)
    index=np.repeat(np.arange(len(selected)),[len(i) for i in selected])
    print(p.id,'isolated folds',len(selected),'poses',np.unique(r[keep]).tolist(),'cuts',len(keep),
          'span',np.percentile(geod[keep],[0,50,100]).round(2),flush=True)
    return r[keep],iv[keep],index


def planes(a,p,m,w,record,opt):
    r,iv,component=record
    rows,idx=np.unique(r,return_inverse=True)
    q=current(a,p,m[rows],w[rows])
    local=q[idx[:,None],iv]
    axes=np.zeros((len(iv),3))
    widths=np.zeros(len(iv))
    amounts=np.ones(len(iv))
    active=np.ones(len(iv),bool)
    if opt.near>0.:
        axis,gap=separating(q,iv,idx)
        for comp in np.unique(component):
            pick=component==comp
            if gap[pick].min() < -opt.near:continue
            active[pick]=False
            axes[pick]=axis[pick]
            widths[pick]=min(opt.margin,.08)
    p.relax=['LeftUpLeg','RightUpLeg','Spine','Spine1','Spine2']
    if opt.knee:p.relax+=['LeftLeg','RightLeg']
    for alpha in (.985,.960,.925,.875,.80,.68,.53,.32,.08,0.):
        if not np.any(active):break
        which,sub=np.unique(idx[active],return_inverse=True)
        mat=relax(a,p,m[rows[which]],alpha)
        coeff=np.stack([a.weights(t)for t in mat])
        ref=current(a,p,mat,coeff)
        ids=np.where(active)[0]
        axis,gap=separating(ref,iv[ids],sub)
        # Keep a coherent side assignment across each fold. A contact that
        # only clears at the final pose needs a smaller material margin.
        for comp in np.unique(component[ids]):
            pick=np.where(component[ids]==comp)[0]
            if alpha>.0 and gap[pick].min()<min(opt.margin*.53,.066): continue
            dst=ids[pick]
            active[dst]=False
            axes[dst]=axis[pick]
            widths[dst]=np.minimum(.62*gap[pick],opt.margin)
            amounts[dst]=alpha
    dist=np.einsum('ijk,ik->ij',local,axes)
    need=widths+dist[:,:2].max(1)-dist[:,2:].min(1)
    keep=(widths>.0001)
    for c in np.unique(component):
        ids=np.where(component==c)[0]
        if need[ids].max()>opt.limit_gap:keep[ids]=False
    if not np.any(keep):return None
    print('SAT planes',keep.sum(),'opened at',np.round(np.percentile(amounts[keep],[0,50,100]),3),
          'required',np.round(np.percentile(need[keep],[0,50,100]),3),flush=True)
    return r[keep],p.ix[iv[keep]],axes[keep],widths[keep]


def neighborhood(q,p):
    # Non-adjacent edge/face pairs near a deformed fold. Include neighbors
    # that have never crossed but could be the next to close in a solve.
    eps=1.15
    tri=q[p.faces]
    lower=tri.min(1)-eps
    upper=tri.max(1)+eps
    center=tri.mean(1)
    radius=np.linalg.norm(tri-center[:,None],axis=-1).max()+eps
    tree=cKDTree(center)
    parts=[]
    for n in range(0,len(p.edges),360):
        edges=p.edges[n:n+360]
        ends=q[edges]
        lo=ends.min(1)
        hi=ends.max(1)
        half=.5*np.linalg.norm(ends[:,0]-ends[:,1],axis=1)
        pts=tree.query_ball_point(ends.mean(1),r=radius+half)
        i=np.arange(len(edges)).repeat([len(k) for k in pts])
        if not len(i):continue
        j=np.concatenate(pts).astype(int)
        near=((hi[i]>lower[j])&(lo[i]<upper[j])).all(1)
        i=i[near]
        j=j[near]
        a,b=edges[i],p.faces[j]
        valid=~(a[:,:,None]==b[:,None,:]).any((1,2))
        uv=np.c_[a[valid],b[valid]]
        uv=uv[p.mask[uv].max(1)>.0004]
        if len(uv):parts.append(uv)
    return np.concatenate(parts) if parts else np.empty((0,5),int)


def guard(a,p,m,w,opt):
    # A move that improved local strain must not silently close a fold
    # found in a different pose. Track those previously coincident pairs.
    raw=[]
    lut=np.full(len(a.p),-1)
    lut[p.ix]=np.arange(len(p.ix))
    for tag in opt.guard or ():
        with np.load(W/'metrics'/f'{tag}-{a.who}-contacts.npz') as src:
            iv=lut[src['iv']]
            active=(iv>=0).all(1)&(p.mask[iv].max(1)>.0004)&(src['geod']<68.)
            if active.any():raw.append(np.c_[src['rows'][active],iv[active]])
    if opt.guard_rows:
        sample=current(a,p,m[opt.guard_rows],w[opt.guard_rows])
        for row,q in zip(opt.guard_rows,sample):
            iv=neighborhood(q,p)
            if len(iv):raw.append(np.c_[np.full(len(iv),row),iv])
    if not raw:return None
    pairs=np.unique(np.concatenate(raw),axis=0)
    iv=pairs[:,1:]
    r=pairs[:,0]
    rows,idx=np.unique(r,return_inverse=True)
    q=current(a,p,m[rows],w[rows])
    axis,gap=separating(q,iv,idx)
    use=(gap>.00019)&(gap<1.27)
    if not np.any(use):return None
    margin=np.minimum(.80*gap[use],.132)
    print('guard',use.sum(),'pairs in',len(np.unique(r[use])),'poses',flush=True)
    return r[use],p.ix[iv[use]],axis[use],margin


def cost(p,sel,history,opt,weight=None):
    rows,vertices,axis,margin=[np.concatenate(z) for z in zip(*history)]
    where=np.searchsorted(sel,rows)
    ix=np.searchsorted(p.ix,vertices)
    assert np.array_equal(p.ix[ix],vertices)
    assert np.array_equal(sel[where],rows)
    ix=indices(ix+where[:,None]*p.n)
    axis=tensor(axis)
    margin=tensor(margin)
    strength=opt.strength if weight is None else weight
    def expense(q):
        projection=dot(q.reshape(-1,3)[ix],axis[:,None,:])
        diff=margin[:,None,None]+projection[:,:2,None]-projection[:,None,2:]
        return strength*diff.relu().square().sum()
    return expense


def contact(a,folder,m,w,opt):
    set_num_threads(5)
    # All source intersections, plus a guard set in the actual exercises.
    with np.load(W/'metrics'/f'waistAstraInitial-{a.who}-contacts.npz') as src:
        rows=np.unique(np.r_[src['rows'],np.arange(5503,len(m),opt.stride)])
    for tag in opt.prior:
        with np.load(W/'metrics'/f'{tag}-{a.who}-contacts.npz') as src:
            rows=np.unique(np.r_[src['rows'],rows])
    for group in opt.groups:
        t=time.monotonic()
        history=[]
        key=np.empty(0,int)
        for rnd in range(opt.rounds+1):
            p=make_patch(a,group,opt.knee and group in ('front','rear'))
            if opt.knee and not opt.first_bend:
                p.names=[name for name in p.names if not name.endswith(('Knee45','Knee48'))]
                p.cols=[a.names.index(name) for name in p.names]
            risk,rank,hot=inspect(a,p,m,w,opt)
            trial=np.unique(np.r_[rows,np.flatnonzero(risk>0),np.asarray(opt.focus,int)])
            record=candidates(a,p,m,w,trial,opt)
            if record is None:
                print(p.id,'no independent fold on',len(trial),'poses',flush=True)
                break
            if rnd==opt.rounds:break
            plane=planes(a,p,m,w,record,opt)
            if plane is None:break
            history.append(plane)
            affected=np.unique(np.concatenate([v.ravel() for _,v,*_ in history]))
            hot=np.unique(np.r_[hot,np.searchsorted(p.ix,affected)])
            shrink(p,hot,opt.rings)
            boot=choose(w[:,p.cols],risk,rank,opt)
            contact_rows=np.concatenate([v[0] for v in history])
            sel=np.unique(np.r_[key,boot,contact_rows])
            if len(sel)<opt.history:key=sel
            keep=guard(a,p,m,w,opt) if opt.guard or opt.guard_rows else None
            if keep is not None:
                sel=np.unique(np.r_[sel,keep[0]])
                barrier=cost(p,sel,[keep],opt,weight=opt.guard_weight)
            penalty=cost(p,sel,history,opt)
            def contact_cost(q):
                return penalty(q)+(barrier(q) if keep is not None else 0.)
            d=optimize(a,p,m,w,sel,opt,contact_cost)
            torch.cuda.empty_cache()
            store(a,p,d,m,w,sel,folder,opt.dest+f'-{rnd}',opt.shade)
            torch.cuda.empty_cache()
            print('time',round(time.monotonic()-t,2),'peak GB',round(torch.cuda.max_memory_reserved()/1e9,3),flush=True)


if __name__=='__main__':
    ap=parse()
    for k,v in [('distance',38.),('core',.023),('margin',.20),('strength',.12),('limit-gap',4.2),('near',0.)]:
        ap.add_argument('--'+k,type=float,default=v)
    ap.add_argument('--stride',type=int,default=17)
    ap.add_argument('--focus',type=int,nargs='+',default=[])
    ap.add_argument('--prior',nargs='*',default=[])
    with threadpool_limits(limits=1,user_api='blas'):
        run(ap.parse_args(),contact)
