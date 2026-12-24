"""Constrain compressed edges and opening folds on the assembled motion library.
Fit only corrections that travel with the rig. Preserve bind positions and the
normal component of motion as far as possible. Sample the independent bank
and penalise *new* outliers there, rather than fitting its full motion.
"""
from critical import *
from microdif import material
from rig import control_names

def data(a,p,m,w,idx):
    S=Skin(a,p.ix)
    q=[];n=[];h=[]
    for j in range(0,len(idx),96):
        k=idx[j:j+96]
        b,v=S.evaluate(m[k],w[k])
        q.append(b*1e3);n.append(v);h.append(maps(a,m[k],p.ix))
    return torch.cat(q),torch.cat(n),torch.cat(h)
def solve_local(a,p,m,w,cut,o):
    F=w[:,p.cols].astype('d')
    active=region_values(p)
    i,j,x,y,z,L,A,em,fm=active
    use=(em>.004)&(L>=o.length)
    good=(fm>.004)&(A>=o.area)
    assert use.any() and good.any()
    film=np.unique(np.r_[np.arange(0,cut,3),diverse(F[:cut],o.n)])
    guard=np.unique(np.r_[diverse(F[cut:],o.guard)+cut,np.asarray(o.near,dtype=int)+cut])
    ids=np.r_[film,guard]
    n=len(film)
    q,N,H=data(a,p,m,w,ids)
    ref=(.5*(F.T@F)/len(F)+.5*(F[ids].T@F[ids])/len(ids))
    v,r=torch.linalg.eigh(tensor(ref))
    pre=r@torch.diag(torch.rsqrt(v.clamp_min(0.)+o.ridge))
    T=tensor(F[ids])@pre
    s=tensor(p.mask)[None,:,None]
    param=torch.nn.Parameter(torch.zeros((len(p.cols),p.n,3),device=DEFAULT_DEVICE))
    pose_weight=torch.ones((len(q),1),device=DEFAULT_DEVICE);pose_weight[:n]=o.film
    O=(q[:,j]-q[:,i]).norm(dim=-1)/L
    initial=torch.linalg.cross(q[:,y]-q[:,x],q[:,z]-q[:,x])
    U=unit(N[:,x]+N[:,y]+N[:,z])
    size=initial.norm(dim=-1).clamp_min(.0001)
    old=(initial*U).sum(-1)/A
    low=torch.minimum(O,torch.full_like(O,o.minimal));low[:n]=o.minimal
    high=torch.maximum(O,torch.full_like(O,o.maximum));high[:n]=o.maximum
    threshold=torch.minimum(old,torch.full_like(old,o.floor));threshold[:n]=o.floor
    # Length thresholds use real tangent spans in mm. Give the smallest
    # triangles a separate orientation guard before moving an endpoint.
    wd=pose_weight*use*L.clamp(.65,3.).square()
    wt=pose_weight*good
    stiff=pose_weight[:,:,None].sqrt()
    def value(report=False):
        field=(pre@param.flatten(1)).view_as(param)*s
        move=(T@param.flatten(1)).view_as(q)*s
        dx=mul3(H,move)
        P=q+dx
        edge=(P[:,j]-P[:,i]).norm(dim=-1)/L
        face=torch.linalg.cross(P[:,y]-P[:,x],P[:,z]-P[:,x])
        projected=(face*U).sum(-1)/A
        direction=(face*unit(initial)).sum(-1)/size
        align=(unit(face)*U).sum(-1)
        change=(unit(face)-unit(initial)).square().sum(2)
        axial=dot(dx,N)
        pen=(((low-edge).relu().square()+(edge-high).relu().square())*wd).sum()
        orientation=(((threshold-projected).relu().square()+.071*(.48-align).relu().square()
                     +.011*(.72-direction).relu().square())*wt).sum()
        delta=dx.square().sum(2)
        # A small neighbourhood can slide, with the dorsal surface held by
        # the outer rings. Shape changes at the outer ring fade smoothly.
        mag=.004*delta+.021*axial.square()+.18*(delta.clamp_min(.00000001).sqrt()-o.bound).relu().square()
        energy=(mag*pose_weight).sum()+.016*(change*wt).sum()
        energy+=.027*(field[:,i]-field[:,j]).square().sum()+.008*field.square().sum()
        energy+=.009*param.square().sum()+.09*(field.norm(dim=-1)-1.6).relu().square().sum()
        preserve=.0018*((O-edge).square()*wd).sum()
        if report:
            print('sampled',n,len(guard),'geometry',p.id,p.n,'controls',len(p.cols),'min',round(edge[:n,use].min().item(),4),
                'max',round(edge[:n,use].max().item(),4),'pinches',int((edge[:n,use]<.35).sum()),
                'facing',round(align[:,good].min().item(),3),'shift/normal',round(dx.norm(dim=-1).max().item(),3),round(axial.abs().max().item(),3),
                'scores',np.round([pen.item(),orientation.item(),energy.item(),preserve.item()],4).tolist(),flush=True)
            return to_np(field)
        return pen*o.edge+orientation*o.orient+(energy+preserve)*o.scale
    opt=torch.optim.LBFGS([param],history_size=14,lr=.82,line_search_fn='strong_wolfe',max_iter=o.iters,tolerance_change=1.e-8)
    def stepfit():
        opt.zero_grad(set_to_none=True);cost=value();cost.backward();return cost
    with torch.no_grad():value(True)
    opt.step(stepfit)
    with torch.no_grad():d=value(True)
    assert np.isfinite(d).all()
    return d,ids
def run(o):
    set_num_threads(4);torch.set_num_threads(3)
    a,out=start(o.who,o.src,o.dest)
    labels,film,coeff=motions(a,[o.motion])
    cut=len(film)
    m,w,_=bank(a,o.cap)
    M=np.concatenate((film,m));Wgt=np.concatenate((coeff,w))
    del m,w
    for side in o.sides:
        p=Patch(a,o.group,side)
        if o.group in ('Elbow','Shoulder'):
            for name in control_names(a,'Shoulder' if o.group=='Elbow' else 'Elbow',side):
                if name.startswith('Response') and name not in p.names:
                    p.names.append(name);p.cols.append(a.names.index(name))
        selected=o.left if side=='Left'else o.right
        if not selected:continue
        # Couple only in the source region and a small transition belt.
        material(a,p,selected,o.radius)
        d,rows=solve_local(a,p,M,Wgt,cut,o)
        normals=normal(a,p.ix,p.faces,M[rows],Wgt[rows],Wgt[rows][:,p.cols],d,weights=np.where(rows<cut,2.,1.))
        path=out/f'{o.dest}-{p.id}.npz'
        np.savez(path,ix=p.ix,rawIndex=a.first[p.ix],names=p.names,p=d*.001,n=normals*o.shade)
        apply_patch(a,path)
        torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who',choices=PAIR);p.add_argument('src');p.add_argument('dest')
    p.add_argument('--motion',default='staged19');p.add_argument('--cap',default='sweep38')
    p.add_argument('--group',default='Elbow');p.add_argument('--sides',nargs='+',default=SIDES)
    for k in ('left','right','near'):p.add_argument('--'+k,type=int,nargs='+',default=[])
    for k,v in [('iters',192),('guard',142),('n',54)]:p.add_argument('--'+k,type=int,default=v)
    for k,v in [('film',2.55),('maximum',1.97),('minimal',.379),('floor',.135),('edge',5.9),('orient',2.7),
        ('scale',1.),('shade',.8),('ridge',.0011),('radius',19.),('bound',.68),('area',.27),('length',.71)]:
        p.add_argument('--'+k,type=float,default=v)
    with threadpool_limits(limits=1,user_api='blas'):run(p.parse_args())

