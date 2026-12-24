"""Fit residual strain inequalities on the worst faces of each motion sweep.

The active set contains the actual long and short edges and the area and
orientation constraints of small triangles. The regularizer penalizes
displacement in the motion basis and local strain on the same surface.
"""
import sys,math,json,gc
from strain import *
from film_check import motions
from fit import soft
from rig import control_names

def region_values(p,ids=None):
    l,r=torch.as_tensor(p.edges.T.astype('int64'),device=DEFAULT_DEVICE)
    i,j,k=torch.as_tensor(p.faces.T.astype('int64'),device=DEFAULT_DEVICE)
    V=tensor(p.p)
    area=torch.linalg.cross(V[j]-V[i],V[k]-V[i]).norm(dim=-1)
    length=(V[l]-V[r]).norm(dim=-1)
    weight=tensor(p.mask)
    return (l,r,i,j,k,length.clamp_min(.03),area.clamp_min(.01),
            torch.maximum(weight[l],weight[r]),torch.maximum(torch.maximum(weight[i],weight[j]),weight[k]))

def measure(q,N,S):
    l,r,i,j,k,length,area,_,_=S
    e=(q[:,l]-q[:,r]).norm(dim=-1)/length
    v=q[:,i]
    n=torch.linalg.cross(q[:,j]-v,q[:,k]-v)
    A=n.norm(dim=-1).clamp_min(.0001)
    T=unit(N[:,i]+N[:,j]+N[:,k])
    P=dot(n,T)
    return e,P/area,P/A,A/area

def probe(a,p,opt,M,w,cut):
    skin=Skin(a,p.ix)
    S=region_values(p)
    le,ar,me,mf=S[5:]
    live=(le>=opt.length)&(me>.019)
    wall=(ar>=opt.area)&(mf>.019)
    ev=torch.zeros_like(le);fv=torch.zeros_like(ar)
    ie,ig=[torch.zeros_like(v,dtype=torch.int64)for v in (le,ar)]
    ranking=[]
    sums=torch.zeros(9,device=DEFAULT_DEVICE)
    for n in range(0,len(w),58):
        sl=slice(n,n+58)
        q,N=skin.evaluate(M[sl],w[sl])
        e,b,c,v=measure(1000.*q,N,S)
        x=((e-opt.high).relu()+1.22*(opt.low-e).relu())*live
        y=((opt.under-b).relu()+.31*(opt.align-c).relu())*wall
        if n<cut:
            x=x*1.41;y=y*1.22
        peakE,rE=x.max(0);peakF,rF=y.max(0)
        ie=torch.where(peakE>ev,rE+n,ie)
        ig=torch.where(peakF>fv,rF+n,ig)
        ev=torch.maximum(ev,peakE);fv=torch.maximum(fv,peakF)
        ranking.append(x.square().sum(1)+2.*y.square().sum(1))
        for j,t in enumerate([e>2.,e<.35,e>1.84,e<.29,c<0.,v<.1,b<.125,c<.62,c<.27]):
            sums[j]+=(t&(live if j<4 else wall)).sum()
    print('full',p.id,'edge 2 .35 1.84 .29 / flip area projected .62 .27',to_np(sums).astype(int).tolist(),flush=True)
    risk=to_np(torch.cat(ranking));ev=to_np(ev);fv=to_np(fv)
    er=to_np(ie);fr=to_np(ig)
    r=np.bincount(np.r_[er,fr],weights=np.r_[ev,fv],minlength=len(w))
    scored=risk**.42*(r+.15)**.55
    chosen=np.argsort(-scored)[:min(opt.part,np.count_nonzero(scored))]
    hot=np.unique(np.r_[p.edges[ev>0].ravel(),p.faces[fv>0].ravel()])
    print('critical',len(hot),'hot sites',np.round([ev.max(),fv.max()],4),'rows',len(chosen),flush=True)
    return chosen,hot

def restrict(p,hot,opt):
    x=np.zeros(p.n)
    x[hot]=1.
    for j,factor in enumerate((1.,.85,.53,.25,.068)[:opt.rings]):
        v=np.unique(p.edges[(x[p.edges]>0).any(1)])
        x[v]=np.maximum(x[v],factor)
    p.mask*=x
    reduce_patch(p,p.mask>0.)

def train(a,p,M,w,cut,sel,opt):
    s=Skin(a,p.ix)
    batches=[];field=[]
    for n in range(0,len(sel),36):
        sl=sel[n:n+36]
        batches.append(s.evaluate(M[sl],w[sl]))
        field.append(maps(a,M[sl],p.ix))
    Q=torch.cat([u[0]for u in batches])*1000.
    N=torch.cat([u[1]for u in batches])
    R=torch.cat(field)
    del batches,field
    vals=region_values(p)
    l,r,i,j,k,L,A,em,fm=vals
    et=(em>.0)*soft((L-opt.length*.46)/(.51*opt.length))
    ft=(fm>.0)*soft((A-opt.area*.45)/(.58*opt.area))
    scale=tensor(p.mask)[:,None]
    X=tensor(w[:,p.cols])
    # Two covariances keep general motion smooth as well as the active batch.
    posewt=tensor(np.where(sel<cut,opt.film,1.))[:,None]
    F=X[indices(sel)]
    covariance=.75*(X.T@X)/len(X)+.25*(F.T@F)/len(F)
    # Optional guard for small anatomical repairs in imported motion.
    # The fitted grip remains inside its original contact tolerance.
    lock=getattr(opt,'hold_film',0.)
    if lock and cut:covariance=covariance+lock*(X[:cut].T@X[:cut])/cut
    v,u=torch.linalg.eigh(covariance)
    H=u@torch.diag(torch.rsqrt(v.clamp_min(0.)+opt.ridge))
    G=F@H
    params=torch.nn.Parameter(torch.zeros((len(H),p.n,3),device=H.device))
    axes=unit(N[:,i]+N[:,j]+N[:,k])
    smooth=Linear(sparse.eye(p.n)-p.smooth_operator())
    print('solve',len(sel),'x',p.n,'x',len(H),flush=True)
    if lock and cut:
        # A contact pose is a preservation constraint in this pass. Other
        # passes retain the original inequality fit on all selected rows.
        posewt=torch.where(indices(sel)[:,None]<cut,0.,posewt)
        guard=X[:cut]@H
        guard=guard.T@guard
    contact=getattr(opt,'contact_rows',None)
    def cost(parts=False):
        v=(G@params.flatten(1)).view(len(G),p.n,3)*scale
        dx=mul3(R,v)
        q=Q+dx
        e=(q[:,l]-q[:,r]).norm(dim=-1)/L
        c=q[:,i]
        face=torch.linalg.cross(q[:,j]-c,q[:,k]-c)
        d=dot(face,axes);b=d/A
        a=face.norm(dim=-1).clamp_min(.001)
        proj=d/a
        te=3.8*(e-opt.high).relu().square()+3.5*(opt.low-e).relu().square()
        te+=.15*((e-(opt.high-.13)).relu().square()+(.12+opt.low-e).relu().square())
        tf=(8.9*(opt.under-b).relu().square()+.38*(opt.align-proj).relu().square())
        tf+=.023*(.693-proj).relu().square()
        edge=(te*(posewt*et)).sum()
        tri=(tf*(posewt*ft)).sum()
        if contact is not None:
            rr,iv,plane,margin=contact
            pts=q[rr[:,None],iv]
            proj=(pts*plane).sum(-1)
            residual=(proj[:,:2].amax(1)-proj[:,2:].amin(1)+margin).relu()
            tri=tri+opt.pressure*residual.square().sum()
        # Smooth the change on the intrinsic material graph, keeping
        # corrections inside the local region and beyond the contact ring.
        dx2=dx.square().sum(-1)
        lap=smooth(dx.transpose(0,1).reshape(p.n,-1)).view(p.n,-1,3).transpose(0,1)
        normal=dot(dx,N)
        pos=.00095*dx2+.0051*normal.square()+.021*(dx2-opt.limit**2).relu()
        pos+=.015*lap.square().sum(-1)
        sm=opt.scale*(pos*posewt).sum()
        par=opt.scale*(.012*params.square().sum()+.0025*(params[:,l]-params[:,r]).square().sum())
        if lock and cut:
            Y=params.flatten(1)
            par=par+(.001*lock*len(sel)/cut)*(Y*(guard@Y)).sum()
        if parts:return [round(x.item(),3)for x in [edge,tri,sm,par,dx2.max().sqrt(),normal.abs().max()]]
        return edge+tri+sm+par
    opti=torch.optim.LBFGS([params],lr=.87,max_iter=opt.iters,history_size=13,line_search_fn='strong_wolfe',tolerance_change=1.e-8)
    def closure():
        opti.zero_grad(set_to_none=True)
        loss=cost()
        loss.backward()
        return loss
    with torch.no_grad():print('before',cost(True),flush=True)
    opti.step(closure)
    with torch.no_grad():
        print('after',cost(True),flush=True)
        d=to_np((H@params.flatten(1)).view(params.shape)*scale)
        assert np.isfinite(d).all()
        return d
def solve(opt):
    torch.set_num_threads(4);set_num_threads(7)
    if opt.report:
        a,folder=ready(opt.who,opt.src),None
    else:
        a,folder=start(opt.who,opt.src,opt.dest)
    m,w,lib=bank(a,opt.cap)
    labels,film,coeff=motions(a,[opt.motion])
    cut=len(film)
    pairs=[(film,coeff),(m,w)]
    for extra in opt.include:
        mat,extra_w,_=bank(a,extra)
        pairs.append((mat,extra_w))
    M=np.concatenate([v[0] for v in pairs]);X=np.concatenate([v[1] for v in pairs])
    del pairs,m,w
    if opt.group in ['Waist','Pelvis']:
        M=a.canonical(M.astype(float),'Hips').astype('f')
    start_t=time.monotonic()
    for side in ([''] if opt.group in ('Pelvis','Waist') else opt.sides):
        for n in range(opt.rounds):
            p=Patch(a,opt.group,side)
            if opt.coupled and opt.group in ('Pelvis','Waist'):
                other=Patch(a,'Waist' if opt.group=='Pelvis' else 'Pelvis','')
                p.cols+=other.cols
                p.names+=other.names
                # Include the waistband and lower flank, keeping the
                # seam and crotch free to respond to both hip sockets.
                y=p.p[:,1]-a.hy*1000.
                if opt.group=='Pelvis':
                    p.mask=step((y+281.)/84.)*step((219.-y)/81.)
                else:
                    p.mask=step((y+55.)/74.)*step((a.hh*1000.-115.-p.p[:,1])/85.)
                p.mask*=(p.vertices>=a.offsets[1])&(p.vertices<a.offsets[4])
            elif opt.coupled:
                assert opt.group=='Shoulder'
                elbow=Patch(a,'Elbow',side)
                p.cols+=elbow.cols
                p.names+=elbow.names
                u=np.abs(p.p[:,0])
                p.mask=step((u-79.)/48.)*step((372.-u)/51.)*step((p.p[:,1]-a.hh*1000.+246.)/51.)
                p.mask*=(p.vertices>=a.offsets[1])&(p.vertices<a.offsets[4])
            if opt.distal:
                assert opt.group=='Elbow'
                # The elbow patch overlaps the axillary crease. Corrections
                # near the shoulder are owned by the shoulder response.
                p.mask*=step((np.abs(p.p[:,0])-opt.distal)/43.)
                if opt.cross:
                    for n in control_names(a,'Shoulder',side):
                        if n.startswith('Response') and n not in p.names:
                            p.names.append(n)
                            p.cols.append(a.names.index(n))
            rows,hot=probe(a,p,opt,M,X,cut)
            if opt.report or not len(rows):break
            restrict(p,hot,opt)
            Z=X[:,p.cols]
            sel=np.unique(np.r_[rows,diverse(Z[:cut],opt.anchor),diverse(Z,opt.free)])
            d=train(a,p,M,X,cut,sel,opt)
            torch.cuda.empty_cache()
            use=np.unique(np.r_[sel,diverse(Z,96)])
            dn=normal(a,p.ix,p.faces,M[use],X[use],Z[use],d,weights=np.where(use<cut,3.,1.))
            dn*=opt.shade
            path=folder/(opt.dest+f'-{n}-'+p.id+'.npz')
            np.savez(path,ix=p.ix,rawIndex=a.first[p.ix],names=p.names,p=d*.001,n=dn)
            apply_patch(a,path)
            print('elapsed',round(time.monotonic()-start_t,2),flush=True)
            torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src');p.add_argument('dest')
    p.add_argument('--who',choices=PAIR,default='mr-color')
    p.add_argument('--group',default='Shoulder')
    p.add_argument('--motion',default='stage120')
    p.add_argument('--coupled',action='store_true')
    p.add_argument('--report',action='store_true')
    p.add_argument('--distal',type=float,default=0.)
    p.add_argument('--cross',action='store_true')
    p.add_argument('--cap',default='pathTrialJ')
    p.add_argument('--include',nargs='+',default=[])
    p.add_argument('--sides',nargs='+',default=SIDES)
    for key,v in [('film',1.7),('shade',1.),('scale',1.),('high',1.89),('low',.344),('length',.68),('area',.421),('align',.39),('under',.146),('limit',1.21),('ridge',.0011)]:
        p.add_argument('--'+key,type=float,default=v)
    for key,v in [('rounds',1),('rings',3),('part',138),('anchor',17),('free',27),('iters',105)]:
        p.add_argument('--'+key,type=int,default=v)
    solve(p.parse_args())
