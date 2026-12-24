"""Radial forearm plane in flexion, fitted to the existing rig.

Construct a target normal field by smoothing along the material coordinate
of the radius and across adjacent strips. Fit a continuous set of controls
against that field together with minimum edge length, signed projected
area and local bending limits. Units are millimetres throughout this solve.
"""
from critical import *
from light_direction import take_data
from section import project
from stance import live
from barrier import record
from smooth_light import solve as shade
from types import SimpleNamespace
from scipy.spatial import cKDTree
import argparse,time

def frame(a,p):
    s=1 if p.side=='Left' else -1
    raw=p.p-a.head(p.side+'ForeArm')[None]*1000.
    x,y,z=-raw[:,1],-s*raw[:,0],-raw[:,2]
    return np.degrees(np.arctan2(x+2.,-z)),y

def select(a,p,o):
    phi,s=frame(a,p)
    mask=step((o.medial+10.-phi)/36.)*step((phi+103.)/54.)*step((144.-abs(s+6.))/58.)
    p.mask*=mask
    reduce_patch(p,p.mask>.00001)
    phi,s=frame(a,p)
    dist=step((o.medial-phi)/32.)*step((phi+91.)/44.)*step((126.-abs(s+11.))/67.)
    front=step((o.medial+5.-phi)/34.)*step((phi+63.)/47.)*step((140.-abs(s+7.))/81.)
    roll=np.cos(np.radians(phi))
    rise=np.sin(np.radians(phi))
    raw=np.c_[rise*57.3/o.width,roll*57.3/o.width,s/o.span]
    tr=cKDTree(raw)
    d=tr.sparse_distance_matrix(tr,2.78,output_type='coo_matrix')
    m=sparse.csr_matrix((np.exp(-.5*d.data**2),(d.row,d.col)),shape=d.shape)
    # Density normalization avoids pulling a tattoo into denser topology.
    m=m@sparse.diags(1./m.sum(1).A1)
    op=sparse.diags(1./m.sum(1).A1)@m
    return phi,s,dist,front,op

def normals(q,i,j,k):
    return torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])

def neighbours(f):
    pairs=[];edges={}
    for i,(a,b) in enumerate(zip(f.ravel(),np.roll(f,-1,axis=1).ravel())):
        if (b,a) in edges:pairs.append((i//3,edges[b,a]))
        edges[a,b]=i//3
    return indices(np.asarray(pairs)).T

def solve(a,p,m,x,cut,o):
    clock=time.monotonic()
    phi,s,dist,front,op=select(a,p,o)
    F=x[:,p.cols]
    origins,T,bend=project(a,p,m)
    diversity=np.c_[F,bend[:,None]*.009]
    index=np.unique(np.r_[np.arange(0,cut,60),diverse(diversity[:cut],o.film),
                      cut+diverse(diversity[cut:],o.motions)])
    if o.observe:
        # Add adversarial poses from an earlier verification pass. Preserve
        # the original sample weights for the rest and return to neutral.
        d=np.load(W/'metrics'/f'{a.who}-{o.observe}-{p.id}-{o.cap}-art.npz')
        v=d['hits'];high=(v[:,[0,1,2,3,5,6]]>0.).any(1)
        ranking=(np.minimum(.39-v[:,8],.35).clip(min=0.)+.12*(v[:,7]-1.92).clip(min=0.)
                 +.25*(.6-v[:,9]).clip(min=0.)+.1*high)
        rows=d['rows'][np.argsort(-ranking)[:o.extra]]
        index=np.unique(np.r_[index,rows])
    count=len(index)
    print(p.id,DEFAULT_DEVICE,'samples',count,'vertices',p.n,'controls',len(p.cols),flush=True)
    skin=Skin(a,p.ix)
    q=[];R=[]
    for off in range(0,count,24):
        ids=index[off:off+24]
        q.append(skin.evaluate(m[ids],x[ids],False)[0]*1000.)
        R.append(maps(a,m[ids],p.ix))
    local=tensor(T[index])
    V=(torch.cat(q)-tensor(origins[index,None]))@local
    L=local.transpose(1,2)[:,None]@torch.cat(R)
    l,r,i,j,k,length,area,live,active=region_values(p)
    c1,c2=neighbours(p.faces)
    edge=(live>.0001)*soft((length-.56)/.858)
    face=(active>.0001)*soft((area-.83)/1.51)
    base=normals(V,i,j,k)
    ref=unit(base)
    normal=torch.zeros_like(V)
    for arr in [i,j,k]:normal.index_add_(1,arr,base)
    field=to_np(unit(normal)).transpose(1,0,2).reshape(p.n,-1)
    z=tensor((op@field).reshape(p.n,count,3).transpose(1,0,2))
    z[:,:,1]*=o.height
    z=unit(z)
    target=unit(z[:,i]+z[:,j]+z[:,k])
    # Pressure creases around the inner elbow retain their original normals.
    w=tensor(dist[p.faces].mean(1))
    take=soft((dot(ref,target)+.65)/.75)
    curve=(w*face).sqrt()
    scope=(curve[c1]*curve[c2])[None]
    u=bend[index,None]
    b=step((u-o.angle)/o.range)*(1.-o.relax*step((u-124.)/25.))
    motivation=tensor(b)
    shape=np.exp(-((s+3.)/54.)**2)
    aim=np.c_[-p.mask*(1.25+3.2*shape)-front*shape*3.1,
              np.tanh((s+8.)/37.)*p.mask*2.,
              -p.mask*.74*shape-front*(1.85+6.4*shape)]
    guide=tensor(aim)[None]*o.volume*motivation[...,None]
    sel=tensor(F[index]);allF=tensor(F)
    cov=.67*(sel.T@sel)/count+.33*(allF.T@allF)/len(allF)
    val,vec=torch.linalg.eigh(cov)
    H=vec@torch.diag(torch.rsqrt(val.clamp_min(0.)+o.ridge))
    G=sel@H
    weight=tensor(np.where(index<cut,o.favour,1.))[:,None]
    fund=torch.nn.Parameter(torch.zeros((len(H),p.n,3),device=V.device))
    mask=tensor(p.mask)[None,:,None]
    def cost(show=False):
        d=mul3(L,(G@fund.flatten(1)).view(count,p.n,3)*mask)
        y=V+d
        f=normals(y,i,j,k)
        mag=f.norm(dim=-1).clamp_min(.0001)
        n=f/mag[...,None]
        c=dot(n,target)
        h=dot(n,ref)
        pr=dot(f,ref)/area
        size=mag/area
        ratio=(y[:,l]-y[:,r]).norm(dim=-1)/length
        smooth=(w*face*take*(1.-c)).sum(1,keepdim=True)
        transition=scope*(1.-dot(n[:,c1],n[:,c2]))
        orient=(weight*motivation.square()*(smooth+o.cohesion*transition.sum(1,keepdim=True))).sum()*o.shape
        short=(o.low-ratio).relu().square()
        long=(ratio-o.high).relu().square()
        edist=(weight*edge*(44.*short+24.*long)).sum()
        loss=(35.*(.196-size).relu().square()+2.36*(o.align-h).relu().square()
                   +12.*(.093-pr).relu().square())
        bound=(weight*face*loss).sum()
        pose=((d-guide).square().sum(-1)+.09*d.square().sum(-1))
        rough=(d[:,l]-d[:,r]).square().sum(-1)
        mat=(o.pose*(pose*weight).sum()+o.smooth*(rough*weight).sum()
            +.00046*len(index)*fund.square().sum())
        if show:
            print('loss surface, edges, areas, material, mm, min cos, min length, max length',
                np.round([v.item()for v in [orient,edist,bound,mat,d.norm(dim=-1).max(),
                  h[:,face>.99].min(),ratio[:,edge>.99].min(),ratio[:,edge>.99].max()]],4),flush=True)
        return orient+edist+bound+mat

    opt=torch.optim.LBFGS([fund],lr=.88,max_iter=o.iters,history_size=17,
                          tolerance_change=1.e-7,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(set_to_none=True)
        value=cost()
        value.backward()
        return value
    with torch.no_grad():cost(True)
    opt.step(closure)
    with torch.no_grad():
        cost(True)
        dp=to_np((H@fund.flatten(1)).view(fund.shape)*mask)
    assert np.isfinite(dp).all()
    print('shape complete',p.id,round(time.monotonic()-clock,1),flush=True)
    return dp,index

def run(o):
    a,folder=start(o.who,o.src,o.dest)
    m,w,l=take_data(a,o.cap)
    M0,W0,rows=live(o.bank,a.who)
    M=a.canonical(np.concatenate([m.astype(float),M0]),'Hips').astype('f')
    X=np.concatenate([w,complete_weights(a,M0,W0)])
    cut=len(m)
    for side in o.sides:
        p=Patch(a,'Elbow',side)
        dp,ids=solve(a,p,M,X,cut,o)
        torch.cuda.empty_cache()
        F=X[:,p.cols]
        sel=np.unique(np.r_[ids,diverse(F[:cut],45),cut+diverse(F[cut:],107)])
        dn=normal(a,p.ix,p.faces,M[sel],X[sel],F[sel],dp,weights=np.where(sel<cut,3.,1.))
        dn*=o.shade
        keep=(np.abs(dp).max((0,2))>.00016)|(np.abs(dn).max((0,2))>.00009)
        file=folder/(o.dest+'-'+p.id+'.npz')
        assert not file.exists()
        np.savez_compressed(file,ix=p.ix[keep],rawIndex=p.vertices[keep],
             names=p.names,p=dp[:,keep]*.001,n=dn[:,keep])
        apply_patch(a,file)
        print(p.id,int(keep.sum()),'affected',flush=True)
        torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src');p.add_argument('dest')
    p.add_argument('--cap',default='staged34');p.add_argument('--bank',default='set67')
    p.add_argument('--observe')
    p.add_argument('--extra',type=int,default=64)
    p.add_argument('--who',choices=PAIR,default='mr-color')
    p.add_argument('--sides',nargs='+',default=SIDES)
    for k,v in dict(medial=22.,width=15.,span=41.,height=.61,film=28,motions=48,iters=126,
               angle=50.,range=52.,relax=.59,volume=.87,ridge=.0011,favour=2.9,shape=.46,
               cohesion=.91,low=.405,high=1.79,align=.25,pose=.0017,smooth=.0036,shade=1.).items():
        p.add_argument('--'+k,type=type(v),default=v)
    o=p.parse_args()
    torch.set_num_threads(4);set_num_threads(4)
    with threadpool_limits(limits=1,user_api='blas'):run(o)
