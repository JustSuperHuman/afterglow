"""Check the two anterior-lateral right hip contacts on Ms in figure177."""
from legAstraReachTerminalGuard import *


ACTOR='ms-color'
SAMPLES=np.array([60858,61705])


def hip_region(a,opt):
    src=np.load(W/'metrics'/'waistAstraDenseChart178-ms-color-library-new.npz')
    mask=np.isin(src['rows'],SAMPLES)
    iv=src['iv'][mask]
    rows=src['rows'][mask]
    assert len(iv)==26
    hot=np.unique(iv)
    points=a.p*1.e3
    width=cKDTree(points[hot]).query(points)[0]
    valid=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
    use=(width<opt.radius)&valid
    for _ in range(3):use[a.edges[use[a.edges].any(1)]]=True
    ids=np.flatnonzero(use)
    lut,f=graph(a,ids)
    keys=control_names(a,'Pelvis','')+control_names(a,'Waist','')
    keys=[key for key in keys if 'Air'not in key]+['ResponseRightHipAir']
    x,y,z=points[ids].T
    hy=a.hy*1.e3
    # Guard the whole central/medial support of the independent inseam layer.
    valid=smooth((-x-125.)/21.)*smooth((y-hy+10.)/14.)*smooth((z-79.)/23.)
    valid*=smooth((y*0.+opt.radius-width[ids]-8.)/15.)
    p=NS(ids=ids,bind=points[ids],lut=lut,f=f,raw=a.first[ids],leg='Right',sign=-1.,
         who=a.who,iv=lut[iv],rows=rows,layer=valid,keys=keys,cols=[a.names.index(k)for k in keys])
    p.area=norm1(np.cross(p.bind[f[:,1]]-p.bind[f[:,0]],p.bind[f[:,2]]-p.bind[f[:,0]]))
    p.edges=edge_set(f)
    p.length=norm1(p.bind[p.edges[:,0]]-p.bind[p.edges[:,1]])
    p.surface=Surface(p.bind,p.f)
    p.skin=Live(a,ids,normals=True)
    p.n=a.N[p.raw].astype('f')
    p.nm=a.morphs('NORMAL')[:,ids]
    p.combined=True
    print('region',len(ids),'controls',len(keys),'bounds',points[hot].min(0).round(1),points[hot].max(0).round(1),flush=True)
    return p


def inspect_pair(a,r,p,opt):
    rows=np.concatenate([j+np.arange(-6,7)for j in SAMPLES])
    m,c=motion(a,r,rows)
    s=posed(a,p,m,c)
    H,rr,iv=all_hits(p,s.q)
    print('local source hits',np.c_[rows,H][H>0].tolist(),'key list',p.keys,flush=True)
    p.s=s;p.samples=rows
    p.centers=[]
    p.axis=[]
    p.subsets=[]
    for j in SAMPLES:
        k=np.searchsorted(rows,j)
        hot=p.iv[p.rows==j]
        assert len(hot)==H[k]
        unique=np.unique(hot)
        curve=intersections(s.q[k,hot])
        d=curve-curve.mean(0)
        size=np.ptp(d@np.linalg.svd(d,full_matrices=False)[2].T,axis=0)
        u=p.bind[unique,1]
        level=.5*(u.min()+u.max())
        sets=[unique[u<level],unique[u>level]]
        assert len(sets[0]) and len(sets[1])
        centers=np.stack([p.bind[g].mean(0)for g in sets])
        g=norm(np.stack([s.n[k,ids].mean(0)for ids in sets]))
        axis=norm(g[0]-g[1])
        print('  row',j,'size',size.round(3),'direction',axis.round(3),'surface angle',angle(g[None]).round(2),
              'support',p.layer[unique].min().round(3),'center',centers.round(1).tolist(),flush=True)
        print('  active weights',[(key,round(float(w),3))for key,w in zip(p.keys,c[k,p.cols])if abs(w)>.1],flush=True)
        p.centers.append(centers);p.axis.append(axis);p.subsets.append(sets)
    p.centers=np.array(p.centers)
    p.axis=np.array(p.axis)
    return p


def build(p,j,opt):
    centers=p.centers[j]
    k=np.searchsorted(p.samples,SAMPLES[j])
    n=norm(p.s.n[k])
    M=p.s.R[k]
    x=p.s.q[k]
    axis=p.axis[j]
    v=np.zeros_like(x,dtype=float)
    for i in range(2):
        distance=norm1(p.bind-centers[i])
        sigma=opt.sigma
        w=np.exp(-.5*(distance/sigma)**2)*smooth((2.44-distance/sigma)/.92)*p.layer
        toward=axis*(-1. if i==0 else 1.)
        align=smooth((diag(-n,toward)-.32)/.6)*.31
        line=norm(toward[None]*(1.-align[:,None])-n*align[:,None])
        v+=line*w[:,None]*(opt.split if i==0 else 1.-opt.split)
    grid=np.arange(0.,3.21,.04)
    h,_,_=all_hits(p,(x+grid[:,None,None]*v).astype('f'))
    print('  path',int(SAMPLES[j]),'first 30',h[:30].tolist(),flush=True)
    assert np.min(h)==0
    hi=grid[np.flatnonzero(h==0)[0]]
    lo=hi-.04
    for _ in range(12):
        mid=.5*(hi+lo)
        if all_hits(p,(x+mid*v)[None].astype('f'))[0][0]:lo=mid
        else:hi=mid
    v*=hi+opt.margin
    v[norm1(v)<.0003]=0.
    geom=vertex_normals(x,p.f)
    goal=vertex_normals(x+v,p.f)
    desired=norm(n+goal-geom)*norm1(p.s.n[k])[:,None]
    delta=desired-p.s.n[k]
    raw=lambda t:np.linalg.solve(M,t[...,None])[...,0]
    u=raw(v);h=raw(delta)
    h[norm1(h)<.00012]=0.
    h[(p.bind[:,1]<906.)|(p.bind[:,0]>-126.)|(p.bind[:,2]<81.)]=0.
    print('  fit minimum mm',round(float(hi),5),'crest mm',round(float(norm1(v).max()),4),
        'maximum normal angle',round(float(angle(np.stack([n,norm(desired)],axis=1)).max()),4),
        'moved vertices',int(np.sum((norm1(u)>0.)|(norm1(h)>0.))),flush=True)
    return u,h


def controls(a,r,p,opt):
    g=np.concatenate([motion(a,r,slice(i,i+1350))[1][:,p.cols]for i in range(0,len(r.store),1350)]).astype(float)
    _,f,_=take_data(a,'staged34')
    f=f[:,p.cols].astype(float)
    anchor=g[np.r_[SAMPLES,61050]]
    near=np.min(abs(np.arange(len(g))[:,None]-SAMPLES),1)
    protected=np.array([5501,5502,5503,5504,5505,5506,26080,26081,26082,60752,61052,62521,62522,62523,62524,61024,61050])
    source=g[protected]
    cov=g.T@g/len(g)+opt.hold*f.T@f/len(f)+opt.ridge*np.eye(len(p.keys))+opt.protect*source.T@source/len(source)
    Q=cov.copy()
    for i in range(opt.robust+1):
        basis=np.linalg.solve(Q,anchor.T)
        d=basis@np.linalg.inv(anchor@basis)[:,:2]
        vals=g@d
        power=np.max(abs(vals),1)
        ids=np.argsort(-power*(near>8))[:65]
        Q=.42*Q+.58*(cov+opt.strength*g[ids].T@g[ids]/len(ids))
    assert np.max(abs(vals[SAMPLES]-np.eye(2)))<1.e-6
    assert np.max(abs(vals[61050]))<1.e-6
    print('  gate max',np.max(abs(vals),0),'outside 8',np.max(abs(vals[near>8]),0),'film',np.max(abs(f@d),0),
        'protected',np.max(abs(source@d),0),'coeff',np.max(abs(d),0),flush=True)
    print('  response percentiles',np.percentile(power,[50,95,99,99.9,100]).round(4),flush=True)
    return g,f,d


def summary(p,g,f,d,v,n):
    total=(g@d)
    active=(norm1(v).max(0)>0)|(norm1(n).max(0)>0)
    print('  active',int(active.sum()),'bounds',p.bind[active].min(0).round(1),p.bind[active].max(0).round(1),flush=True)
    ids=np.searchsorted(p.samples,SAMPLES)
    u=total[p.samples]
    x=p.s.q+np.einsum('bvij,bvj->bvi',p.s.R,np.einsum('bi,ivj->bvj',u,v))
    peak=norm1(x-p.s.q).max(1)
    H,rows,T=all_hits(p,x.astype('f'))
    print('  search local',np.c_[p.samples,H,peak][H>0].tolist(),'max mm',peak[ids].round(4),
           'film bound mm',np.max(abs(f@d),0)@norm1(v).max(1),flush=True)
    return active


def pilots(a,r,opt):
    p=inspect_pair(a,r,hip_region(a,opt),opt)
    v,n=map(np.stack,zip(*(build(p,j,opt)for j in range(len(SAMPLES)))))
    g,f,d=controls(a,r,p,opt)
    active=summary(p,g,f,d,v,n)
    out=path(opt.out,a.who)
    np.savez_compressed(out/'legAstraReachLateralTrial.npz',ix=p.ids[active],rawIndex=p.raw[active],
        keys=p.keys,cols=p.cols,v=v[:,active],n=n[:,active],d=d,g=g.astype('f'),f=f.astype('f'))


def lateral_options():
    t=arguments()
    t.add_argument('--sigma',type=float,default=14.)
    t.add_argument('--split',type=float,default=.29)
    t.add_argument('--margin',type=float,default=.075)
    t.add_argument('--hold',type=float,default=900.)
    t.add_argument('--ridge',type=float,default=.001)
    t.add_argument('--robust',type=int,default=10)
    t.add_argument('--strength',type=float,default=.022)
    t.add_argument('--protect',type=float,default=.5)
    t.set_defaults(base='figure177',bank='set178',radius=46.,out='Lateral1')
    return t


if __name__=='__main__':
    opt=lateral_options().parse_args()
    a=ready(ACTOR,opt.base)
    a.has_terminal_source=True
    r=Reader(a,opt.bank)
    pilots(a,r,opt)
