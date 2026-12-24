"""Compare optional directional load responses at the same preserved joint paths."""
from legAstraReachOblique import *


def oblique_cache(who,side,opt):
    p=NS(**dict(np.load(path(opt.cache,who)/('legAstraReachOblique'+side+'.npz'))))
    p.sign=1 if side=='Left'else -1
    p.who=who;p.leg=side
    p.raw=p.rawIndex
    p.y=p.bind[:,1]-p.knee[1]
    p.upper=p.f[(p.y[p.f]>34).all(1)]
    p.lower=p.f[(p.y[p.f]<-34).all(1)]
    p.orientation=np.sign(p.y)
    p.back=p.hip[2]-p.bind[:,2]
    p.midline=smooth((p.sign*p.bind[:,0]-13.)/28.)
    p.upper_stop=smooth((p.hip[1]+113.-p.bind[:,1])/45.)
    p.side_guard=smooth((220.-p.sign*p.bind[:,0])/32.)
    p.surface=Surface(p.bind,p.f)
    p.edges=edge_set(p.f)
    f=p.bind[p.f]
    p.area=norm1(np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0]))
    p.length=norm1(p.bind[p.edges[:,1]]-p.bind[p.edges[:,0]])
    return p


def loads(p,j,opt):
    p.axes=p.F[j]
    p.x=(p.q[j]-p.B[j])@p.axes.T
    p.nx=norm(p.n[j])@p.axes.T
    p.dx=2.
    p.span=depth(p,p.q[j]-p.B[j],p.axes,p.dx,(-180.,5.,180.,620.))
    p.uv=np.stack([p.x[:,0]-p.span.X[0,0],p.x[:,1]-p.span.Y[0,0]])/p.dx
    proximal=membrane(p,20.,245.,.55,3.9,6)
    outside=membrane(p,244.,545.,.65,4.7,8)
    share=np.minimum(.25,1.78/max(outside.max(),.5))
    ratio=np.where(p.y>0.,1.-share,-share)
    mask=smooth((abs(p.y)-21.)/28.)*p.midline*p.side_guard*p.upper_stop
    mask*=smooth((p.back+5.)/np.where(p.y>0.,23.,17.))
    d=(p.orientation*.5*proximal+ratio*outside)*mask
    center=np.stack([d*0.,d*0.,d],1)
    # Redistribute soft tissue. Never deliberately shape the bony ankle
    # past the same surface limits used in the primary flexion treatment.
    rim,volume=recovery(p,center,opt)
    shift=(center+rim)@p.axes
    z=p.q[j]
    g0=vertex_normals(z,p.f);g1=vertex_normals(z+shift,p.f)
    axis=np.cross(g0,g1)
    first=np.cross(axis,p.n[j])
    dn=first+np.cross(axis,first)/np.maximum(1.+diag(g0,g1),.02)[:,None]
    def back(v):
        return np.linalg.solve(p.R[j],v[:,:,None])[:,:,0]
    return back(shift),back(dn)


def tilt(X,parts):
    radius,down,a,b,c=X.T
    blend=smooth((radius-.884)/.043)*smooth((down-.41)/.54)
    directions=dict(hip=a/.345,pole=b/.18,heel=c/.275,turn=(b-c)/.205,
        mass=np.sqrt((a/.38)**2+(b/.34)**2+(c/.45)**2),
        joint=np.sqrt((b/.25)**2+(c/.35)**2),
        lateral=(a+b)/.43,
        inner=(a+.75*c)/.41,
        lower=(b+c)/.4)
    cols=[]
    for k in parts.split('+'):
        u=directions[k]
        for sign in ([1.]if k in ('mass','joint')else [1.,-1.]):
            t=np.maximum(sign*u,0.)
            # Linear response with a small quadratic lead in to smooth
            # the join between inward and outward loading.
            y=np.where(t<.16,t*t/.32,t-.08)
            cols.append(blend*np.minimum(y,1.06))
    return np.stack(cols,1)


def estimate(p,V,H,opt):
    patterns=['mass','hip','pole','heel','turn','lateral','inner','lower','hip+joint',
       'hip+pole','hip+heel','hip+turn','hip+lower','hip+pole+heel']
    g=V.reshape(len(V),-1)
    gram=g@g.T
    total=np.trace(gram)
    records=[];basis={}
    for name in patterns:
        X=tilt(p.features,name)
        B=np.linalg.solve(X.T@X+np.eye(X.shape[1])*.024,X.T)
        W=X@B
        e=np.eye(len(V))-W
        energy=np.trace(e@gram@e.T)/max(total,1.e-9)
        records.append((name,float(energy)))
        basis[name]=W
    print('   unexplained fraction',[(x,round(y,3))for x,y in records],flush=True)
    return records,basis


def trial(p,V,H,name,W,opt):
    delta=lambda z:np.einsum('bvij,bvj->bvi',p.R,np.einsum('ij,jvd->ivd',W,z,optimize=True))*opt.power
    dv=delta(V);dn=delta(H)
    q=(p.q+dv).astype('f')
    n=norm(p.n+dn)
    hits,row,iv=all_hits(p,q)
    y=p.y[iv]
    far=(y.min(1)<-230.)&(y.max(1)>200.)
    ankle=np.bincount(row[far],minlength=len(q))
    metric=diagnostics(p,abs(dv).max(0),abs(dn).max(0))
    old=metric(p.q,norm(p.n))
    new=metric(q,n)
    active=p.f[(np.max(norm1(dv),0)[p.f]>.01).any(1)]
    adds=np.maximum(0,new-old).sum(0)
    volume=[]
    if name in opt.volume:
        for j in range(len(q)):
            a=depth(p,q[j]-p.B[j],p.F[j],gap=1.5,box=(-150.,35.,150.,542.))
            volume.append((a.gap.min(),float(np.maximum(0,-a.gap).sum()*.00225)))
    motion=norm1(dv).max(1)
    lower=norm1(dv[:,p.y<-247.]).max(1)
    normal=angle(np.stack([n,norm(p.n)],2)).max(1)
    print('  ',name,'hits',int(hits.sum()),'far',int(ankle.sum()),'poses',int(np.sum(hits>0)),
             'new cases',int(np.sum(((p.near+p.far)==0)&(hits>0))),'net flags added',adds,
             'peak',np.round([motion.max(),lower.max(),normal.max()],2).tolist(),
             'min,ml',np.round([np.min(np.array(volume)[:,0]),np.sum(np.array(volume)[:,1])],1).tolist()if volume else None,flush=True)
    return dict(hits=hits.tolist(),ankle=ankle.tolist(),motion=motion.tolist(),lower=lower.tolist(),turn=normal.tolist(),
        extra=adds.tolist(),residual=volume)


def fit_maps(p,opt):
    out=path(opt.out,p.who)
    print(p.who,p.leg,'initial hits',int((p.near+p.far).sum()),'far',int(p.far.sum()),
         'minimum gap',float(p.gap[:,[0,4]].min()),'ml',np.round(float(p.gap[:,[3,7]].sum()),1),flush=True)
    if opt.estimate:
        z=np.load(path(opt.estimate,p.who)/('legAstraReach'+p.leg+'Ideal.npz'))
        V,H=z['p'],z['n']
    else:
        V,H=map(np.stack,zip(*(loads(p,j,opt)for j in range(len(p.q)))))
        np.savez_compressed(out/('legAstraReach'+p.leg+'Ideal.npz'),p=V.astype('f'),n=H.astype('f'))
    scores,W=estimate(p,V,H,opt)
    W['ideal']=np.eye(len(V))
    report=dict(errors=dict(scores))
    for name in opt.fit:
        report[name]=trial(p,V,H,name,W[name],opt)
    (out/('legAstraReach'+p.leg+'Fit.json')).write_text(json.dumps(report,indent=2,default=float))


def options_fit():
    t=oblique_options()
    t.add_argument('--estimate')
    t.add_argument('--fit',nargs='+',default=['ideal','mass','hip','hip+heel'])
    t.add_argument('--volume',nargs='+',default=['ideal','hip+heel'])
    t.add_argument('--power',type=float,default=1.)
    t.set_defaults(out='Oblique1',cache='Oblique',restore=.70)
    return t


if __name__=='__main__':
    opt=options_fit().parse_args()
    for who in opt.who:
        for side in opt.side:fit_maps(oblique_cache(who,side,opt),opt)
