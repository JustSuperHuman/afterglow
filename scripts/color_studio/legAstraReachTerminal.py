"""Measure sagittal soft-tissue clearances in a deeply folded leg.

Projection along a local plane half way between thigh and tibia gives a
conservative overlap estimate. Direct triangle/edge scans establish contact.
"""
from legAstraReachFold import *
from numba import njit


def legmask(a,side):
    sign=1. if side=='Left'else -1.
    use=(a.p[:,1]<a.hy+.137)&(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(sign*a.p[:,0]>-.008)
    use&=abs(a.p[:,0])<.255
    ids=np.flatnonzero(use)
    lut,f=graph(a,ids)
    x=a.p[ids]*1.e3
    p=NS(ids=ids,lut=lut,bind=x,f=f,raw=a.first[ids],who=a.who,leg=side,sign=sign)
    p.surface=Surface(x,f)
    p.skin=Live(a,ids,normals=True)
    p.knee=a.head(side+'Leg')*1.e3
    p.hip=a.head(side+'UpLeg')*1.e3
    p.foot=a.head(side+'Foot')*1.e3
    p.y=x[:,1]-p.knee[1]
    p.upper=f[(p.y[f]>34).all(1)]
    p.lower=f[(p.y[f]<-34).all(1)]
    p.flat=p.bind[p.f]
    p.area=norm1(np.cross(p.flat[:,1]-p.flat[:,0],p.flat[:,2]-p.flat[:,0]))
    p.edges=edge_set(p.f)
    p.length=norm1(p.bind[p.edges[:,0]]-p.bind[p.edges[:,1]])
    p.ridge,p.hingePairs=pairs(p.f)
    p.n=a.N[p.raw].astype('f')
    p.nm=a.morphs('NORMAL')[:,p.ids]
    p.extra=[]
    p.combined=bool(getattr(a,'has_terminal_source',False))
    if p.combined:return p
    for part in list(path('LowerPayload',a.who).glob('*Soft.npz'))+list((W/'legAstraReachFanPayload'/a.who).glob('*HipAir.npz')):
        d=dict(np.load(part));v=lut[a.welded[d['rawIndex']]]
        keep=v>=0
        if keep.any():
            assert np.array_equal(a.first[d['ix']],d['rawIndex'])
            p.extra.append((d['names'][0],v[keep],d['p'][0,keep],d['n'][0,keep]))
    return p


def posed(a,p,m,c):
    q,R=p.skin.pose(m,c,maps=True)
    n=p.n+np.einsum('ij,jvk->ivk',c,p.nm,optimize=True)
    if not p.combined:
        dp,dn=coat(a,p,c,'waistAstraDenseFold28')
        for name,where,pos,normal in p.extra:
            wt=c[:,a.names.index(name)] if name in a.names else air(a,m)[:,int('Right'in name)]
            dp[:,where]+=wt[:,None,None]*pos
            dn[:,where]+=wt[:,None,None]*normal
        q+=np.einsum('bvij,bvj->bvi',R,dp)
        n+=dn
    n=np.einsum('bvij,bvj->bvi',R,n)
    data=anchors(a,m,p.leg)
    A,B,C=[data[z]for z in ['hip','knee','foot']]
    up,low=norm(A-B),norm(C-B)
    Y=norm(up+low)
    Z=norm(up-low)
    X=norm(np.cross(Y,Z))
    frame=np.stack([X,Y,Z],1)
    return NS(q=q*1.e3,n=n,R=R,F=frame,root=B,theta=data['bend'],m=m,c=c)


def all_hits(p,q):
    S=p.surface
    hits,T=record(q,S.edges,S.f,S.nodes,4200)
    assert hits.max()<4200
    row,idx=np.where(np.arange(T.shape[1])[None,:]<hits[:,None])
    e,f=T[row,idx].T
    u=np.c_[S.edges[e],S.f[f]]
    return hits,row,u


@njit(cache=False)
def draw(img,x,f,dx,l,b,sign):
    w,h=img.shape
    for i,j,k in f:
        a,y=x[i,0],x[i,1]
        u,v=x[j,0]-a,x[j,1]-y
        r,s=x[k,0]-a,x[k,1]-y
        det=u*s-v*r
        if abs(det)<1.e-7:continue
        for px in range(max(0,int(np.ceil((a+min(0.,u,r)-l)/dx))),min(w,1+int(np.floor((a+max(0.,u,r)-l)/dx)))):
            aa=l+px*dx-a
            for py in range(max(0,int(np.ceil((y+min(0.,v,s)-b)/dx))),min(h,1+int(np.floor((y+max(0.,v,s)-b)/dx)))):
                yy=b+py*dx-y
                t=(aa*s-yy*r)/det
                z=(yy*u-aa*v)/det
                if t>=-1.e-7 and z>=-1.e-7 and t+z<1.0000001:
                    q=x[i,2]+t*(x[j,2]-x[i,2])+z*(x[k,2]-x[i,2])
                    if q*sign>img[px,py]*sign:img[px,py]=q


def depth(p,x,F,gap=1.,box=(-148.,64.,148.,550.)):
    l,b,r,t=box
    shape=(int((r-l)/gap)+1,int((t-b)/gap)+1)
    hi=np.full(shape,2000.)
    lo=np.full(shape,-2000.)
    x=x@F.T
    draw(hi,x,p.upper,gap,l,b,-1.)
    draw(lo,x,p.lower,gap,l,b,1.)
    return NS(hi=hi,lo=lo,gap=hi-lo,X=l+gap*np.arange(shape[0])[:,None],Y=b+gap*np.arange(shape[1])[None,:])


def metric(a,p,r,opt):
    angles=np.arange(125.,159.,1.)
    ma=helper_rotations(a,hinges(a,angles,'Knee'),a.profile)
    wa=np.stack([a.weights(x)for x in ma])
    names=['Bend'+p.leg+'Knee'+str(x)for x in (155,158)]
    cols=[r.num+r.spec['shapes'].index(n)for n in names]
    w=r.store[:,cols].astype(float)
    bend=135.+20.*w.sum(1)+3.*w[:,1]
    ids=np.argsort(-bend)[:5]
    md,wd=motion(a,r,ids)
    m=np.concatenate([ma,md]);c=np.concatenate([wa,wd])
    film=take_data(a,'staged34')[1][:,[a.names.index(n)for n in names]]
    print(a.who,p.leg,len(p.ids),'film',np.max(film,0),'dense',np.sum(w>0.,axis=0),np.c_[ids,bend[ids]].round(2),flush=True)
    state=posed(a,p,m,c)
    H,row,iv=all_hits(p,state.q)
    records=[];panels=[]
    N=len(angles)
    for k,(q,n,B,F,theta) in enumerate(zip(state.q,state.n,state.root,state.F,state.theta)):
        label0=f'{theta:.1f} deg'if k<N else f'{int(ids[k-N])} {theta:.1f} deg'
        v=iv[row==k]
        clip=p.y[v]
        lower=clip.min(1);upper=clip.max(1)
        contact=(lower<-20)&(upper>20)
        probe=depth(p,q-B,F)
        gap=probe.gap
        over=gap<0.
        volume=float(-gap[over].sum()*.001)
        one=np.unravel_index(gap.argmin(),gap.shape)
        where=(probe.X[one[0],0],probe.Y[0,one[1]])
        if contact.any():
            bounds=[lower[contact].min(),lower[contact].max(),upper[contact].min(),upper[contact].max()]
        else:bounds=[0.]*4
        item=dict(angle=float(theta),label=label0,contact=int(contact.sum()),all=int(H[k]),
            projectedGap=float(gap.min()),maxPoint=list(where),volume=volume,bounds=np.round(bounds,3).tolist())
        records.append(item)
        if k>=N or H[k] or k%5==0:
            print(' ',label0,'hits',contact.sum(),H[k],'minimum',round(gap.min(),2),'at',np.round(where,1),
              'ml',round(volume,2),'distance from knee',np.round(bounds,1),flush=True)
        if k<N and angles[k]not in (145.,150.,155.,158.):continue
        if k>N:continue
        center=B+F[1]*306.
        mark=np.isin(p.f,np.unique(v[contact])).any(1)
        cam=F[0]*p.sign
        tiles=[]
        for face,point,width,sh in [(cam,center,722.,0.),(cam,center+F[1]*78.,375.,.92),
                      (-cam,center+F[1]*78.,375.,.87),(.8*cam+.60*F[2],center+F[1]*78.,375.,0.)]:
            pic=render(q,norm(n),p.f,mark*sh,point,face,F[1],width,opt.size,aa=opt.aa)
            tiles.append(pic)
        line=np.hstack(tiles)
        label(line,f'{p.leg}  {label0}  |   crossings {int(contact.sum())},  gap {gap.min():.1f} mm')
        panels.append(line)
    out=path(opt.out,a.who)
    (out/f'legAstraReachSagittal{p.leg}.json').write_text(json.dumps(records,indent=2))
    assert cv2.imwrite(str(out/f'legAstraReachSagittal{p.leg}.png'),np.vstack(panels))


if __name__=='__main__':
    t=arguments()
    t.add_argument('--side',nargs='+',default=['Right','Left'])
    t.set_defaults(out='Terminal',size=248,aa=2,bank='set167')
    opt=t.parse_args()
    for who in opt.who:
        a=ready(who,opt.base)
        r=Reader(a,opt.bank)
        for side in opt.side:metric(a,legmask(a,side),r,opt)
        del a,r
        gc.collect()
