"""Isolated samples of the two small folded-leg contacts in set163."""
from legAstraReachFanPack import *
from legAstraReachView import intersections


CASES={'mr-color':('Right',61050,'Ankle'),'ms-color':('Left',61024,'Knee')}


def local_sample(a,r,opt):
    side,j,tag=CASES[a.who]
    z=np.load(W/'metrics'/f'{a.who}-raised152-set163-all163.npz')
    sel=z['rows']==j
    iv=z['iv'][sel]
    assert len(iv)==(24 if a.who=='mr-color'else 12)
    air0=np.load(W/'work'/'legAstraHipAir'/(a.who+'.npy'))[:,SIDES.index(side)]
    active=np.flatnonzero(air0>1.e-8)
    rows=np.union1d(active,np.arange(j-7,j+8))
    ix=np.searchsorted(rows,j)
    m,c=motion(a,r,rows)
    D=air(a,m)[:,SIDES.index(side)]
    assert np.max(abs(D-air0[rows]))<1.e-6
    picks=a.welded[np.unique(iv)]
    y=a.p[picks,1]*1.e3
    threshold=.5*(np.min(y)+np.max(y))
    lower=picks[y<=threshold]
    upper=picks[y>threshold]
    centers=np.array([np.mean(a.p[g],axis=0)for g in (lower,upper)])
    sign=1. if side=='Left'else -1.
    valid=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(a.p[:,0]*sign>0.)
    dist=cKDTree(a.p[picks]).query(a.p)[0]*1.e3
    outer=valid&(dist<opt.radius+30.)
    for k in range(3):outer[a.edges[outer[a.edges].any(1)]]=True
    ids=np.flatnonzero(outer)
    lut,f=graph(a,ids)
    q=Live(a,ids,normals=True)
    posed,R=q.pose(m,c,maps=True)
    posed*=1.e3
    normals=a.N[a.first[ids]].astype('f')+np.einsum('ij,jvk->ivk',c,a.morphs('NORMAL')[:,ids],optimize=True)
    n=np.einsum('bvij,bvj->bvi',R,normals)
    group=np.stack([norm(n[ix,lut[g]].mean(0))for g in (lower,upper)])
    axis=norm(group[0]-group[1])
    raw=lut[a.welded[iv]]
    curve=intersections(posed[ix,raw])
    xy=curve-curve.mean(0)
    size=np.ptp(xy@np.linalg.svd(xy,full_matrices=False)[2].T,axis=0)
    surf=Surface(a.p[ids]*1.e3,f)
    cross0=record(posed,surf.edges,surf.f,surf.nodes,800)[0]
    on=anchors(a,m,side)
    pt=posed[ix,raw]
    axis0,gap=separating(posed,raw,np.full(len(raw),ix))
    src=rows[cross0>0]
    extent=[(a.p[g].min(0)*1.e3).round(1).tolist()for g in (lower,upper)]
    print(a.who,tag,side,'source',j,'#cuts',len(iv),'bend',on['bend'][ix],
        'spans',np.round(np.percentile(z['span'][sel],[0,100]),2),'seam size',np.round(size,3),
        'local',list(zip(src.astype(int),cross0[cross0>0])),flush=True)
    print('  centers',np.round(centers*1.e3,2),'vertices',len(lower),len(upper),'degrees',
        round(float(angle(group[None,:,:])[0]),2),'max SAT',round(float(-gap.min()),4),
        'sets',len(ids),len(active),flush=True)
    print('  bounds',extent,'joint thigh',a.head(side+'UpLeg')*1.e3,'knee',a.head(side+'Leg')*1.e3,
        'ankle',a.head(side+'Foot')*1.e3,flush=True)
    keep=valid&(a.p[:,1]<a.hy+.09)
    viz=np.flatnonzero(keep)
    lookup,large=graph(a,viz)
    skin=Live(a,viz,normals=True)
    full,N=skin.pose(m[ix:ix+1],c[ix:ix+1])
    A=on['hip'][ix];B=on['knee'][ix];C=on['foot'][ix]
    up=norm(A-B)
    hinge=norm(np.cross(B-A,C-B))
    ortho=norm(np.cross(up,hinge))
    info=dict(leg=side,row=j,tag=tag,ids=ids,ix=ix,raw=a.first[ids],q=posed,R=R,n=n,
               rows=rows,D=D,bind=a.p[ids]*1.e3,f=f,centers=centers*1.e3,lower=lut[lower],upper=lut[upper],
               axis=axis,dist=dist[ids],iv=raw,curve=curve,base=cross0,
               screen=lookup[ids],faces=large,allQ=full[0]*1.e3,allN=N[0],
               hip=A,knee=B,ankle=C,up=up,hinge=hinge,ortho=ortho)
    return info


def read_case(who,opt):
    src=path(opt.cache,who)/'legAstraReachLocalData.npz'
    p=NS(**dict(np.load(src)))
    p.who=who
    p.idx=int(p.ix)
    p.surface=Surface(p.bind,p.f)
    p.use=np.flatnonzero(p.D>0.)
    p.flat=p.bind[p.f]
    p.area=norm1(np.cross(p.flat[:,1]-p.flat[:,0],p.flat[:,2]-p.flat[:,0]))
    p.edges=edge_set(p.f)
    p.length=norm1(p.bind[p.edges[:,0]]-p.bind[p.edges[:,1]])
    p.ridge,p.hingePairs=pairs(p.f)
    return p


def views(p,opt,variants):
    focus=p.curve.mean(0)
    center0=.45*p.knee+.275*p.hip+.275*p.ankle
    axis=norm(p.hinge-p.axis*(p.hinge@p.axis))
    mid=norm(np.cross(p.axis,axis))
    cams=[(center0,p.hinge+.19*p.ortho,p.up,750.),
          (focus,axis+.15*mid,p.up,233.),
          (focus,-axis+.18*mid,p.up,204.),
          (focus,-axis-.38*mid,p.up,91.)]
    panels=[]
    active=p.screen[np.unique(p.iv)]
    marks=np.isin(p.faces,active).any(1)
    for title,v,n in variants:
        X=p.allQ.copy();N=p.allN.copy()
        X[p.screen]+=v
        N[p.screen]=norm(p.n[p.idx]+n)
        images=[]
        for k,(mid,cam,up,width)in enumerate(cams):
            color=marks*.87 if k>0 and title=='Source'else np.zeros(len(marks),'f')
            images.append(render(X,N,p.faces,color,mid,cam,up,width,opt.size,aa=opt.aa))
        item=np.hstack(images)
        label(item,f'{p.who}  {p.row}  {title}')
        panels.append(item)
    out=path(opt.out,p.who)
    assert cv2.imwrite(str(out/'legAstraReachLocal.png'),np.vstack(panels))


def arguments():
    p=argparse.ArgumentParser()
    p.add_argument('--who',nargs='+',default=list(CASES))
    p.add_argument('--base',default='raised152')
    p.add_argument('--bank',default='set163')
    p.add_argument('--cache',default='Lower')
    p.add_argument('--out',default='Lower')
    p.add_argument('--radius',type=float,default=54.)
    p.add_argument('--size',type=int,default=342)
    p.add_argument('--aa',type=int,default=2)
    return p


if __name__=='__main__':
    opt=arguments().parse_args()
    for who in opt.who:
        a=ready(who,opt.base)
        r=Reader(a,opt.bank)
        data=local_sample(a,r,opt)
        out=path(opt.cache,who)/'legAstraReachLocalData.npz'
        np.savez(out,**data)
        p=read_case(who,opt)
        views(p,opt,[('Source',0.,0.)])
        del a,r,data,p
        gc.collect()
