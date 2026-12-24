"""Isolated optional directional corrections, inactive on sagittal hinges and all exercise takes."""
from legAstraReachObliqueFit import *


def steer(x,opt):
    fold,down,pelvis,thigh,calf=x.T
    response=smooth((fold-.884)/.043)*smooth((down-.41)/.54)
    lateral=(pelvis+opt.upper*thigh-opt.distalroll*calf)/opt.width
    return response[:,None]*smooth(np.column_stack([lateral,-lateral]))


def design_pair(p,opt):
    source=np.load(path(opt.estimate,p.who)/('legAstraReach'+p.leg+'Ideal.npz'))
    V=source['p'].astype(float);N=source['n'].astype(float)
    feature=steer(p.features,opt)
    W=np.linalg.solve(feature.T@feature+np.eye(2)*.004,feature.T)
    v=np.einsum('ab,bik->aik',W,V,optimize=True)
    h=np.einsum('ab,bik->aik',W,N,optimize=True)
    if opt.elevate:
        edges=p.edges
        n=len(p.ids)
        E=sparse.coo_matrix((np.ones(len(edges)),tuple(edges.T)),shape=(n,n)).tocsr()
        E+=E.T.tocsr()
        S=sparse.diags(1./np.maximum(np.asarray(E.sum(1)).ravel(),1.))@E
        for j in range(2):
            ratio=feature[:,j]
            ids=np.flatnonzero(ratio>.21)
            k=ratio[ids]
            bound=np.maximum(0.,diag(V[ids],norm(v[j])[None]))
            test=(bound/(.14+.86*k[:,None]))**6*k[:,None]
            need=(test.sum(0)/k.sum())**(1./6)
            uplift=np.clip((need-norm1(v[j]))/(norm1(v[j])+.78),0.,.54)
            for _ in range(7):uplift=.42*uplift+.58*(S@uplift)
            v[j]*=1.+opt.elevate*uplift[:,None]
            h[j]*=1.+opt.elevate*uplift[:,None]
    v*=opt.power;h*=opt.power
    return v,h


def moved(p,v,h,k):
    def D(x):
        u=np.einsum('bi,ivj->bvj',k,x,optimize=True)
        return np.einsum('bvij,bvj->bvi',p.R,u)
    return (p.q+D(v)).astype('f'),p.n+D(h)


def summarize(p,v,h,opt):
    X=steer(p.features,opt)
    q,n=moved(p,v,h,X)
    H,row,iv=all_hits(p,q)
    y=p.y[iv]
    ankle=np.bincount(row[(y.min(1)<-230.)&(y.max(1)>200.)],minlength=len(q))
    geometry,e,f=check_surface(p,abs(v).max(0),abs(h).max(0))
    z0,_=geometry(p.q,norm(p.n));z1,_=geometry(q,norm(n))
    add=[int(np.sum(~x&y))for x,y in zip(z0,z1)]
    positions=norm1(q-p.q)
    lower=positions[:,p.y<-310.].max(1)
    rotation=angle(np.stack([norm(n),norm(p.n)],2))
    areas=[]
    for j in range(len(q)):
        z=depth(p,q[j]-p.B[j],p.F[j],gap=1.25,box=(-150.,35.,150.,542.))
        areas.append((float(z.gap.min()),float(np.maximum(0.,-z.gap).sum()*.001*1.25**2)))
    areas=np.array(areas)
    original=p.near+p.far
    print(p.who,p.leg,'hits',int(original.sum()),'to',int(H.sum()),'ankle',int(p.far.sum()),int(ankle.sum()),
         'faces',int(np.sum(H>0)),'new',int(np.sum((original==0)&(H>0))),'extra',add,
         'peak',np.round([positions.max(),lower.max(),rotation.max()],2).tolist(),
         'gap,ml',np.round([p.gap[:,[0,4]].min(),areas[:,0].min(),p.gap[:,[3,7]].sum(),areas[:,1].sum()],2).tolist(),flush=True)
    print('  worst',p.conditions[np.argmin(areas[:,0])].tolist(),'residual at triplets',np.round(areas[:,1].reshape(3,3,3).sum(1),1).tolist(),flush=True)
    if opt.pics:picture(p,q,n,areas,opt)
    out=path(opt.out,p.who)
    name='legAstraReach'+p.leg+'Tilt'
    np.savez_compressed(out/(name+'.npz'),p=v.astype('f'),n=h.astype('f'),rawIndex=p.raw,trial=H,ankle=ankle,initial=original,areas=areas,added=np.array(add))


def picture(p,q,n,areas,opt):
    panels=[]
    for j in np.unique([0,6,20,26,np.argmin(areas[:,0])]):
        B,F=p.B[j],p.F[j];view=F[0]*p.sign
        for title,X,N in [('Pressure',p.q[j],p.n[j]),('Directional',q[j],n[j])]:
            h,_,iv=all_hits(p,X[None])
            marks=np.isin(p.f,np.unique(iv)).any(1)
            panels0=[]
            for camera,offset,width,color in [(view,280.,717.,0.),(view,331.,378.,0.),
                (view+.67*F[2],377.,348.,0.),(view+.21*F[2],317.,390.,.84)]:
                img=render(X,norm(N),p.f,marks*color,B+F[1]*offset,camera,F[1],width,opt.size,aa=opt.aa)
                panels0.append(img)
            pane=np.hstack(panels0)
            label(pane,f'{title}    {p.conditions[j,:4].astype(int).tolist()}   {h[0]}')
            panels.append(pane)
    assert cv2.imwrite(str(path(opt.out,p.who)/('legAstraReach'+p.leg+'Tilt.png')),np.vstack(panels))


def blend_options():
    t=options_fit()
    t.add_argument('--upper',type=float,default=0.)
    t.add_argument('--distalroll',type=float,default=.18)
    t.add_argument('--width',type=float,default=.465)
    t.add_argument('--elevate',type=float,default=.8)
    t.set_defaults(estimate='Oblique1',out='Oblique2',power=1.08,size=206)
    return t


if __name__=='__main__':
    opt=blend_options().parse_args()
    for who in opt.who:
        for side in opt.side:
            p=oblique_cache(who,side,opt)
            v,h=design_pair(p,opt)
            summarize(p,v,h,opt)
