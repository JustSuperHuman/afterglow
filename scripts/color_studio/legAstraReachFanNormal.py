"""Measure the actual transformed normal field and protect it through the correction."""
from legAstraReachFanQP import *
from legAstraReachAir import air


def exact(a,r,p,opt):
    if opt.normalcache:
        return np.load(path(opt.normalcache,p.who)/f'legAstraReachFan{p.side}Normals.npy')
    ids=p.use
    m,c=motion(a,r,p.rows[ids])
    source=NS(ids=p.ix,lut=np.full(len(a.p),-1,int))
    source.lut[p.ix]=np.arange(len(p.ix))
    assert np.array_equal(p.raw,a.first[p.ix])
    template=a.N[p.raw].astype('f')
    dp,dn=coat(a,source,c,opt.layer)
    raw=np.einsum('ij,jvk->ivk',c,a.morphs('NORMAL')[:,p.ix],optimize=True)
    n0=np.einsum('bvij,bvj->bvi',p.R[ids],template+raw+dn)
    drive=air(a,m)[:,SIDES.index(p.side)]
    assert np.max(abs(drive-p.D[ids,0]))<1.e-7
    print('normal length',np.percentile(norm1(n0),[0,5,50,95,100]).round(3))
    return n0


def optimize_normal(p,pos,raw,opt):
    ids=p.use
    V=pose(p,pos,ids)
    P=p.q[ids].astype(float)
    Q=P+V
    R=p.R[ids]
    w=p.D[ids,0]
    src=norm(raw)
    mesh=lambda x:np.stack([vertex_normals(q,p.faces)for q in x])
    old=mesh(P)
    actual=mesh(Q)
    future=mesh(P+target(p,ids,opt)*w[:,None,None])
    visible=smooth(p.mask/.54)*smooth((p.local[:,0]-102.)/41.)
    if opt.blur:
        future=norm(future+soften(p,future,opt.blur)*opt.blur_strength)
    revision=(future-actual)*visible[None,:,None]
    ideal=norm(src+(actual-old)+revision*opt.tint)
    norm0=norm1(raw)[:,:,None]
    change=to_local(p,(ideal-src)*norm0,ids)
    weights=w**1.3
    z=np.einsum('b,bvi->vi',weights*w,change)/(np.sum(weights*w*w)+.04)
    taper=smooth(p.mask/.122)
    z*=taper[:,None]
    z=z[None]
    full=clip(z,opt.maxnormal)
    goal=full.copy()
    # Use the same sparse correction basis to protect normals against
    # activation on an angle where the surface is not as compressed.
    cols=np.flatnonzero(taper>.003)
    lookup=np.full(len(taper),-1,int);lookup[cols]=np.arange(len(cols))
    L=(sparse.eye(len(taper))-p.step)[:,cols]
    M=diags(1.+.013*taper[cols]**-1.31)+1.35*L.T@L
    H=sparse.kron(M,sparse.eye(3),format='csr')
    x=goal[0,cols].copy().ravel()
    b=H@x
    axes=[];limits=[]
    for it in range(6):
        zz=raw+pose(p,full,ids)
        N=norm(zz)
        length=norm1(zz)
        added=0
        for j in range(0,len(ids),18):
            sl=slice(j,j+18)
            f=p.faces
            qi=Q[sl][:,f]
            surf=np.cross(qi[:,:,1]-qi[:,:,0],qi[:,:,2]-qi[:,:,0])
            geometric=norm(surf)
            A=norm1(surf)/p.area[None]
            mid=N[sl][:,f].sum(2)
            cosine=diag(norm(mid),geometric)
            threshold=np.maximum(opt.normalmargin,np.minimum(.96,.136/A.clip(.025)))
            threshold=np.minimum(threshold,.588+1.65*w[sl,None])
            ii,jj=np.nonzero((cosine<threshold-.0015)&p.inner[None,:])
            if not len(ii):continue
            row=ii+j
            tri=f[jj]
            parent=norm(mid[ii,jj])
            stepper=(geometric[ii,jj]-parent*cosine[ii,jj,None])/norm1(mid[ii,jj])[:,None].clip(.08)
            normals=N[row[:,None],tri]
            slopes=(stepper[:,None]-normals*diag(normals,stepper[:,None])[:,:,None])/length[row[:,None],tri,None].clip(.18)
            scalar=np.einsum('nvi,nvij->nvj',slopes,R[row[:,None],tri])*w[row,None,None]
            col=lookup[tri][:,:,None]*3+np.arange(3)[None,None,:]
            rank=np.broadcast_to(np.arange(len(row))[:,None,None],col.shape)
            use=col>=0
            matrix=csr_matrix((scalar[use],(rank[use],col[use])),shape=(len(row),len(x)))
            axes.append(matrix)
            limits.append(matrix@x+threshold[ii,jj]-cosine[ii,jj])
            added+=len(row)
        if not added:break
        J=sparse.vstack(axes,format='csr')
        u=np.concatenate(limits)
        def obj(x):
            v=H@x
            miss=np.maximum(u-J@x,0.)
            return ((.5*v-b)@x+3500.*(miss@miss),v-b-7000.*(J.T@miss))
        bounds=[(-opt.normalcap,opt.normalcap)]*len(x)
        result=minimize(obj,x,jac=True,method='L-BFGS-B',bounds=bounds,options=dict(maxiter=120,ftol=1.e-11))
        x=.08*x+.92*result.x
        full[0,cols]=x.reshape(-1,3)
    print('normal correction',opt.tint,'norm',float(norm1(full).max()),'peak',float(np.max(angle(np.stack([src,norm(raw+pose(p,full,ids))],axis=2)))),flush=True)
    return full


def inspect_q(p,v,n,raw,opt):
    ids=p.use
    Q=p.q[ids]+pose(p,v,ids)
    N=norm(raw+pose(p,n,ids))
    current=hits(p,Q)
    q0=p.q[ids]
    n0=norm(raw)
    stats=[]
    for key,P,A in [('old',q0,n0),('new',Q,N)]:
        ratios=norm1(P[:,p.edges[:,0]]-P[:,p.edges[:,1]])/p.length[None]
        stretched=(ratios[:,p.einner]>2.).sum(1)
        quality0=np.concatenate([quality(p,P[j:j+15],A[j:j+15])for j in range(0,len(ids),15)])
        z=np.column_stack([stretched,quality0])
        stats.append(z)
        print(key,'strain',z[:,:6].sum(0).astype(int),'peaks',z[:,6:8].max(0).round(2),
          'sharp',z[:,8:].sum(0).astype(int),'max edge',round(float(ratios[:,p.einner].max()),3),flush=True)
        if key=='new':
            print('  delta bad',np.maximum(z[:,:6]-stats[0][:,:6],0.).sum(0).astype(int),
                    'residue',int(current.sum()),flush=True)
    return np.stack(stats)


def view(p,raw,examples,opt):
    tiles=[]
    for j,k in enumerate(p.pick):
        idx=p.where[j]
        if idx not in p.use:continue
        if not opt.more and k not in [60752,61052,62522,62549,61024,62910]:continue
        mid,cam,diagonal,up=p.cams[idx]
        # Center the image on the outer crease in a profile view.
        frame=NS(faces=p.allF)
        strip=[]
        for key,v,n in examples:
            P=p.allQ[j].copy();N=p.allN[j].copy()
            P[p.take]+=pose(p,v,[idx])[0]
            a=raw[np.searchsorted(p.use,idx)]
            N[p.take]=norm(a+pose(p,n,[idx])[0])
            title=str(k)+' '+key if key=='Source'else key
            focus=mid+up*40.
            strip.append(tile(frame,P,title,focus,cam,up,opt,n=N))
        tiles.append(np.hstack(strip))
    out=path(opt.out,p.who)
    assert cv2.imwrite(str(out/f'legAstraReachFan{p.side}.png'),np.vstack(tiles))


def trial(a,r,p,opt):
    raw=exact(a,r,p,opt)
    out=path(opt.out,p.who)
    np.save(out/f'legAstraReachFan{p.side}Normals.npy',raw)
    with np.load(path(opt.input,p.who)/f'legAstraReachFan{p.side}.npz') as data:
        assert np.array_equal(p.ix,data['ix'])
        v=data['v'].copy()
        base=data['n'].copy()
    blank=np.zeros_like(v)
    columns=[('Source',blank,blank),('Geometry change',v,base)]
    inspect_q(p,v,base,raw,opt)
    for i,amount in enumerate(opt.mix):
        opt.tint=amount
        z=optimize_normal(p,v,raw,opt)
        z[np.max(abs(z),axis=2)<.00012]=0.
        z=z.astype('f')
        v[np.max(abs(v),axis=2)<.0002]=0.
        stats=inspect_q(p,v,z,raw,opt)
        columns.append((f'Softening {amount:g}',v,z))
        np.savez_compressed(out/f'legAstraReachFan{p.side}N{i}.npz',v=v,n=z,stats=stats,raw=p.raw,ix=p.ix)
    if opt.pics:view(p,raw,columns,opt)


def params():
    t=options()
    t.add_argument('--layer',default='waistAstraDenseFold28')
    t.add_argument('--mix',type=float,nargs='+',default=[.38,.77,1.04])
    t.add_argument('--input',default='FanQP5')
    t.add_argument('--normalmargin',type=float,default=.634)
    t.add_argument('--maxnormal',type=float,default=.64)
    t.add_argument('--normalcap',type=float,default=.425)
    t.add_argument('--normalcache')
    t.add_argument('--blur',type=int,default=0)
    t.add_argument('--blur-strength',type=float,default=.45)
    t.add_argument('--more',action='store_true')
    t.set_defaults(bank='set163',out='FanNormal',steps=51,bound=6.0,gain=1.15,
                   normal=.04,width=296.,size=316,aa=2)
    return t


if __name__=='__main__':
    opt=params().parse_args()
    for who in opt.who:
        a=None if opt.normalcache else ready(who,opt.base)
        r=None if opt.normalcache else Reader(a,opt.bank)
        for side in opt.sides:
            p=load(who,side,opt)
            trial(a,r,p,opt)
            del p
            gc.collect()
        del a,r
        gc.collect()
