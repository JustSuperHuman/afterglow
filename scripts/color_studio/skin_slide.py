"""Slip the skin and shorts over the outside of the femoral head.

Split the mesh Laplacian into the tangential sampling pattern and a normal
curvature term. Transport these separately and relax the compressive ridge
with an implicit, screening-length controlled surface solve. Evaluate with a
pose set containing both trained and unfamiliar limb combinations.
"""
from elastic import *
from tailor import reduce_patch
from scipy.sparse.csgraph import dijkstra

def screening(p,radius):
    # Symmetric, distance-weighted graph Laplacian scaled to physical units.
    i,j=p.edges.T
    d=np.linalg.norm(p.p[i]-p.p[j],axis=1).clip(.8,17.)
    w=1./d
    W=sparse.csr_matrix((w,(i,j)),shape=(p.n,p.n))
    W=W+W.T
    L=sparse.diags(W.sum(1).A1)-W
    A=np.bincount(i,weights=w*d*d,minlength=p.n)+np.bincount(j,weights=w*d*d,minlength=p.n)
    A=A.clip(2.)
    # The spatial distance to the edge of the region dictates the anchor.
    active=np.clip(p.mask*4.,0.,1.)
    gain=radius*radius*.98
    P=(sparse.diags(.25*A/(active**2+.0001))+L*gain).tocsc()
    return L*gain,splu(P)

def transported(p,surf,maps,q,radius,retain):
    # Work in a rest-space frame so an unchanged limb remains unchanged.
    L,H=screening(p,radius)
    weight=(L@p.p).astype(float)
    shape=p.ref*(weight*p.ref).sum(-1,keepdims=True)
    tangent=weight-shape
    target=tangent+shape*retain
    # Compute the difference between the moving surface differential and
    # the transported one. This allows longitudinal sliding along the sheet
    # of quadriceps and oblique, without melting the rim into the abdomen.
    out=[]
    for k in range(0,len(q),6):
        z=q[k:k+6]
        R=maps[k:k+6]
        y=z.transpose(1,0,2).reshape(p.n,-1)
        rhs=np.einsum('fvij,vj->fvi',R,target).transpose(1,0,2).reshape(p.n,-1)
        t=H.solve(rhs-L@y)
        out.append(t.reshape(p.n,len(z),3).transpose(1,0,2))
    return np.concatenate(out)

def rotations(a,p,m):
    return np.concatenate([to_np(maps(a,m[k:k+12],p.ix))for k in range(0,len(m),12)])

def invert(R,q):
    # Regularized affine inverse, robust to a near-singular linear blend.
    A=R.transpose(0,1,3,2)
    H=A@R+np.eye(3,dtype=np.float32)*.006
    t=np.einsum('...ij,...j->...i',A,q)
    return np.linalg.solve(H,t[...,None])[...,0]

def select(F,labels,cap):
    movie=np.array([s.startswith(cap+'/')for s in labels])
    shots=np.where(movie)[0][::9]
    sel=np.unique(np.r_[shots,diverse(F,88)])
    weights=np.where(movie[sel],1.85,.48)
    return sel,weights

def use_patch(a,p,options):
    x,y,z=p.p.T
    hy=a.hy*1000.
    if p.group=='Pelvis':
        fem=a.head('LeftUpLeg')*1000.
        d=abs(x)-abs(fem[0]);dz=z-fem[2]
        # Fade into the iliac crest and the proximal third of the thigh.
        extent=step((174.-abs(y-hy+17.))/71.)*step((156.-abs(dz-14.))/81.)
        flank=step((d-18.)/57.)
        # Leave a crisp central crease, broaden just the lateral fascia.
        strength=flank*extent
    elif p.group=='Ankle':
        leg=a.head(p.side+'Foot')*1000.
        dz=z-leg[2]
        strength=step((y-22.)/34.)*step((179.-y)/56.)*(.38+.62*step((dz+21.)/53.))
    else:
        bone=a.head(p.side+'Arm')*1000.
        u=abs(x)
        strength=step((u-77.)/83.)*step((343.-u)/88.)*step((179.-abs(y-bone[1]))/70.)
    p.mask*=strength
    reduce_patch(p,p.mask>.000001)
    return p

def prominence(a,m,p,R,options):
    x,y,z=p.p.T
    out=np.zeros((len(m),p.n,3))
    active=np.zeros((len(m),p.n))
    if p.group=='Pelvis':
        for side,sign in zip(SIDES,[1,-1]):
            i=a.idx[side+'UpLeg']
            hip=a.jp[i]*1000.
            v=relative(m,i,a.idx['Hips'])
            forward=v@a.axis(side+'UpLeg',side+'Leg')
            # Signed hip pitch. Ignore abduction during a lateral step.
            pitch=np.rad2deg(np.arctan2(forward[:,2],(-forward[:,1]).clip(min=-.6)))
            effect=step((pitch-24.)/65.)[:,None]*(x[None]*sign>0.)
            active+=effect
            sideward=np.array([sign,0.,0.])
            out_dir=norm(.79*sideward+.21*(v@sideward))
            # Restore the convex plane of the greater trochanter. The area
            # of maximum pressure lies just anterior to the lateral apex.
            pressure=np.exp(-((y-hip[1]-17.)/72.)**2-((z-hip[2]-34.)/81.)**2)
            push=pressure*effect*options.push
            out+=push[...,None]*out_dir[:,None]
    elif p.group=='Ankle':
        v=a.analyze(m,p.side)['foot-swing']
        active+=step((v-2.)/23.)[:,None]
    else:
        v=a.analyze(m,p.side)['upper-swing']
        active+=step((v-15.)/47.)[:,None]
    return out,active

def regress(p,R,F,weights,D):
    H=F.T*weights[None]
    B=H@F
    beta=.081 if p.group=='Pelvis' else .046
    pose=np.linalg.solve(B+np.eye(len(B))*beta,H)
    ans=np.zeros((len(B),p.n,3),np.float32)
    for k in range(0,p.n,512):
        sl=slice(k,k+512)
        dx=invert(R[:,sl],D[:,sl])
        ans[:,sl]=(pose@dx.reshape(len(F),-1)).reshape(len(B),-1,3)
    return ans

def run_one(a,p,m,w,labels,options,folder):
    p=use_patch(a,p,options)
    F=w[:,p.cols].astype(float)
    sel,weights=select(F,labels,options.movie)
    frame=a.canonical(m[sel],'Hips'if p.group=='Pelvis'else p.bones[1])
    q=current(a,p,frame,w[sel])
    R=rotations(a,p,frame)
    print(a.who,p.id,'n',p.n,'poses',len(sel),flush=True)
    smooth=transported(p,None,R,q,options.radius,options.retain)
    pressure,active=prominence(a,frame,p,R,options)
    amount=options.gain
    if p.group=='Pelvis' and a.who=='mr-color':
        amount*=options.male
        pressure*=options.male
    desired=amount*smooth*active[...,None]+pressure
    desired*=p.mask[None,:,None]
    d=regress(p,R,F[sel],weights,desired)
    N=normal(a,p.ix,p.faces,frame,w[sel],F[sel],d,weights)
    real=(F[sel]@d.reshape(len(d),-1)).reshape(len(frame),-1,3)
    peak=np.linalg.norm(real,axis=-1).max(1)
    print('peak slide',np.percentile(peak,[0,25,50,95,100]),'max key',np.round(abs(d).max(),3),'normal',np.round(abs(N).max(),3),flush=True)
    dst=folder/(options.dest+'-'+p.id+'.npz')
    np.savez(dst,ix=p.ix,names=p.names,p=.001*d,n=N)
    apply_patch(a,dst)

def run(options):
    torch.set_num_threads(4);set_num_threads(8)
    for who in ([options.who] if options.who else PAIR):
        a,folder=start(who,options.src,options.dest)
        m,w,labels=bank(a,options.movie)
        for group in options.groups:
            for side in (['']if group=='Pelvis'else SIDES):
                with threadpool_limits(user_api='blas',limits=1):
                    run_one(a,Patch(a,group,side),m,w,labels,options,folder)
        del a

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('src')
    arg.add_argument('dest')
    arg.add_argument('--who',choices=PAIR)
    arg.add_argument('--groups',nargs='+',default=['Pelvis'])
    arg.add_argument('--radius',type=float,default=38.)
    arg.add_argument('--retain',type=float,default=.85)
    arg.add_argument('--gain',type=float,default=.81)
    arg.add_argument('--push',type=float,default=5.)
    arg.add_argument('--male',type=float,default=1.)
    arg.add_argument('--movie',default='palm1')
    run(arg.parse_args())
