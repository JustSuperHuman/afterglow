"""Low-amplitude shape regularization where neck compression nearly flattens a face."""
from astraskin_dense_profiles import *
import scipy.sparse as sp

def pose_areas(p,Q):
    tri=p.faces
    i,j,k=tri.T
    B=p.b[tri]
    rest=length(np.cross(B[:,1]-B[:,0],B[:,2]-B[:,0])).clip(.0001)
    orientation=norm(p.n[:,i]+p.n[:,j]+p.n[:,k])/rest[None,:,None]
    cross=np.cross(Q[:,j]-Q[:,i],Q[:,k]-Q[:,i])
    return np.sum(cross*orientation,axis=2),orientation,rest
def relief(p,x,gate,threshold=.14,scale=6.3,passes=3):
    field=x.copy()
    strength=p.k@gate
    y,z=p.b[:,1:].T
    blend=step((y-1508.)/35.)*step((1661.-y)/34.)*step((16.-z)/17.)*step((80.-abs(p.b[:,0]))/23.)
    for passes_left in range(passes):
        Q=shifted(p.q,p.R,strength,field)
        area,N,B=pose_areas(p,Q)
        use=(B>.072)&(blend[p.faces].mean(1)>.27)
        r,j=np.where((area<threshold+.06)&use[None])
        if not len(r) or np.min(area[:,use])>threshold-.005:break
        tri=p.faces[j]
        direction=N[r,j]
        e=Q[r[:,None],tri]
        # Linearized signed area with respect to each point in the fold.
        grad=np.cross(e[:,[1,2,0]]-e[:,[2,0,1]],direction[:,None,:])
        rot=p.R[r[:,None],tri]
        g=np.einsum('bvi,bvij->bvj',grad,rot)*strength[r,None,None]
        cc=p.b[tri].mean(1)
        _,keep=np.unique(np.rint(cc/(scale*.47)),axis=0,return_index=True)
        mu=cc[keep]
        points,rev=np.unique(tri,return_inverse=True)
        K=np.stack([gaussian(p.b[points],c,scale)for c in mu],axis=1)*blend[points,None]
        A=np.einsum('bvj,bvi->bij',g,K[rev.reshape(-1,3)]).reshape(len(g),-1)
        target=threshold-area[r,j]
        def cost(v):
            deficit=np.maximum(target-A@v,0.)
            return .5*(deficit@deficit+.0001*(v@v)),.0001*v-A.T@deficit
        solve=minimize(cost,np.zeros(A.shape[1]),method='L-BFGS-B',jac=True,options=dict(maxiter=220,ftol=1.e-13))
        step_q=solve.x.reshape(-1,3)
        ix=np.flatnonzero(blend>0.)
        d=np.stack([gaussian(p.b[ix],c,scale)for c in mu],axis=1)@step_q
        field[ix]+=d*blend[ix,None]
    return field
def summarize(p,gate,d,name=None):
    surf=Surface(p.b,p.faces)
    alt=shifted(p.q,p.R,p.k@gate,d)
    info=cross_details(p,alt,surf)
    hits=sum(t[1]for t in info)
    if hits:print('contacts',max(info,key=lambda z:z[2]))
    area,N,B=pose_areas(p,alt)
    used=(B>.072)&(length(d[p.faces]).max(1)>.001)
    near=nearest(p,alt)[2]
    a=area[:,used]
    i,j=np.unravel_index(np.argmin(a),a.shape)
    center=p.b[p.faces[used][j]].mean(0)
    print('hits',hits,'min clearance',near.min().round(3),'signed area',np.percentile(a,[0,.1,2.,99.,100.]).round(3),
          'worst',p.rows[i],center.round().astype(int).tolist(),'max displacement',length(d).max().round(3),flush=True)
    if name:plot(p,[('#E6B467',p.q),('#ACF7F1',alt)],name)
    return alt
def profile(p,kind,mode):
    gate=fit_gate(p,p)
    if kind=='chest':return gate,offsets(p,SimpleNamespace(chest=1.98))
    if mode==1:
        x=form(p,7.8,1.80,4.5,1.40,.04,-7.,42.)
    else:
        x=form(p,7.55,2.05,4.5,1.48,.055,-7.,42.)
    d=relief(p,x,gate,.14,6.3)
    return gate,d
if __name__=='__main__':
    p=cached('shoot101')
    gate=fit_gate(p,p)
    for args in [(7.8,1.8,4.5,1.4,.04,-7.,42.),(7.55,2.05,4.5,1.48,.055,-7.,42.)]:
        x=form(p,*args)
        print(args)
        summarize(p,gate,x)
        for threshold,scale in [(.11,5.2),(.14,6.3),(.17,7.1)]:
            d=relief(p,x,gate,threshold,scale)
            print('threshold',threshold,'scale',scale,'relief',length(d-x).max().round(4))
            summarize(p,gate,d,'sections3' if threshold==.14 else None)
