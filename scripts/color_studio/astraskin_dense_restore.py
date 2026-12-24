"""Re-open small, local neck loops while preserving the primary contact response."""
from astraskin_dense_cases import *
from scipy.optimize import minimize

def arr(p,gate,field):
    return gate[:,None,None]*field[None]
def alternate(p,delta):
    m=(p.k@delta.reshape(len(delta),-1)).reshape(len(p.q),-1,3)
    return p.q+np.einsum('bvij,bvj->bvi',p.R,m)
def mode(p,weight=36.,ridge=.0004,lock=()):
    A=p.bank.T@p.bank/len(p.bank)+weight*p.staged.T@p.staged/len(p.staged)+ridge*np.eye(18)
    for row,coefficient in lock:
        v=p.bank[row]
        A+=coefficient*np.outer(v,v)
    T=np.linalg.inv(np.linalg.cholesky(A)).T
    return T/np.percentile(length(p.bank@T),99.9)
def support(p):
    x,y,z=p.b.T
    if p.kind=='nape':
        return step((y-1537.)/20.)*step((1645.-y)/21.)*step((20.-z)/12.)*step((73.-abs(x))/16.)
    else:
        return step((y-1450.)/25.)*step((1559.-y)/30.)*step((z-34.)/21.)*step((81.-abs(x))/30.)
def local(p,blend):
    valid=blend>.00001
    for _ in range(1):valid[np.unique(p.faces[valid[p.faces].any(1)])]=True
    ix=np.flatnonzero(valid)
    lut=np.full(len(p.b),-1);lut[ix]=np.arange(len(ix))
    tri=lut[p.faces[valid[p.faces].all(1)]]
    pp=SimpleNamespace(b=p.b[ix],faces=tri,n=p.n[:,ix],q=p.q[:,ix],R=p.R[:,ix],k=p.k,rows=p.rows)
    return pp,ix
def restore(p,d0,threshold=.11,radius=5.3,steps=4,lock=(),ridge=.000055,blend=None):
    T=mode(p,lock=lock)
    F=p.k@T
    if blend is None:blend=support(p)
    pp,ix=local(p,blend)
    amp=blend[ix]
    current=d0[:,ix].copy()
    for k in range(steps):
        q=alternate(pp,current)
        area,N,B=pose_areas(pp,q)
        use=(B>.072)&(amp[pp.faces].mean(1)>.20)
        rr,j=np.where((area<threshold+.025)&use[None])
        if not len(rr):break
        xn=area[:,use].min()
        if xn>=threshold-.006:break
        tri=pp.faces[j]
        e=q[rr[:,None],tri]
        grad=np.cross(e[:,[1,2,0]]-e[:,[2,0,1]],N[rr,j,None,:])
        rot=pp.R[rr[:,None],tri]
        g=np.einsum('bvi,bvij->bvj',grad,rot)
        pts=pp.b[tri].mean(1)
        _,order=np.unique(np.rint(pts/(radius*.55)),axis=0,return_index=True)
        mu=pts[order]
        K=np.stack([gaussian(pp.b,c,radius)for c in mu],axis=1)*amp[:,None]
        G=np.einsum('bvj,bvi->bij',g,K[tri])
        rhs=threshold-area[rr,j]
        # Eliminate duplicate motion states and retain only relevant modes.
        target=F[rr]
        A=np.einsum('bj,bkl->bjkl',target,G).reshape(len(rr),-1).astype(float)
        priority=np.maximum(0.,rhs)
        def cost(v):
            e=np.maximum(rhs-A@v,0.)
            return .5*(e@e+ridge*v@v),ridge*v-A.T@e
        sol=minimize(cost,np.zeros(A.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=210,ftol=1.e-12))
        step_v=np.einsum('bi,iaj,ka->bkj',T,sol.x.reshape(18,-1,3),K,optimize=True)
        current+=step_v
        print('restore',k,'sites',len(mu),'constraints',len(rr),'before',round(float(xn),4),
              'max key',round(float(length(step_v).max()),3),'residual',round(float((rhs-A@sol.x).max()),4),flush=True)
    out=d0.copy()
    out[:,ix]=current
    return out
def statistics(p,d,anchor=None):
    Q=alternate(p,d)
    A,N,B=pose_areas(p,Q)
    hits=summary(p,Q)
    use=(B>.072)&(length(d[:,p.faces[:,0]]).max(0)>.0001)
    err=A[:,use]
    worst,j=np.unravel_index(np.argmin(err),err.shape)
    base=p.b[p.faces[use][j]].mean(0).round().astype(int).tolist()
    print('hits',hits.sum(),'signed min',round(float(err.min()),4),'flips',int((err<0.).sum()),
          'worst',p.rows[worst],base,flush=True)
    for section,F in [('sample',p.k),('staged',p.staged[::4]),('bank',p.bank[::161])]:
        active=np.flatnonzero(length(d).max(0)>.001)
        peak=[]
        extra=[]
        for j in range(0,len(F),48):
            sl=F[j:j+48]
            disp=(sl@d[:,active].reshape(18,-1)).reshape(len(sl),-1,3)
            peak.extend(length(disp).max(1))
            if anchor is not None:
                u=(d[:,active]-anchor[:,active]).reshape(18,-1)
                e=(sl@u).reshape(len(sl),-1,3)
                extra.extend(length(e).max(1))
        print(section,len(F),'peak p50/95/100',np.percentile(peak,[50,95,100]).round(3),
              'secondary',np.percentile(extra,[50,95,100]).round(3) if extra else [],flush=True)
    return hits
def nape():
    p=all_cases('nape')
    base=arr(p,*first('nape'))
    d=restore(p,base,threshold=.114,radius=5.15,steps=4,lock=[(15601,.16)],ridge=.000035)
    statistics(p,d,base)
    np.savez(OUT/'folded-nape.npz',p=d,raw=p.raw)
if __name__=='__main__':nape()
