"""Overhead response of the front and rear axillary folds.

The two folds converge on the moving humerus. Lay out the relief on the
bind surface, then fit the displacement along the raised surface's actual
normal. Use only existing elevation controls. These entries are identically
zero on every lowered arm, including the unloaded arm-to-side contact tests.
"""
from thorax_fit import *
from stance import live
from thorax_view import inputs as studio_poses
from scipy.spatial.distance import cdist

def posterior(x,t,z,fem,o):
    # The inferior edge of the posterior deltoid sweeps obliquely across
    # the triceps, then turns into the interval above teres major. This
    # reveals the overlap from behind even when the arm is vertical.
    if fem:
        X=225.+(x-206.)/.89
        T=(t+4.)/.92
        D=-z+38.
    else:
        X=x;T=t;D=-z
    arc=34.+.45*(X-178.)-.0029*(X-229.)**2
    h=T-arc
    outline=band(X,113.,166.,319.,373.)*band(T,-36.,-7.,132.,203.)*step((D-47.)/49.)
    cap=bell(X,237.,51.)*bell(h,-29.,22.)
    hollow=bell(X,230.,51.)*bell(h,.0,15.2)
    ridge=bell(X,194.,41.)*bell(h,32.,26.)
    minor=bell(X,170.,29.)*bell(T,22.,27.)
    # Compress the outward sweep of the long head near its origin, then
    # return the bulk over the outer triceps belly. The back and the
    # underside overlap, so keep this transition broader than the crease.
    track=T-71.+.15*(X-276.)
    j=band(X,201.,226.,351.,389.)*band(T,8.,46.,113.,143.)*step((D-11.)/45.)
    turning=bell(X,275.-.55*(D-77.),28.7)*bell(track,0.,32.)
    arm=bell(X,325.,29.)*bell(T,49.,42.)
    value=(outline*(2.5*cap-4.4*hollow+3.14*ridge+1.09*minor)*o.posterior+
           j*(2.75*arm-o.biasrear*turning))
    return value,np.maximum(outline,j)

def layout(a,side,p,o):
    fem=a.who==PAIR[1]
    sg=1 if side=='Left'else -1
    x,t,z=((p-[0.,a.hh*1000.,0.])*[sg,-1.,1.]).T
    # Local longitudinal coordinate along the side of the ribs to the
    # medial humerus. The crease is narrower and shorter on Ms Color.
    px,py,pz,rad,wide=(212.,94.,19.,.805,.842)if fem else(248.,116.,-11.,1.,1.)
    u=(x-px)/rad;v=(t-py)/rad
    q=u*.81-v*.59
    tng=u*.59+v*.81
    y=(z-pz)/wide+o.slope*q-o.slide
    # Keep this patch on the near wall. In particular, do not let a change
    # appear on the opposite side of the arm, across the axilla.
    taper=band(q,-196.,-139.,95.,149.)*band(tng,-79.,-26.,26.,76.)
    taper*=band(t/py,.285,.51,1.73,2.44)
    cross=step((x-85.)/64.)*band(y,-108.,-72.,94.,130.)
    support=taper*cross
    # Hollow between the two ridges. A long shallow continuation rises
    # along the inner upper arm. Keep a broad radius in the axillary floor.
    hollow=bell(y,-2.+.044*q,o.width)*bell(q,o.pivot,49.)
    long=bell(y,1.,15.9)*bell(q,40.,50.)
    front=bell(y,48.-q*.165,o.fan)*bell(q,8.,55.)
    back=bell(y,-46.+q*.118,22.2)*bell(q,-17.,56.)
    inset=bell(q,54.-y*.24,33.)*bell(y,-15.,64.)
    # Continue the front lip a little farther over the pectoral attachment.
    roll=bell(y,77.-q*.077,21.)*bell(q,-52.,46.)
    value=((-hollow*.84-long*.16)*o.depth+o.front*(front+.44*roll)+o.back*back-o.inset*inset)
    fold,area=posterior(x,t,z,fem,o)
    value=value*support+fold
    return value*(.74 if fem else 1.),np.maximum(support,area)

def cohort(a,side,columns,o):
    keys=[s+'/'+str(t)for s in ('press','arnold')for t in range(13,65,3)]
    M=studio_poses(a,keys,clips=o.film)
    w=coefficients(a,M)
    prior=live(o.bank,a.who)[0].astype(float)
    Y=coefficients(a,prior,2)
    k=a.idx[side+'Arm']
    j=a.idx['Spine2']
    good=np.where(Y[:,columns].max(1)>.22)[0]
    R=relative(prior,k,j)[good].reshape(-1,9)
    # Cover internal and external rotation as well as the two press paths.
    pick=[int(np.argmax(Y[good][:,columns[-1]]))]
    dist=np.ones(len(good))*100.
    for i in range(o.count-1):
        dist=np.minimum(dist,cdist(R,R[pick[-1]:pick[-1]+1])[:,0])
        if dist.max()<.055:break
        pick.append(int(dist.argmax()))
    selected=prior[good[pick]]
    strength=np.r_[np.full(len(M),o.emphasis),np.ones(len(selected))]
    M=a.canonical(np.concatenate([M,selected]),'Spine2')
    return M,coefficients(a,M,3),strength

def sculpt(a,side,o,folder):
    close=np.abs(a.p[:,1]-a.hh)<.342
    sg=1. if side=='Left'else -1.
    within=(a.p[:,0]*sg>.043)&(a.p[:,0]*sg<.488)
    keep=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&close&within
    ix=np.flatnonzero(keep)
    P=a.p[ix].astype(float)*1.e3
    lut=np.full(len(a.p),-1);lut[ix]=np.arange(len(ix))
    f=lut[a.f[keep[a.f].all(1)]]
    delta,cover=layout(a,side,P,o)
    affected=np.flatnonzero(cover>.000001)
    local=np.zeros(len(ix),bool);local[affected]=True
    for _ in range(3):local[np.unique(f[local[f].any(1)])]=True
    edges=np.flatnonzero(local)
    remap=np.full(len(ix),-1);remap[edges]=np.arange(len(edges))
    f=remap[f[local[f].all(1)]]
    ids=ix[edges];P=P[edges];delta=delta[edges];cover=cover[edges]
    surface=Membrane(P,f)
    cols=[a.names.index('ArmPose'+side+b)for b in ['Up35','Up60','Up80']]
    names=[a.names[c]for c in cols]
    M,w,importance=cohort(a,side,cols,o)
    F=w[:,cols].astype(float)
    U=Skin(a,ids)
    V=F.T*importance
    # Full elevation may be rare on one side. Transfer its neighbouring
    # response when data are limited so the hollow does not disappear.
    lock=np.array([0.,-.963,1.])
    H=np.linalg.solve(V@F+np.diag([.19,.32,.046])+4.8*np.outer(lock,lock),V)
    gate=F@np.array(o.spread)
    proposal=np.zeros((len(cols),3*len(ids)))
    for lo in range(0,len(M),9):
        sl=slice(lo,lo+9)
        q=to_np(U.evaluate(M[sl],w[sl],False)[0]).astype('d')*1000.
        smooth=surface.smooth(q,6.)
        normal=norm(surface.smooth(rings(smooth,f),8.))
        target=normal*(gate[sl,None,None]*delta[None,:,None])
        R=to_np(maps(a,M[sl],ids)).astype(float)
        field=(inverse(R)@target[...,None])[...,0]
        proposal+=H[:,sl]@field.reshape(len(q),-1)
    d=proposal.reshape(len(cols),-1,3)
    d=surface.smooth(d,o.soften)*step(cover/.12)[None,:,None]
    # Bound very poorly conditioned skin matrices and damp any noise.
    cap=(o.depth*1.18)/np.maximum(.001,np.linalg.norm(d,axis=-1))
    d*=np.minimum(1.,cap)[...,None]
    flat=d.reshape(len(cols),-1)
    shading=np.zeros_like(flat)
    for lo in range(0,len(M),10):
        sl=slice(lo,lo+10)
        q,n=U.evaluate(M[sl],w[sl])
        q=to_np(q)*1.e3;n=to_np(n)
        R=to_np(maps(a,M[sl],ids)).astype(float)
        change=(R@(F[sl]@flat).reshape(len(q),-1,3,1))[...,0]
        normal=rings(q+change,f)-rings(q,f)
        revised=norm((inverse(R)@norm(n+normal)[...,None])[...,0])
        base=a.N[a.first[ids]]+(w[sl]@to_np(U.fields[1])).reshape(len(q),-1,3)
        scale=np.linalg.norm(base,axis=-1,keepdims=True)
        shading+=H[:,sl]@((revised-norm(base))*scale).reshape(len(q),-1)
    dn=shading.reshape(d.shape)
    dn*=step(cover/.02)[None,:,None]
    ok=(np.max(abs(d),axis=(0,2))>.00026)|(np.max(abs(dn),axis=(0,2))>.00017)
    out=folder/(o.dest+'-'+side+'Raised.npz')
    assert not out.exists()
    np.savez_compressed(out,ix=ids[ok],rawIndex=a.first[ids[ok]],names=names,p=(d[:,ok]*.001).astype('f'),n=dn[:,ok].astype('f'))
    print(a.who,side,len(M),len(ids),int(ok.sum()),'range mm',delta.min().round(2),delta.max().round(2),
           'max displacement',np.linalg.norm(d,axis=-1).max(1).round(3),'normal',np.linalg.norm(dn,axis=-1).max(1).round(4),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who',choices=PAIR);p.add_argument('source');p.add_argument('dest')
    p.add_argument('--sides',nargs='+',default=SIDES)
    p.add_argument('--film',default='staged34')
    p.add_argument('--bank',default='set133')
    p.add_argument('--spread',type=float,nargs=3,default=[.64,1.,1.04])
    for k,v in dict(depth=11.85,width=22.8,front=4.44,back=3.8,soften=4.2,emphasis=2.2,count=34,slide=0.,pivot=5.,inset=0.,slope=.236,posterior=1.,biasrear=6.8,fan=24.).items():
        p.add_argument('--'+k,default=v,type=type(v))
    o=p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=1,user_api='blas'):
        a,folder=start(o.who,o.source,o.dest)
        for side in o.sides:sculpt(a,side,o,folder)
