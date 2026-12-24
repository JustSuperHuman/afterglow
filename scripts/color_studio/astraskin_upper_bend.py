"""Isolate the extremely bent left elbow response in the proximal folded skin."""
from astraskin_upper_test import *
def attenuate(p,label,amount=1.,size=0.,normals=1.,smoothbase=0.):
    assert p.side=='Left'
    path=W/'work/figure177/mr-color/sleeveM103-LeftShoulder.npz'
    key='BendLeftElbow158'
    j=list(p.names).index(key)
    v=np.zeros_like(p.b);n=np.zeros_like(p.b)
    with np.load(path)as src:
        _,x,y=np.intersect1d(p.raw,src['rawIndex'],return_indices=True)
        k=list(src['names']).index(key)
        v[x]=1000.*src['p'][k,y];n[x]=src['n'][k,y]
    x,y,z=p.offset.T
    h=arm_weights(p)
    mask=step((h-.13)/.18)*step((x+18.)/32.)*step((158.-x)/44.)*step((y+185.)/35.)
    # End the adjustment before the forearm-side elbow field. Limit the
    # moving ring to the neighborhood of the sharp source discontinuity.
    radius=length((p.b-np.array([254.,1370.,16.]))/np.array([61.,57.,95.]))
    mask*=step((1.58-radius)/.65)
    if size:
        from scipy.sparse import eye,coo_matrix,diags
        from scipy.sparse.linalg import splu
        i,jj=edges(p.f).T
        d=length(p.b[i]-p.b[jj])
        k=1./np.maximum(1.,d)**1.25
        A=coo_matrix((k,(i,jj)),shape=(p.n,p.n))
        A=(A+A.T).tocsr()
        L=eye(p.n)-diags(1./np.maximum(A@np.ones(p.n),.001))@A
        smooth=splu((eye(p.n)+size*L).tocsc()).solve
        v-=smooth(v);n-=smooth(n)
    dv=-amount*mask[:,None]*v;dn=-amount*normals*mask[:,None]*n
    ids=np.flatnonzero((length(dv)+length(dn))>1.e-6)
    d=np.zeros((len(p.names),len(ids),3));b=d.copy()
    d[j]=dv[ids];b[j]=dn[ids]
    print(label,'upper',len(ids),'peak',round(float(length(d[j]).max()),3),'normal peak',round(float(length(b[j]).max()),3))
    np.savez(OUT/f'{p.name}-{label}.npz',ids=ids,d=d,dn=b,names=p.names)
    return SimpleNamespace(ids=ids,d=d,dn=b)
def high(p):
    return np.unique(np.r_[np.flatnonzero(p.weights[:p.dense,list(p.active).index('BendLeftElbow158')]>1.e-7),
                           p.axis[p.angles>=149.5]])
if __name__=='__main__':
    p=upper('Left',keys='all')
    for label,values in [('soft0',dict()),('soft1',dict(size=18.)),('soft2',dict(size=50.,amount=1.13))]:
        d=attenuate(p,label,**values)
        audit(p,label,d,high(p),'all','hinge')
