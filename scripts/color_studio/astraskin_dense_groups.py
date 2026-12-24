"""Static response subspaces and local support for distinct neck fold directions."""
from astraskin_dense_margin import *

def train(kind,base='shoot101'):
    p=cached(base,kind)
    with np.load(OUT/f'{base}-{kind}-train.npz') as file:
        assert np.array_equal(p.raw,file['raw'])
        for key in ('rows','q','n','R','k'):setattr(p,key,file[key])
    return p

def gate_for(p,anchor,refs=(),targets=(),weight=35.,ridge=.00035):
    F,U=p.bank,p.staged
    sample=np.array([anchor,*refs])
    y=np.array([1.,*targets])
    if not len(targets):y=np.r_[1.,np.zeros(len(refs))]
    design=F[sample]
    A=F.T@F/len(F)+weight*U.T@U/len(U)+ridge*np.eye(18)
    D=A
    for count in range(4):
        project=np.linalg.solve(D,design.T)
        x=project@np.linalg.solve(design@project,y)
        v=F@x
        hot=np.maximum(abs(v)-.62,0.)*49.
        hot[abs(np.arange(len(F))-anchor)<24]=0.
        D=A+(F.T*hot)@F/len(F)
    print('pivot',anchor,'range',np.percentile(F@x,[0,5,50,95,99,100]).round(3),
          'studio',np.percentile(U@x,[0,50,100]).round(3),'peak key',abs(x).max().round(2),flush=True)
    return x
def first(kind,name='skinAstraDense2'):
    p=cached('shoot101',kind)
    with np.load(OUT/(name+'-'+kind+'-gate.npz')) as y:
        assert np.array_equal(p.raw[np.isin(p.raw,y['rawIndex'])],y['rawIndex'])
        field=np.zeros_like(p.b)
        field[np.isin(p.raw,y['rawIndex'])]=y['field']
        return y['gate'],field
def combine(p,terms):
    out=p.q.copy()
    for gate,field in terms:
        out+=((p.k@gate)[:,None,None]*np.einsum('bvij,vj->bvi',p.R,field))
    return out
def signed_approx(p,q):
    f=p.faces
    co=p.b[f]
    b=length(np.cross(co[:,1]-co[:,0],co[:,2]-co[:,0]))
    good=(b>.072)
    i,j,k=f[good].T
    n=norm(p.n[:,i]+p.n[:,j]+p.n[:,k])
    area=(np.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])*n).sum(2)/b[good][None]
    return area.min(1)
def report(p,q,focus,show_gap=True,surf=None):
    surf=surf if surf else Surface(p.b,p.faces)
    errors=cross_details(p,q,surf)
    if errors:
        print('contact',[(int(p.rows[j]),count,span)for j,count,span,x,y in errors][:34])
    else:print('contact free')
    print('signed area minimum',np.round(signed_approx(p,q)[focus],3),flush=True)
    if show_gap:
        ids,ix,near,axis=nearest(p,q)
        print('nearest',np.round(near[focus].min(1),3))
        row,col=np.unravel_index(np.argmin(near[focus]),near[focus].shape)
        row=focus[row]
        g=near[row,col]
        hit=q[row,ids[col]]-axis[row,col]*g
        j=ix[np.argmin(length(q[row,ix]-hit))]
        print('nearest row',int(p.rows[row]),'site',p.b[j].round(1),'direction',np.linalg.solve(p.R[row,j],-axis[row,col]).round(3),flush=True)
if __name__=='__main__':
    for kind,anchors in [('nape',[11477,15601,19934]),('chest',[33725,47052,57118])]:
        p=train(kind)
        focus=np.flatnonzero(np.isin(p.rows,anchors))
        if kind=='chest':focus=np.flatnonzero((p.rows>=33716)&(p.rows<=33735))
        A=first(kind)
        print(kind,'base gate',(p.k[focus]@A[0]).round(3))
        report(p,p.q,focus,True)
        report(p,combine(p,[A]),focus,True)
        for a in anchors:
            gate=gate_for(p,a,tuple(i for i in anchors if i!=a))
            print('at target',np.round(p.k[focus]@gate,3))
