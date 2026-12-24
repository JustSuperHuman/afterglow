"""Time-coupled placement of the finger pads and palms.
A sparse constrained solve coordinates the pads and wrist pitch before
applying the small, verified IK correction to the original two-link limbs.
"""
from palm_rest import *
import sys
sys.path.insert(0,str(W/'tools'))
import clarabel

def solve_track(a,ref,reader,s,wall,points,d,o,n):
    # Temporal stiffness in physical units. Each 0.01 radian of rotation
    # moves the palm approximately one millimetre at the knuckle line.
    I=sparse.eye(n,format='csr')
    D=I-I[np.roll(np.arange(n),1)]
    A=D@D;Z=D@A
    base=np.array([.084,.133,.087,.135,.114,.106]+[.129,.141,.165]*4+[.18,.165,.151])
    body=np.array([1.,1.,1.,1.36,1.36,1.36]+[1.,.79,.53]*4+[.54,.61,.63])
    H=sparse.kron(I,sparse.diags(base**2))
    H+=sparse.kron(1.06*D.T@D+8.2*(A.T@A)+54.*(Z.T@Z),sparse.diags(body**2))*o.smooth
    a0=np.eye(21)
    cap=np.array([11.,9.,10.,9.,10.,11.]+[13.,11.,8.]*4+[9.,10.,10.])
    blocks=[];rhs=[];terms=[];linear=[]
    posture=inputs(a,ref,s)
    for k in range(n):
        # Include every likely nearest part of the palm, without
        # accumulating thousands of redundant constraints on one pad.
        dist=d[k,:,0]
        seen=[g[np.argpartition(dist[g],min(16,len(g)-1))[:16]] for g in reader.regions]
        closest=[g[np.argpartition(dist[g],min(10,len(g)-1))[:10]]for g in reader.grps]
        active=np.unique(np.r_[np.hstack(seen),np.hstack(closest)])
        N=derivative(a,ref,k,active,s,reader,points[k,active],d[k,active])
        where=[np.searchsorted(active,g) for g in closest]
        f=[];target=[]
        for j,ix in enumerate(where):
            w=[.46,.57,.57,.4,.50,.84][j]/np.sqrt(len(ix))
            # The first point must stop short of the surface. Neighbours
            # may have greater clearance according to local curvature.
            delta=dist[active[ix]]-np.min(dist[active[ix]])
            f.append(w*N[ix]);target.append(w*(o.space+.83*delta-dist[active[ix]]))
        J=np.vstack(f);y=np.hstack(target)
        terms.append(sparse.csr_matrix(J.T@J));linear.append(-J.T@y)
        # Permit neighbouring fingers to move independently, never hinge
        # a nail through the joint or let a knuckle turn inside out.
        lo=-cap.copy();hi=cap.copy()
        finger=posture[k,:4,:,2].ravel()
        hi[6:18]=np.minimum(hi[6:18],np.maximum(0.,-10.*finger*15.+np.tile([2.,-3.,-4.],4)))
        within=dist[active]<7.
        blocks.append(sparse.csr_matrix(np.vstack((-N[within],a0,-a0))))
        rhs.append(np.r_[dist[active[within]]-o.floor-.115,hi,-lo])
    H=sparse.triu(H+sparse.block_diag(terms)).tocsc()
    C=sparse.block_diag(blocks,format='csc')
    r=np.hstack(rhs)
    opt=clarabel.DefaultSettings();opt.verbose=False;opt.max_iter=64
    solver=clarabel.DefaultSolver(H,np.hstack(linear),C,r,[clarabel.NonnegativeConeT(len(r))],opt)
    ans=solver.solve()
    err=float(np.max(C@ans.x-r))
    print('refine',s,str(ans.status),'residual',round(err,5),flush=True)
    if err>.013:return np.zeros((n+1,21))
    result=np.asarray(ans.x).reshape(n,21)
    return np.vstack((result,result[0]))
def retouch(a,reader,m,s,o):
    n=len(m)-1
    wall=reader.geometry(m[:n],coefficients(a,m[:n]))
    for it in range(o.steps):
        w=coefficients(a,m[:n]);v=reader.geometry(m[:n],w,True)
        d=reader.measure(wall,v)
        before=np.array([d[:,g,0].min(1) for g in reader.grps]).T
        X=solve_track(a,m,reader,s,wall,v,d,o,n)
        print(s,it,'pre limits',np.percentile(before,[0,50,100],axis=0).round(2),'delta',np.max(abs(X)).round(2),'acc',np.max(abs(np.diff(X,n=2,axis=0))).round(2),flush=True)
        m=place(a,m,s,X)
    return seat_exact(a,s,reader,m,o)
def finish(o):
    a=ready(o.who,o.tag);torch.set_num_threads(3);set_num_threads(7)
    dst=W/'perform'/o.dest/o.who;src=W/'perform'/o.base/o.who
    assert src.resolve()!=dst.resolve()
    dst.mkdir(exist_ok=True,parents=True)
    read={s:SideSurface(a,s,False)for s in SIDES}
    for slug in o.slugs:
        d=dict(np.load(src/(slug+'.npz')))
        m=d['mat']
        for s,r in read.items():
            m=retouch(a,r,m,s,o)
            st=a.analyze(m,s)
            print(o.who,slug,s,'angles',*[k+' '+str(np.percentile(st[k],[0,50,100]).round(2))for k in ('elbow','hand-swing','hand-twist')],flush=True)
        d.update(mat=m,w=coefficients(a,m),shapes=a.names)
        np.savez(dst/(slug+'.npz'),**d)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who');p.add_argument('tag');p.add_argument('base');p.add_argument('dest')
    p.add_argument('--slugs',nargs='+',default=['lunge','switch'])
    for k,v in [('space',1.02),('floor',.694),('smooth',1.)]:p.add_argument('--'+k,type=float,default=v)
    for k,v in [('steps',2),('seat',2)]:p.add_argument('--'+k,type=int,default=v)
    with threadpool_limits(limits=1,user_api='blas'):finish(p.parse_args())

