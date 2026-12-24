"""Sweep the two elbow DOFs in a compact set of difficult motion frames."""
from axial_bend import *
from grounded import subtree
from posture import around
def relax(a,m,side,phi,open_):
    i,j=[a.idx[side+k]for k in ('Arm','ForeArm')]
    S,E,H=[position(m[:,a.idx[side+k]],a.head(side+k))for k in ('Arm','ForeArm','Hand')]
    u=norm(E-S);v=norm(H-E)
    R=orient(norm(np.cross(u,v)),-open_)
    b=m.copy()
    rows=np.arange(len(m))
    around(m,b,rows,np.array(subtree(a,side+'ForeArm')),R,E,np.zeros_like(E))
    rotate(a,b,side,phi)
    return b
def sweep2(a,rows,o):
    bank=Reader(a,o.bank);side=o.side
    m=bank.matrices(rows)
    d=np.array(o.deg)
    r=np.array(o.extra)
    x,y=np.broadcast_arrays(-np.deg2rad(d)[:,None],np.deg2rad(r)[None,:])
    source=np.repeat(m,x.size,axis=0)
    posed=refresh(a,relax(a,source,side,np.tile(x.ravel(),len(rows)),np.tile(y.ravel(),len(rows))))
    print('poses',len(posed),flush=True)
    g=Zone(a,side)
    ans=g.count(posed,True).reshape(len(m),len(d),len(r),-1)
    np.savez(W/'metrics'/(a.who+'-'+o.id+'.npz'),stats=ans,roll=d,flex=r,rows=rows)
    for k,v in enumerate(rows):
        score=ans[k,:,:,0]
        ok=(score==0)&(ans[k,:,:,8]<2.)
        best=np.where(ok,r[None],99).min(1)
        print(a.who,v,best.tolist(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id');p.add_argument('--bank',default='set163');p.add_argument('--tag',default='figure177')
    p.add_argument('--side',default='Left',choices=SIDES)
    p.add_argument('--rows',type=int,nargs='+',default=[47889,47890,47891,47892,47893,47894])
    p.add_argument('--deg',type=float,nargs='+',default=[0.,16.,28.,36.,45.,55.,68.])
    p.add_argument('--extra',type=float,nargs='+',default=[0.,2.,4.,6.,8.,10.,13.,16.])
    p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    o=p.parse_args()
    torch.set_num_threads(2);set_num_threads(3)
    with threadpool_limits(1,user_api='blas'):
        for who in o.who:sweep2(ready(who,o.tag),o.rows,o)
