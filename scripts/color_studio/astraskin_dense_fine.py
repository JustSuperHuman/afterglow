"""Resolve the small remaining laryngeal fold on a combined head turn and nod."""
from astraskin_dense_larynx import *

def fine(p,d0):
    gate=gate_for(p,47051,(15786,33722,27072,57118),weight=38.)
    A=gaussian(p.b,[-5.,1517.,78.],[16.,11.,14.])
    B=gaussian(p.b,[-20.,1494.,82.],[16.,11.,14.])
    high=norm(np.array([.19,.77,-.58]))
    low=norm(np.array([-.21,-.91,.49]))
    out=A[:,None]*high[None]+B[:,None]*low[None]
    return d0+arr(p,gate,.944*out)
def residual(p,d):
    x,y,z=p.b.T
    blend=step((y-1462.)/25.)*step((1553.-y)/26.)*step((z-26.)/24.)*step((76.-abs(x))/24.)
    return restore(p,d,threshold=.10,radius=5.4,steps=3,lock=[(33722,.17),(15786,.055),(53190,.21)],ridge=.000049,blend=blend)
def proof(p,d):
    stats=statistics(p,d)
    Q=alternate(p,d)
    u=values(p,[14915,15756,15786,15812,16065,18997,24797,27072,33270,33722,57118,57119,57120])
    for target in (True,False):
        ids,ix,near,ax=nearest(p,Q[u],target)
        print('jaw',target,list(zip(map(int,p.rows[u]),map(float,near.min(1).round(3)))),flush=True)
    scan_pairs(p,Q,[47049,47051,47053],'throat')
    return int(stats.sum())
def entry():
    u=argparse.ArgumentParser();u.add_argument('name');u.add_argument('--bake',action='store_true')
    args=u.parse_args()
    p=cases_front()
    with np.load(OUT/'throatA.npz')as z:
        assert np.array_equal(z['raw'],p.raw)
        d=z['d']
    goal=residual(p,fine(p,d))
    np.savez(OUT/'throatB.npz',d=goal,raw=p.raw)
    count=proof(p,goal)
    if not count and args.bake:
        a=ready('mr-color','shoot101')
        normals=normal_delta(a,p,goal)
        persist(a,p,goal,normals,args.name,'Throat')
if __name__=='__main__':entry()
