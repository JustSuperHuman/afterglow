"""Compare two rendered rig states with identical exercise timing."""
from studio import *
from light_direction import take_data
from bend_view import ready
from threadpoolctl import threadpool_limits
import torch,argparse,time

def report(o):
    who=o.who
    a,b=[ready(who,k)for k in (o.before,o.after)]
    m,k,x=take_data(a,o.source)
    t,v,g=take_data(b,o.target)
    assert np.array_equal(a.first,b.first)
    sel=np.flatnonzero((a.first>=a.offsets[1])&(a.first<a.offsets[4]))
    u=Skin(a,sel,normals=False)
    y=Skin(b,sel,normals=False)
    move=[]
    for i in range(0,len(m),12):
        s=slice(i,i+12)
        p=u.evaluate(m[s],k[s],False)[0]
        q=y.evaluate(t[s],v[s],False)[0]
        delta=(q-p).norm(dim=-1)*1000.
        move.append(to_np(torch.stack([delta.mean(1),delta.max(1).values,(delta>.45).sum(1),(delta>1.).sum(1)],1)))
    d=np.vstack(move)
    action=np.array([s.split('/')[-2]for s in g])
    for j in sorted(set(action)):
        z=d[action==j]
        print(who,j,'mean mm',float(z[:,0].mean().round(5)),'max mm',float(z[:,1].max().round(5)),'over .45/1 mm points',z[:,2:].max(0),'frames',np.sum(z[:,2:]>0,axis=0),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('who','before','after'):p.add_argument(key)
    p.add_argument('--source',default='staged34');p.add_argument('--target',default='fashion148')
    p.add_argument('--threads',type=int,default=5)
    o=p.parse_args()
    torch.set_num_threads(o.threads)
    with threadpool_limits(limits=1,user_api='blas'):report(o)

