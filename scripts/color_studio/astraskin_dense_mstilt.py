"""Calibrate a slight side-tilt bias against the local folds inside Ms Color's Head."""
from astraskin_dense_mscheck import *
from astraskin_dense_mslimit import release
import argparse
def near(a,k,r,whole=False):
    ids,f=headpatch(a,k,high=1584.5,width=49.,zmax=15.,low=1563.)
    b=k.p[ids]*1.e3
    s=Surface(b,f)
    print('local mesh',len(b),len(f),flush=True)
    joint=a.idx['Head'];other=a.idx['Neck']
    R=np.load(OUT/'studio47-posterior.npz')['bank'][:,1]
    P=backward(R);tilt=R[:,1,0]**2
    active=np.flatnonzero((P+55.*tilt>46.)&(P+55.*tilt<66.))
    limits=(0.,20.,26.,32.,36.,40.,45.,50.)
    if whole:
        active=np.arange(len(R))
        limits=(32.,)
    start=last=time.monotonic()
    results=[]
    for i in range(0,len(active),124):
        rows=active[i:i+124]
        m=r.matrices(rows)
        m=a.canonical(m,'Spine2')
        values=[]
        for limit in limits:
            d=release(P[rows]+limit*tilt[rows])
            allowed=rotate(a,m,d)
            values.append(s.count(k.evaluate(allowed,ids)*1.e3))
        results.append(np.stack(values,1))
        if time.monotonic()-last>20.:
            last=time.monotonic()
            print('progress',i,len(active),round(last-start,1),flush=True)
    hit=np.vstack(results)
    for j,l in enumerate(limits):
        rows=active[hit[:,j]>0]
        print(l,'checked',len(hit),'failed',len(rows),'peak',hit[:,j].max(),'rows',runs(rows)[:20],flush=True)
    return hit
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--all',action='store_true')
    opt=p.parse_args()
    a,k,r=ready_ms()
    near(a,k,r,opt.all)
