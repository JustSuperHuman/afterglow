"""Compensate for compressing folds in the soft surface under a tucked chin."""
from astraskin_dense_throat import *
from copy import copy

def values(p,rows):
    return np.flatnonzero(np.isin(p.rows,rows))
def scan_pairs(p,q,rows,name):
    a,b,c=p.b.T
    r=copy(p)
    if name=='upper':
        r.src=(b>1552)&(b<1597)&(c>89)&(abs(a)<67)
        r.dst=(b>1476)&(b<1547)&(c>33)&(abs(a)<78)
    else:
        r.src=(b>1512)&(b<1551)&(c>36)&(abs(a)<67)
        r.dst=(b>1449)&(b<1504)&(c>41)&(abs(a)<72)
    use=values(p,rows)
    for direction in [True,False]:
        v=q[use]
        ids,ix,near,ax=nearest(r,v,direction)
        print(name,direction)
        for j,l in enumerate(use):
            i=np.argmin(near[j])
            g=near[j,i]
            first=ids[i]
            point=v[j,first]
            face=point-ax[j,i]*g
            second=ix[np.argmin(length(v[j,ix]-face))]
            axis=np.linalg.solve(p.R[l,first],ax[j,i])
            other=np.linalg.solve(p.R[l,second],-ax[j,i])
            print(p.rows[l],round(float(g),2),'source',np.rint(p.b[first]).astype(int).tolist(),
                  'push',axis.round(2),'destination',np.rint(p.b[second]).astype(int).tolist(),'push',other.round(2))
def shape(p,base=None,outer=5.2):
    if base is None:
        with np.load(OUT/'front-seeds.npz') as z:base=z['lower']*6.2+z['upper']*7.4
    a,b,c=p.b.T
    g=gate_for(p,27072,(15786,33722,47052))
    T,L=outlines(p)
    f=gaussian(p.b,[37.,1523.,57.],[18.,20.,20.])*T
    axis=norm(np.array([-.36,-.63,-.67]))
    return base+arr(p,g,f[:,None]*axis[None]*outer)
def anterior(p,d,mode):
    if mode==0:return d
    ref=[(33722,.17),(15786,.055),(53190,.21)]
    x,y,z=p.b.T
    blend=step((y-1462.)/25.)*step((1553.-y)/26.)*step((z-26.)/24.)*step((76.-abs(x))/24.)
    return restore(p,d,threshold=.105,radius=5.4,steps=4,lock=ref,ridge=.000049,blend=blend)
if __name__=='__main__':
    p=cases_front()
    seed=shape(p)
    d=anterior(p,seed,1)
    assess(p,d)
    q=alternate(p,d)
    scan_pairs(p,q,[47047,47051,47055,47058],'throat')
    scan_pairs(p,q,[27072,27073,27074,27075],'upper')
    np.savez(OUT/'throatA.npz',d=d,seed=seed,raw=p.raw)
