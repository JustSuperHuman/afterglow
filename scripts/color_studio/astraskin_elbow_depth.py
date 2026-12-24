"""Material bounds and signed opposing-surface depth within the elbow."""
from astraskin_elbow_bank import *
from closest import evaluate as nearest_surface

def measures(p,q,rows):
    out=np.zeros((len(q),2))
    location=np.zeros((len(q),2,2,3))
    for part,sign in enumerate([1.,-1.]):
        s=sign*p.offset[:,0]
        surf=Surface(p.b,p.f[(s[p.f]<-7.).all(1)])
        use=np.flatnonzero((s>17.)&(s<135.))
        ids=np.unique(surf.f)
        test=q[:,use]
        data=nearest_surface(q,surf.f,surf.nodes,test)
        for j in range(len(q)):
            active=data[j,:,0]<0.
            dist=data[j,active,0]
            if not len(dist):continue
            pt=test[j,active]-data[j,active,1:]*dist[:,None]
            other=ids[cKDTree(q[j,ids]).query(pt)[1]]
            ok=(s[other]<-15.)&(s[other]>-145.)
            if not ok.any():continue
            weight=-dist*ok
            i=weight.argmax()
            out[j,part]=weight[i]
            location[j,part]=p.offset[[use[active][i],other[i]]]
    return out,location

def active(p):
    rows=p.risk
    if not len(rows):return
    block=Poses(p,np.arange(p.n))
    q,n,_=block.transform(rows,fast=True)
    result,where=measures(p,q,rows)
    vec=-p.T[rows,:,2]
    plane=np.rad2deg(np.arctan2(vec[:,1],vec[:,2]))
    surf=Surface(p.b,p.f)
    c=surf.count(q)
    print(p.name,flush=True)
    for k,row in enumerate(rows):
        if p.span[p.rows==row].max()<20.:continue
        keys=[x.replace('Response'+p.side+'Elbow','')for x in p.names if x.startswith('Response')]
        shape=p.F[row,[x.startswith('Response')for x in p.names]]
        print(row,'deg',round(float(p.theta[row]),1),'plane',round(float(plane[k]),2),'cuts',int(c[k]),
              'mm',result[k].round(2),'at',where[k,result[k].argmax(),:,0].round(1),'response',shape.round(2),flush=True)
    np.savez(OUT/f'{p.name}-depth.npz',rows=rows,where=where,depth=result,aperture=plane)
if __name__=='__main__':
    for actor in PAIR:
        for side in SIDES:
            active(read(actor,side))
