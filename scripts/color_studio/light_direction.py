"""Measure the difference between skinned lighting normals and geometry.
Find persistent differences separately from the rare fold on a sharp crease.
"""
from studio import *
from quality import classify
from bend_view import ready
from film_check import motions
from setlist import programs
import argparse,collections,torch
def take_data(a,slate):
    names,m,w=motions(a,[slate])
    requested={q.slug for q in programs[a.who]}|{'switch','release'}
    ok=[j for j,x in enumerate(names) if x.split('/')[-2] in requested]
    assert len(ok)==840
    return m[ok],w[ok],np.array(names)[ok]
def geo(a):
    f=a.f
    p=a.p[f]
    zf,names=classify(a,p.mean(1))
    area=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)
    return f,zf,area,names
def stat(a,f,m,w,l):
    ids,g=np.unique(f,return_inverse=True)
    ix=torch.as_tensor(g.reshape(-1,3),device=DEFAULT_DEVICE).T.long()
    i,j,k=ix
    skin=Skin(a,ids)
    raw=a.first[f[:,0]]
    rows=[]
    for r in range(0,len(m),28):
        sl=slice(r,r+28)
        v,n=skin.evaluate(m[sl],w[sl])
        q=unit(torch.linalg.cross(v[:,j]-v[:,i],v[:,k]-v[:,i]))
        N=unit(n[:,i]+n[:,j]+n[:,k])
        rows.append(to_np((q*N).sum(-1)))
    C=np.concatenate(rows)
    A=np.rad2deg(np.arccos(np.clip(C,-1.,1.)))
    severity=A.max(0)
    hi=A.argmax(0)
    labels=np.where(severity>45.)[0]
    regions=np.searchsorted(np.asarray(a.offsets),raw,side='right')-1
    print('MATERIAL',collections.Counter(regions[labels].tolist()),'finest',float(severity.max()))
    return A
def summary(a,f,names,r,A,l):
    for i,t in enumerate(names):
        if not np.any(r==i+1):continue
        q=np.flatnonzero(r==i+1);u=A[:,q]
        best=np.max(u,axis=0);b=best.argmax()
        slots=np.rint((u>45).sum(0))
        print(t,len(q),'over45 points 55/65/75+ occurrences',int((best>45.).sum()),int(slots.sum()),*[int((u>d).sum())for d in (55,65,75)],'peak %.1f'%best.max(),l[u[:,b].argmax()])
        ix=q[np.argsort(-slots-(best/101.))[:3]]
        print('  peaks xyz',np.round(1000*a.p[f[ix]].mean(1)).astype(int).tolist(),a.first[f[ix,0]].tolist(),slots.max())
def run(o):
    torch.set_num_threads(4)
    a=ready(o.who,o.tag)
    f,z,area,names=geo(a)
    m,w,l=take_data(a,o.cap)
    use=(area>2.5e-6)&np.isin(z,[j+1 for j,g in enumerate(names)if g in o.groups])
    A=stat(a,f[use],m,w,l)
    summary(a,f[use],names,z[use],A,l)
    np.savez_compressed(W/'metrics'/(o.tag+'-'+o.who+'-'+o.cap+'-lighting.npz'),
               faces=np.flatnonzero(use),bad=(A>45.).sum(0),peak=A.max(0),worst=A.argmax(0),labels=l)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who');p.add_argument('tag')
    p.add_argument('--cap',default='staged19')
    p.add_argument('--groups',nargs='+',default=['wrist','fingers','shoulder','elbow','knee','ankle','hip'])
    run(p.parse_args())
