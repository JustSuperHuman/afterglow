"""Exact edge pairs, clearance and derivatives at the moving forefoot."""
from legAstraQClose import *


def edges(f):
    return np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),1),axis=0)


def pair_mesh(a,left,right,shading=False):
    ids=np.r_[left,right]
    lut,f=graph(a,ids)
    i=len(left)
    group=[f[(f<i).all(1)],f[(f>=i).all(1)]]
    mesh=[Surface(a.p[ids],group[1-j],edges(group[j]))for j in range(2)]
    skin=Live(a,ids,normals=shading)
    return NS(a=a,ids=ids,split=i,mesh=mesh,f=f,skin=skin,raw=a.first[ids],bind=a.p[ids]*1.e3)


def crossings(rig,q):
    data=[]
    for surf in rig.mesh:
        h,t=record(np.ascontiguousarray(q,dtype='f'),surf.edges,surf.f,surf.nodes,6000)
        assert h.max()<6000
        i,j=np.nonzero(np.arange(t.shape[1])<h[:,None])
        x,y=t[i,j].T
        data.append(np.c_[i,surf.edges[x],surf.f[y]])
    return np.concatenate(data).astype(int)


def exact(rig,q):
    return np.bincount(crossings(rig,q)[:,0],minlength=len(q))


def feet(a,both=False):
    y=a.p[:,1]
    left=np.flatnonzero(mask(a,'Left')&(y<.23))
    right=np.flatnonzero(mask(a,'Right')&(y<.23))
    return pair_mesh(a,left,right,both)


def sample(a,rig,rows,width=.54):
    v=a.route
    y=upstream(a,a.raw.matrices(rows),v)
    x=arc.factors(a,y)*v.line['cross']['metric']
    t=centroid(a)
    K=np.maximum(0.,1.-size(x-t)/width)**4*(1.+4.*size(x-t)/width)
    cross=v.line['cross']
    L=np.asarray(cross['limit'])
    u=arc.out(a,y,cross)
    raw=np.arctanh(u/L)
    def replay(action):
        effort=L*np.tanh(raw+K[:,:,None]*(np.array(action)/L))
        m=surface(a,y,v,effort)
        c=coefficients(a,m)
        return m,c,rig.skin.pose(m,c)
    return replay


def probe(a):
    rig=feet(a,True)
    rows=np.arange(255692,255698)
    replay=sample(a,rig,rows)
    m,c,(q,n)=replay(np.zeros(5))
    print('source exact from unquantized',exact(rig,q),flush=True)
    Q=1.e3*q
    x=rig.split
    T=stations(a,m)
    ab=[]
    for j,r in enumerate(rows):
        # For the left surface point, signed distance to the right exterior.
        near,i=cKDTree(Q[j,x:]).query(Q[j,:x])
        i+=x
        direction=n[j,i]
        sep=np.einsum('ij,ij->i',direction,Q[j,:x]-Q[j,i])
        use=np.flatnonzero((near<8.)&(np.einsum('ij,ij->i',direction,n[j,:x])<-.35))
        if len(use):
            k=use[sep[use].argmin()]
            ab.append((j,k,i[k],direction[k]))
            print(r,'gap',round(float(sep[k]),3),'axis',np.round(direction[k],3),'bind mm',rig.bind[k].round(2),rig.bind[i[k]].round(2),flush=True)
    for trial in np.r_[np.diag([1.,1.,1.,0.,.01]),np.diag([-1.,0.,-1.,0.,-.01])]:
        if not trial.any():continue
        M,_,(new,NN)=replay(trial)
        delta=(new-q)*1.e3
        change=[delta[j,k]@axis for j,k,l,axis in ab]
        print('trial',trial,'clearance derivative',np.round(change,2),'toe',round(size(delta).max(),3),
           'station displacement',size(stations(a,M)-T)[:,0].max(0).round(3),'hits',exact(rig,new),flush=True)


if __name__=='__main__':
    a=open_set('mr-color')
    probe(a)
