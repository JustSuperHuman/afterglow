"""Pose-space distance and intentionally padded ankle / foot sweeps over all quarter clocks."""
from legAstraQProfile import *
from numba import njit


def centroid(a):
    m=upstream(a,a.raw.matrices(np.array([255694,255695])),a.route)
    return (arc.factors(a,m)[:,0].mean(0)*a.route.line['cross']['metric']).round(8)


def bounds(a,m):
    # Two skeleton-based checks overlap here, including the articulated toes.
    centers=[]
    g=guides(a.who)
    for s,k in zip(SIDES,(1.,-1.)):
        A=samples(*joints(a,m,s),k,g)
        j=a.idx[s+'ToeBase']
        off=np.array([[-33.*k,3.,34.],[-17.*k,4.,66.],[8.*k,5.,19.]])
        T=position(m[:,j,None],a.jp[j]+off*.001)*1.e3
        # The proximal thigh may also contact the opposing foot in a high curl.
        h=a.idx[s+'UpLeg']
        root=position(m[:,h],a.jp[h])*1.e3
        centers.append(np.concatenate([A,T,root[:,None]],1))
    radii=np.r_[np.array(g)[:,4],[36.,34.,33.,180.]]
    return centers,radii


@njit
def near(X,Y,radius):
    saved=np.full((len(X),5),1.e6)
    for k in range(len(X)):
        for i in range(24):
            for j in range(24):
                if (i<12 or i==23)and(j<12 or j==23):continue
                dx=X[k,i,0]-Y[k,j,0]
                dy=X[k,i,1]-Y[k,j,1]
                dz=X[k,i,2]-Y[k,j,2]
                d=np.sqrt(dx*dx+dy*dy+dz*dz)-radius[i]-radius[j]
                if i>=12 and i<23 and j>=12 and j<23:cat=0
                elif i>=12 and i<23:cat=1 if 6<=j<12 else 3
                else:cat=2 if 6<=i<12 else 4
                if d<saved[k,cat]:saved[k,cat]=d
    return saved


def sweep(a):
    begin=time.monotonic()
    v=a.route
    R=[];D=[];Q=[]
    t=centroid(a)
    for start in range(0,len(a.Q.store),1500):
        sl=slice(start,start+1500)
        m=a.Q.matrices(sl)
        (A,B),rad=bounds(a,m)
        R.append(near(A,B,rad))
        if a.who=='mr-color':
            p=upstream(a,a.raw.matrices(sl),v)
            x=arc.factors(a,p)*v.line['cross']['metric']
            D.append(size(x-t))
        if start%45000==0:print(a.who,start,round(time.monotonic()-begin,1),flush=True)
    d=np.concatenate(D) if len(D)else np.zeros((len(a.Q.store),2))
    r=np.concatenate(R)
    path=directory('Close',a.who)
    np.savez_compressed(path/'legAstraQClocks.npz',d=d,r=r,center=t)
    print('all minimum gaps',r.min(0).round(2),'at 255694-95',r[255694:255696].round(2),flush=True)
    for gap in [-12.,-6.,0.,8.,16.,24.,32.,42.,65.,81.]:
        print(' mm',gap,'count',np.sum(r<gap,0),np.sum(r.min(1)<gap),flush=True)
    if len(D):
        for width in [.21,.31,.39,.48,.54,.66,.74,.81,1.]:
            rr=np.flatnonzero(d.min(1)<width)
            print(' width',width,'count',(d<width).sum(0),'visits',
              [(int(x[0]),int(x[-1]))for x in np.split(rr,np.flatnonzero(np.diff(rr)>1)+1)][:8],flush=True)


if __name__=='__main__':
    for who in PAIR:
        a=open_set(who)
        sweep(a)
        del a
        gc.collect()
