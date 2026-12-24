"""Quarter-clock replay of the original body and crossing adjustment, CPU only."""
from astraleg_densepack import *
from studio import position,PAIR
from stance import guides,joints,samples,size
from swivel import swivel,read_net
from posture import chain
from motion import helper_rotations
import step_arc as arc
import step_reach as swing
import stride_space as stride
from types import SimpleNamespace as NS
from scipy.spatial.distance import cdist
from body_check import classify
from batched_response import coefficients


def directory(tag,who=None):
    root=W/('legAstraQ'+tag)
    p=(root/who) if who else root
    p.mkdir(exist_ok=True,parents=True)
    return p


def controls(a):
    return NS(net=read_net(a,'swivel50'),line=stride.read(a,'line177'),trunk=dict(field='arc177'))


def upstream(a,m,v):
    return chain(a,stride.fit(a,swivel(a,m,v.net),v.line),v.trunk)


def surface(a,m,v,acts):
    return helper_rotations(a,swing.apply(a,arc.place(a,m,acts),v.line['swing']),a.profile)


def stations(a,m):
    ids=np.array([[a.idx[s+p]for p in ['UpLeg','Leg','Foot','ToeBase']]for s in SIDES])
    return position(m[:,ids],a.jp[ids])*1000.


def open_set(who):
    a=ready(who,'build203')
    a.Q=Reader(a,'setQ197')
    a.raw=Reader(a,'quarter0')
    a.route=controls(a)
    print(who,'build203',len(a.p),len(a.names),len(a.Q.spec['shapes']),len(a.Q.store),flush=True)
    return a


def adjacent(a):
    rr=np.arange(255682,255706)
    m,c=motion(a,a.Q,rr)
    v=a.route
    q=upstream(a,a.raw.matrices(rr),v)
    act=arc.out(a,q,v.line['cross'])
    b=surface(a,q,v,act)
    print(a.Q.name(rr[12]),'replay error in mm',abs(stations(a,b)-stations(a,m)).max(),flush=True)
    ids=np.flatnonzero((mask(a,'Left')|mask(a,'Right'))&(a.p[:,1]<.213))
    live=Live(a,ids)
    S=live.pose(m,c)*1.e3
    left=a.p[ids,0]>0.
    low=np.c_[S[:,left,1].min(1),S[:,~left,1].min(1)]
    legs=stations(a,m)
    dist=legs[:,0,3]-legs[:,1,2]
    x=arc.factors(a,q)*np.asarray(v.line['cross']['metric'])
    d=np.linalg.norm(x[:,0]-x[12:14,0].mean(0),axis=-1)
    for i,k in enumerate(rr):
        print(k, 'floor',np.round(low[i],2),'leftToe-rightAnkle',np.round(dist[i],2),
            'L/R',np.round((act[i]*[1,1,1,57.296,57.296]).ravel(),2),
            'metric',round(d[i],3),flush=True)
    print('joints, bind mm')
    for j in ['UpLeg','Leg','Foot','ToeBase']:
        print(j,*[np.round(a.jp[a.idx[s+j]]*1.e3,2)for s in SIDES])


if __name__=='__main__':
    for who in PAIR:
        a=open_set(who)
        adjacent(a)
        del a
        gc.collect()
