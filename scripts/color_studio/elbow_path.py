"""Share a folded hinge load with the upper arm while preserving its length.

Estimate parallel smooth curves in the same mirrored coordinates as the
other arm supports. The first turns the skin and humerus about the shaft.
The second releases elbow compression. Only that one affects reach.
"""
from studio import *
from arm_local import weights,matrix,evaluate
from arm_field import read
from cycle_eval import Reader
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits
import argparse

def fit(a,o):
    X=np.load(W/'test'/o.bank/(a.who+'-x.npy')).astype(float)
    r=Reader(a,o.bank)
    prev=r.adjacent();nxt=np.argsort(prev)
    metric=weights()
    # Give more influence to both bone directions, humeral roll and the
    # hand's orientation than to what the opposite knee is doing.
    metric[:6]*=1.1;metric[6:9]*=1.48;metric[9:15]*=1.12;metric[30:]*=.84
    x=X*metric
    ids=np.arange(47881,47904)
    center=x[ids,0]
    radius=o.radius*np.interp(ids,[47881,47888,47892,47903],[.89,1.,1.,.86])
    K=matrix(x.reshape(-1,51),center,radius).toarray().reshape(len(x),2,-1)
    use=np.flatnonzero(K.max((1,2))>1.e-8)
    around=np.unique(np.r_[use,prev[use],nxt[use]])
    values=np.zeros((len(x),2))
    g=np.linalg.norm(np.cross(X[:,:,:3],X[:,:,3:6]),axis=-1)
    gain=g/np.sqrt(.026+g*g)
    phi,op=(o.male if a.who==PAIR[0]else o.female)
    h=np.interp(ids,[47881,47883,47886,47888,47890,47892,47894,47897,47900,47903],
          [.0,.148,.529,.86,1.,1.,.876,.513,.18,0.])
    w=1.0+5.*np.isin(ids,np.arange(47889,47894))
    def solve(goal,c,scale):
        y=np.deg2rad(goal)*h
        def residual(u):
            values[use]=c*np.tanh(K[use]@u/c)*scale[use]
            dist=(values[ids,0]-y)*w
            acc=values[prev[around]]+values[nxt[around]]-2.*values[around]
            speed=values[prev[around]]-values[around]
            return np.concatenate([dist*8.,acc.ravel()*o.acc,speed.ravel()*o.speed,values[use].ravel()*.54,u*o.ridge])
        u=least_squares(residual,np.zeros(len(ids)),bounds=(-3.,3.),ftol=1.e-8,max_nfev=18).x
        residual(u)
        d=np.rad2deg(values.copy())
        print('peak weight',abs(u).max().round(2),'speed/acc',abs(d-d[prev]).max().round(3),abs(d[prev]+d[nxt]-2.*d).max().round(3),
          'active',[(f,int((abs(d)>f).sum()))for f in [.05,.5,1.,3.,6.]],'curve',d[ids,0].round(2),flush=True)
        return u
    roll=solve(-phi,.898,np.ones_like(gain))
    release=solve(-op,.898,gain)
    # Both supports use matching kernels. The application reads a single
    # geometry neighbourhood and evaluates the calibrated paired entries.
    table=np.zeros((len(ids),4))
    table[:,0]=roll;table[:,1]=release
    plane=dict(metric=metric.tolist(),cap=.898,map=np.c_[table,radius,center].tolist())
    field=read(a,o.field);field['plane']=plane
    path=W/'work'/o.dest
    path.mkdir(exist_ok=True,parents=True)
    file=path/(a.who+'-arms.json')
    assert not file.exists()
    file.write_text(json.dumps(field,separators=(',',':')))
    np.savez(W/'metrics'/(a.who+'-'+o.dest+'-plane.npz'),rows=use,indices=around)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest');p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    p.add_argument('--field',default='reach156');p.add_argument('--bank',default='set178')
    p.add_argument('--male',type=float,nargs=2,default=[31.2,7.61])
    p.add_argument('--female',type=float,nargs=2,default=[34.,4.97])
    for k,x in dict(radius=.783,acc=12.1,speed=3.26,ridge=.31).items():p.add_argument('--'+k,type=float,default=x)
    o=p.parse_args()
    with threadpool_limits(1,user_api='blas'):
        for who in o.who:fit(Model(who,'pilotRig169',weld=False),o)
