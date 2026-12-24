"""Keep rigid skin corrections faithful to an actor's gesture.

All distances are in millimetres, in a reflected upper-thorax frame.
These are solve-time targets, never required during playback or seeking.
"""
import numpy as np
from studio import W,position,SIDES
from cycle_eval import Reader

def trajectory(a,reader):
    joints=['Spine2','LeftForeArm','LeftHand','RightForeArm','RightHand']
    ids=[a.idx[k]for k in joints]
    start=np.asarray(ids)*16
    ix=(start[:,None]+np.arange(16)).ravel()
    blocks=[]
    for i in range(0,len(reader.store),5104):
        m=reader.store[i:i+5104,ix].astype(float).reshape(-1,len(ids),4,4).transpose(0,1,3,2)
        p=1000.*position(m,a.jp[ids])
        R=m[:,0,:3,:3]
        q=(p[:,1:]-p[:,:1])@R
        wrist=m[:,2::2,:3,0]
        x=q[:,::2];y=q[:,1::2]
        z=y+(wrist@R)*np.array([90.,-90.])[None,:,None]
        u=np.concatenate([x*.85,y*.66,z*.62],-1)
        u[:,1,::3]*=-1.
        blocks.append(u)
    return np.concatenate(blocks)

def target(a,bank,o):
    raw=Reader(a,o.reference)
    assert bank.frames==raw.frames
    d=trajectory(a,bank)-trajectory(a,raw)
    return d

def priorities(delta,prev,o):
    nxt=np.argsort(prev)
    curvature=delta[prev]+delta[nxt]-2.*delta
    g=np.linalg.norm(curvature.reshape(*delta.shape[:2],-1,3),axis=3).max(2)
    return np.maximum(g-o.threshold,0.)*o.peaks

def gradient(K,basis,rows,delta,prev,o):
    # Linear term for displacement, divided differences and curvature
    # measured relative to the uncorrected take. Include adjacent samples
    # where compact support has already ended.
    nxt=np.argsort(prev)
    cols=(rows[:,None]*2+np.arange(2)).ravel()
    L=2.*delta-delta[prev]-delta[nxt]
    A=2.*L-L[prev]-L[nxt]
    P=o.shift*o.offset*delta+o.speed*o.rate*L+o.acc*o.flow*A
    D=np.einsum('nskd,nsk->nsd',basis[:,:,:9],P[rows])
    h=(K[cols].T@D.reshape(-1,4)).ravel()
    return h

def report(delta,travel,prev):
    nxt=np.argsort(prev)
    def measure(v):
        x=v[prev]+v[nxt]-2.*v
        x=np.linalg.norm(x.reshape(-1,3,3),axis=-1)/np.array([.85,.66,.62])
        return np.percentile(x,[99.9,100],axis=0).round(2).tolist()
    print('extra acceleration, elbow wrist palm',measure(delta),'->',measure(delta+travel[:,:,:9]),flush=True)

def arguments(p):
    p.add_argument('--reference',default='dense0')
    for key,value in dict(flow=0.,rate=0.,offset=0.,peaks=0.,threshold=17.).items():
        p.add_argument('--'+key,type=float,default=value)
