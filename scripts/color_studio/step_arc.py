"""Residual two-leg adjustment for crossing strides.

The corrected leg is a rigid triangle. The upper and lower rotations share
the updated knee pivot. Heading changes turn the whole shoe
around its ankle, preserving heel and toe height.
"""
from stride_space import measure,read
from posture import around
from stance import *
from studio import step

def factors(a,m):
    x,_=measure(a,m)
    # The rig may lean during a kick. Define 'up' in the pelvis frame too.
    Y=m[:,a.idx['Hips'],1,:3]
    g=Y[:,None,:]*np.array([[1.,1.,1.],[-1.,1.,1.]])[None]
    return np.concatenate([x,g],axis=-1)
def out(a,m,rule):
    from arm_local import matrix
    x=factors(a,m)
    rows=np.asarray(rule['table'])
    C=matrix(x.reshape(-1,x.shape[-1])*rule['metric'],rows[:,6:],rows[:,5])
    raw=(C@rows[:,:5]).reshape(*x.shape[:2],5)
    return np.asarray(rule['limit'])*np.tanh(raw)

def lift(P,B,side,action):
    h,k,f=P
    sign=1.-2.*side
    dx,y,dz,turn,yaw=action.T
    move=(B[:,:,0]*(sign*dx)[:,None]+B[:,:,2]*dz[:,None])
    move[:,1]=np.maximum(y,0.)
    upper=k-h;lower=f-k
    D=f-h;u=norm(D)
    a=size(upper);b=size(lower)
    c=dot(upper,u)
    side0=upper-c[:,None]*u
    arm=size(side0)
    move*=step((arm-4.)/34.)[:,None]
    # Maximum allowable squared extension goes to zero at full lock.
    # The same non-negative gain multiplies the three displacement axes.
    slack=np.maximum(.001,.91*((a+b)**2-dot(D,D)))
    cost=2.*dot(move,D)+dot(move,move)
    gain=1./np.sqrt(1.+(np.maximum(cost,0.)/slack)**2)
    move*=gain[:,None]
    d=D+move
    u1=norm(d)
    F=size(d).clip(1.e-5)
    c1=(F*F+a*a-b*b)/(2.*F)
    arc=np.sqrt(np.maximum(0.,a*a-c1*c1))
    A=shortest(D,d)
    R=orient(u1,sign*turn)@A
    pole=multiply(R,side0)/arm.clip(1.e-8)[:,None]
    new=c1[:,None]*u1+arc[:,None]*pole
    # With no change in reach, keep the unmodified pole length, including
    # a mathematically straight knee.
    still=(dot(move,move)<1.e-14)
    if still.any():new[still]=multiply(R[still],upper[still])
    tilt=shortest(multiply(R,upper),new)@R
    shin=shortest(multiply(R,lower),d-new)@R
    ankle=orient(np.array([0.,1.,0.]),sign*yaw)
    return move,h+new,tilt,shin,ankle

def place(a,m,effort):
    out=m.copy()
    for i,s in enumerate(SIDES):
        do=np.max(abs(effort[:,i])*[.01,.01,.01,1.,1.],1)>1.e-7
        ids=np.flatnonzero(do)
        if not len(ids):continue
        x=m[ids]
        P,_=joints(a,x,s)
        h,k,f=P
        shift,K,A,B,F=lift(P,x[:,a.idx['Hips'],:3,:3],i,effort[ids,i])
        around(m,out,ids,np.array([a.idx[s+'UpLeg']]),A,h*.001,np.zeros_like(h))
        around(m,out,ids,np.array([a.idx[s+'Leg']]),B,k*.001,(K-k)*.001)
        around(m,out,ids,np.array(subtree(a,s+'Foot')),F,f*.001,shift*.001)
    return out
def cross(a,m,rule):
    if not rule:return m
    if isinstance(rule,str):rule=read(a,rule)['cross']
    return place(a,m,out(a,m,rule))

