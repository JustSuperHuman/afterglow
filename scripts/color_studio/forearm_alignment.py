"""Share very large off-axis elbow twists with the humerus.

A tilted hinge is normal. When deep flexion also coincides with large
forearm roll in the same direction, the humerus can share the rotation.
Use the measured flexion plane, with a smooth return near extension.
"""
from studio import *
from grounded import subtree
from posture import around

def values(angle,pole,spin,roll,limits):
    # Angles in degrees in the neutral rig frame, independently for each side.
    a,b=np.abs(pole),np.abs(spin)
    same=(pole*spin>0.)
    load=step((angle-85.)/44.)*step((170.-angle)/12.)
    load*=step((102.-np.abs(roll))/47.)*step((154.-a)/41.)*step((180.-b)/26.)
    load*=same*step((a-38.)/49.)*step((b-39.)/51.)
    load*=step((.66*a+.34*b-48.)/58.)
    assist,open_=limits
    turn=np.sign(pole)*load*assist
    return turn,load*open_

def details(a,m,side):
    j=a.idx[side+'Arm'];k=a.idx[side+'ForeArm']
    x=a.axis(side+'ForeArm',side+'Hand')
    face=np.array([0.,0.,1.])
    R=relative(m,k,j);d=R@x
    return np.degrees(np.column_stack([np.arccos((d@x).clip(-1,1)),
            np.arctan2(d@np.cross(x,face),d@face),split_twist(R,x),
            split_twist(relative(m,j,a.idx[side+'Shoulder']),x)]))

def apply(a,m,limits):
    if limits is None:return m
    out=m.copy()
    for side in SIDES:
        j,k,l=[a.idx[side+k]for k in ('Arm','ForeArm','Hand')]
        u=norm(position(m[:,k],a.jp[k])-position(m[:,j],a.jp[j]))
        v=norm(position(m[:,l],a.jp[l])-position(m[:,k],a.jp[k]))
        ids=np.flatnonzero((u*v).sum(-1)<.088)
        if not len(ids):continue
        phi,extra=values(*details(a,m[ids],side).T,limits)
        q=np.flatnonzero(abs(phi)+abs(extra)>1.e-5)
        if not len(q):continue
        active=ids[q]
        A=position(m[active,j],a.jp[j])
        E=position(m[active,k],a.jp[k])
        axis=norm(np.cross(u[active],v[active]))
        move=orient(axis,-np.deg2rad(extra[q]))
        turn=orient(u[active],np.deg2rad(phi[q]))
        around(m,out,active,np.array([j]),turn,A,np.zeros_like(A))
        around(m,out,active,np.asarray(subtree(a,side+'ForeArm')),move,E,np.zeros_like(A))
    return out
