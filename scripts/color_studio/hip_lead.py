"""A modest pelvic lead on crossed steps. Recover both ankle anchors.
Use the original knee plane and distribute only the change in reach.
"""
import numpy as np
from stance import *
from studio import step

def drive(a,m,turn=.52,zrange=226.,start=58.,end=-281.,horizon=545.,extra=23.,margin=.83,twist=None):
    root=a.idx['Hips']
    R=m[:,root,:3,:3]
    left,right=[joints(a,m,side)[0]for side in SIDES]
    X,Y,Z=multiply(R.transpose(0,2,1),left[2]-right[2]).T
    near=step((start-X)/(start-end))
    depth=np.tanh(Z/zrange)
    wide=np.exp(-((Z/horizon)**4+(Y/431.)**4))
    angle=-turn*near*depth*wide if twist is None else twist
    take=np.flatnonzero(abs(angle)>1.e-6)
    if not len(take):return m
    P=position(m[take,root],a.jp[root])*1000.
    axis=R[take,:,1];theta=angle[take]
    # In horizontal projection the change in squared reach is a sinusoid.
    # Bound the extension smoothly before the knee straightens, including
    # the case in which the source leg is almost locked.
    damper=np.ones(len(take))
    for S in (left,right):
        h,k,f=S[:,take]
        r=h-P
        b=np.cross(axis,r)
        c=np.cross(b,axis)
        plus=dot(f-P,c)
        minus=dot(f-P,b)
        rise=(2.*((1.-np.cos(theta))*plus-np.sin(theta)*minus))
        maxLen=size(h-k)+size(k-f)
        slack=maxLen**2-dot(f-h,f-h)
        bound=np.maximum(.00002,margin*slack)
        ratio=np.maximum(rise,0.)/bound
        delta=2.*maxLen*extra
        neg=np.maximum(-rise,0.)/delta
        damper+=ratio**4+neg**4
    theta/=damper**.25
    rot=orient(axis,theta)
    out=m.copy()
    for idx in [root,*subtree(a,'CC_Base_Pelvis')]:
        out[take,idx,:3,:3]=rot@m[take,idx,:3,:3]
        out[take,idx,:3,3]=P*.001+multiply(rot,m[take,idx,:3,3]-P*.001)
    spine=a.idx['Spine']
    shift=position(out[take,root],a.jp[spine])-position(m[take,root],a.jp[spine])
    out[take[:,None],np.array(subtree(a,'Spine')),:3,3]+=shift[:,None]
    for side,S in zip(SIDES,(left,right)):
        h,k,f=S[:,take];H=P+multiply(rot,h-P)
        A=size(k-h);B=size(f-k)
        D=size(f-H)
        u=norm(f-H)
        pole=norm(k-h-u*dot(k-h,u)[:,None])
        x=(A*A+D*D-B*B)/(2*D)
        y=np.sqrt(np.maximum(0.,A*A-x*x))
        K=H+u*x[:,None]+pole*y[:,None]
        for name,q,d in [('UpLeg',shortest(k-h,K-H),H),('Leg',shortest(f-k,f-K),K)]:
            i=a.idx[side+name]
            out[take,i,:3,:3]=q@m[take,i,:3,:3]
            out[take,i,:3,3]=d*.001-out[take,i,:3,:3]@a.jp[i]
        err=size(position(out[take,i],a.head(side+'Foot'))*1000.-f)
        if err.max()>.002:raise ValueError((a.who,'ankle drift mm',err.max()))
    return out
