"""Pure Head extension limiter for Ms Color's separate skinned nape.

Angles refer to skinning transforms (identity in bind), not Euler channels.
A single rigid rotation through Head's current pivot updates all descendants.
"""
import numpy as np

def backward(R):
    """Sagittal extension in degrees about Head's own right axis."""
    return np.degrees(np.arctan2(R[...,1,2],R[...,1,1]))

def release(angle,onset=46.,limit=52.):
    """Smooth excess beyond onset. New angle rises toward limit, with no hard clamp."""
    t=np.maximum(0.,angle-onset)/(limit-onset)
    return (limit-onset)*t*(1.-1./np.sqrt(1.+t*t))

def amount(neck,head):
    R=np.swapaxes(neck,-1,-2)@head
    # Tilt further compresses one side of the upper nape. The vertical
    # component of Head's right axis stays invariant under the correction.
    # Its square keeps this bias smooth, symmetric and zero at neutral.
    return release(backward(R)+32.*R[...,1,0]**2)

def descendants(a):
    children={a.idx['Head']}
    num=0
    while num!=len(children):
        num=len(children)
        children.update(j for j,p in enumerate(a.parents) if p in children)
    return np.array(sorted(children))

def rotate(a,m,degrees):
    """Apply an exact positive X rotation in current Head space about its pivot."""
    out=m.copy()
    active=np.flatnonzero(np.abs(degrees)>1.e-9)
    if not len(active):return out
    H=a.idx['Head'];kids=descendants(a)
    angle=np.deg2rad(np.asarray(degrees)[active])
    c=np.cos(angle);s=np.sin(angle)
    h=m[active,H,:3,:3]
    pivot=h@a.jp[H]+m[active,H,:3,3]
    axis=h[:,:,0]/np.linalg.norm(h[:,:,0],axis=1)[:,None]
    cross=np.zeros_like(h)
    x,y,z=axis.T
    cross[:,2,1]=x;cross[:,1,2]=-x
    cross[:,0,2]=y;cross[:,2,0]=-y
    cross[:,1,0]=z;cross[:,0,1]=-z
    delta=np.eye(3)+s[:,None,None]*cross+(1.-c)[:,None,None]*(cross@cross)
    joints=m[np.ix_(active,kids)]
    joints[:,:,:3,:3]=delta[:,None]@joints[:,:,:3,:3]
    joints[:,:,:3,3]=(joints[:,:,:3,3]-pivot[:,None])@delta.swapaxes(1,2)+pivot[:,None]
    out[np.ix_(active,kids)]=joints
    return out

def apply(a,m):
    """Return corrected NxJx4x4 skinning transforms, preserving input and other actors."""
    if a.who!='ms-color':return m.copy()
    return rotate(a,m,amount(m[:,a.idx['Neck'],:3,:3],m[:,a.idx['Head'],:3,:3]))
