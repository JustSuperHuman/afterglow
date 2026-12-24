"""Smooth breathing room between each thigh and a forward-flexed torso.
All controls are relative to the line of the hip sockets. Redistribute
spine curves before lifting the chest, keep a useful reach to the floor.
"""
from posture import *
def smoothmax(x,y,w=9.):
    return np.maximum(x,y)+np.maximum(w-abs(x-y),0.)**2/(4.*w)
def limiter(x,hi,start):
    u=np.maximum(x-start,0.)
    return x-u+(hi-start)*np.tanh(u/(hi-start))
def arc(u):
    # Angle in the anterior sagittal half-plane, regularized near the
    # lateral pole. Only positive flexion is relevant to clearance.
    y=u[:,1];z=u[:,2]
    front=.132+ease(z-.074,.116)
    a=np.rad2deg(np.arctan2(y,front))+90.
    return a*(1.-(1.-step((z+.26)/.60))*(1.-step((y-.06)/.59)))
def flex(a,m,high=131.,spread=45.,hip=83.,pelvic=44.,lever=1.14,limit=30.,
         spring=.65,lumbar=26.,shift=.35,handoff=.29,arc1=.73,adj=.0,
         middle=26.,lower=16.,counter=.58,reach=.67,neck=.50,
         soften=27.,maxrot=55.,swing=1.,side=.0):
    root=a.idx['Hips'];idx=a.idx
    d=relative(m,idx['Spine2'],root)[:,:,1]
    s=relative(m,idx['Spine'],root)[:,:,1]
    pitch=arc(d*[1.,-1.,1.])
    local=arc(s*[1.,-1.,1.])
    overlap=[];joint=[]
    for sign,arm in zip((1.,-1.),SIDES):
        u=-relative(m,idx[arm+'UpLeg'],root)[:,:,1]
        elev=arc(u)
        delta=sign*(u[:,0]-d[:,0]*.84)
        wide=ease(delta-.036,.24)
        ratio=ease(abs(u[:,0])-.11,.23)
        overlap.append(elev+pitch-high-spread*wide)
        joint.append(elev-hip-32.*ratio)
    pinch=smoothmax(*overlap)
    thigh=smoothmax(*joint)
    fused=ease(pinch+soften*.40,soften)
    bend=limiter(fused*spring,limit,.32*limit)
    back=ease(thigh+6.,23.)*lever
    front=ease(local-bend-lumbar+4.,16.)*shift
    off=pelvic*np.tanh((front-back)/pelvic)
    # Keep lumbar curvature continuous while satisfying the two constraints.
    local=angle(s)
    raw=local-off-bend
    first=ease(raw-lumbar+7.,18.)-ease(-raw-lower+5.,17.)*handoff
    base=bend+middle*np.tanh(first/middle)
    curb=limiter(base+adj*ease(fused-bend,8.),maxrot,maxrot*.63)
    mid=arc1*curb+(1.-arc1)*bend
    # A fraction of the upper spine turn is restored at each shoulder.
    return off,-curb,-mid,-bend,-bend*(1.-neck),-bend*(1.-counter),-bend*(1.-reach)

def recover(a,m,out,rows,axis,angles):
    if len(angles)==4:return out
    for j,controls in enumerate((['Neck'],[k+'Arm' for k in SIDES],[k+'Hand'for k in SIDES])):
        R=orient(axis,np.deg2rad(angles[4+j][rows]))
        for name in controls:
            u=a.idx[name]
            pos=position(m[rows,u],a.jp[u])
            shift=position(out[rows,a.parents[u]],a.jp[u])-pos
            around(m,out,rows,np.asarray(subtree(a,name)),R,pos,shift)
    return out
