"""Pelvis, lumbar and upper-back coordination in imported motion.
Resolve large folds around the line through both hip sockets. The foot
anchors, knee path and hand/finger angles are unchanged.
"""
import numpy as np
from studio import SIDES,position,relative,norm,orient,step
from shoulder_path import multiply,dot,size
from grounded import subtree

def ease(x,w):
    z=np.clip(x,0.,w)
    return np.maximum(x-w,0.)+z*z/(2.*w)
def angle(u):
    return np.rad2deg(np.arctan2(u[:,2],u[:,1]))
def mixed(x,y,w):
    # Cubic blend at a tie avoids switching support abruptly between legs.
    q=np.maximum(w-abs(x-y),0.)
    return np.maximum(x,y)+q*q/(4.*w)
def above(x,y):
    return np.maximum(x,y)
def balance(a,m,high=119.,spread=52.,sacral=107.,flex=68.,hip=29.,
            lumbar=27.,rounding=18.,handoff=.31,tilt=69.,mid=21.,rot=0.,posterior=1.,
            start=0.,scale=1.,share=0.,neck=0.,hinge=None,field=None):
    if field is not None:
        from trunk_field import derive
        return derive(a,m,field)
    if hinge is not None:
        from hinge_back import flex
        return flex(a,m,**hinge)
    root=a.idx['Hips']
    B=m[:,root,:3,:3]
    d=relative(m,a.idx['Spine2'],root)[:,:,1]
    s=relative(m,a.idx['Spine'],root)[:,:,1]
    pitch=angle(d)
    local=angle(s)
    # A wide knee passes around the ribcage. Include the sideways lean
    # of the trunk, since equal leg pitches may have very different ranges.
    overlap=[];joint=[]
    for side,sgn in zip(SIDES,(1.,-1.)):
        u=-relative(m,a.idx[side+'UpLeg'],root)[:,:,1]
        elev=np.rad2deg(np.arctan2(u[:,2],-u[:,1]))
        plane=step((u[:,2]+.05)/.29)*step((.96-abs(u[:,0]))/.23)
        delta=sgn*(u[:,0]-d[:,0])
        wide=ease(delta-.053,.171)
        ratio=ease(abs(u[:,0])-.12,.22)
        overlap.append((elev+pitch-high-spread*wide)*plane-(1.-plane)*24.)
        joint.append((elev-sacral-33.*ratio)*plane-(1.-plane)*38.)
    pinch=mixed(*overlap,8.)
    thigh=mixed(*joint,6.)
    # Share flexion with the hips where clearance is available. In a
    # high kick the pelvis tips in the other direction to help the thigh.
    bend=ease(pinch+rounding*.48,rounding)
    bend=above(bend,ease(pitch-flex-hip+9.,18.))
    bend=above(bend,ease(thigh-hip+7.,14.))
    bend=np.minimum(bend,tilt)
    anterior=above(ease(pitch-bend-flex+5.,13.),ease(local-bend-lumbar+4.,16.)*.68)
    backward=ease(thigh+4.,14.)*posterior
    offset=hip*np.tanh((anterior-backward)/hip)
    # Alternate, shared fold. Load the pelvic rotation only during a
    # forward fold or deep thigh raise, then distribute lumbar curvature.
    if share:
        offset-=share*bend*step((thigh+14.)/29.)
        offset=hip*np.tanh(offset/hip)
    if rot:offset=hip*np.tanh((offset-rot*step(bend/22.))/hip)
    if start:bend=ease(bend,start)
    bend=bend*scale
    # Avoid introducing lumbar hyperextension to correct a single high
    # thigh. Share the reduction across the thoracic segments.
    raw=local-offset-bend
    outward=ease(raw-lumbar+6.,14.)
    inward=ease(-raw-7.,11.)*step(bend/16.)
    first=(bend+outward-inward*handoff)
    extra=mid*np.tanh((first-bend)/mid)
    return offset,-bend-extra,-bend-.47*extra,-bend

def around(src,out,rows,ix,R,center,move):
    # Apply an absolute world-space rotation to a contiguous part of FK.
    z=src[rows[:,None],ix]
    z[:,:,:3,:3]=R[:,None]@z[:,:,:3,:3]
    z[:,:,:3,3]=center[:,None]+move[:,None]+(z[:,:,:3,3]-center[:,None])@R.transpose(0,2,1)
    out[rows[:,None],ix]=z
def chain(a,m,settings,trace=False):
    angles=balance(a,m,**settings) if isinstance(settings,dict) else settings
    rows=np.where(np.maximum.reduce([abs(z)for z in angles])>.00001)[0]
    if not len(rows):return m
    if trace:
        print('posture',len(rows),'rotation ranges',np.array([np.percentile(v[rows],[0,10,90,100])for v in angles]).round(2).tolist(),flush=True)
    y=m.copy()
    controls=['Hips','Spine','Spine1','Spine2']
    root=a.idx['Hips']
    l,r=(position(m[rows,a.idx[side+'UpLeg']],a.head(side+'UpLeg')) for side in SIDES)
    pivot=(l+r)*.5
    axis=norm(l-r)
    for j,(theta,name) in enumerate(zip(angles,controls)):
        u=a.idx[name]
        ids=([root]+list(subtree(a,'CC_Base_Pelvis')))if not j else ([u]if j<3 else subtree(a,name))
        if j==0:origin=pivot;shift=np.zeros_like(origin)
        else:
            origin=position(m[rows,u],a.jp[u])
            shift=position(y[rows,a.parents[u]],a.jp[u])-origin
        R=orient(axis,np.deg2rad(theta[rows]))
        around(m,y,rows,np.array(ids),R,origin,shift)
    if len(angles)>4:
        from hinge_back import recover
        return recover(a,m,y,rows,axis,angles)
    return y
