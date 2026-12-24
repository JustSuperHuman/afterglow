"""Articulated fingertip pads for pinches, calibrated in a mirrored palm frame."""
from hands import joint_ids,inputs,adjusted,articulate
from studio import quat,norm,rotvec
import numpy as np
from color_skin import quat_mat

def fit_pads(a,side,digit=0):
    # Fit the soft pad radii, centres and joint anchors in the bind pose.
    raw=a.first
    major=a.J[raw][np.arange(len(raw)),a.W[raw].argmax(1)]
    mirror=np.array([1. if side=='Left'else -1.,1.,1.])
    pose=1000.*(a.p-a.head(side+'Hand'))*mirror
    joints=joint_ids(a,side)[[digit,4]]
    anchors=1000.*(a.jp[joints]-a.head(side+'Hand'))*mirror
    balls=[]
    for group in range(2):
        cloud=pose[np.isin(major,joints[group])]
        scale=(anchors[group,2,0]-anchors[group,0,0])/(80.7 if group else 75.2)
        sizes=[(4,79.),(4,89.),(4,99.),(5,111.),(5,119.),(5,126.),(5,132.)] if group else [(0,111.),(0,123.),(0,135.),(0,145.),(1,155.),(1,164.),(1,174.),(2,183.),(2,192.),(2,200.)]
        for level,location in sizes:
            x=anchors[group,0,0]+(location-(26.5 if group else 105.7))*scale
            if digit and group==0 and level==2 and location==200.:
                x=min(x,cloud[:,0].max()-3.1*scale)
            band=cloud[abs(cloud[:,0]-x)<=2.6*scale,1:]
            if not len(band):
                raise ValueError((a.who,side,digit,location,x))
            center=.5*(np.max(band,0)+np.min(band,0))
            y,z=np.ptp(band,axis=0)*.50
            r=.5*(y+z)
            if location in (200.,132.):r=cloud[:,0].max()-x
            p=np.r_[x,center]-anchors[group,level%3]
            balls.append([level,*p,r,y,z])
    return [*anchors.reshape(6,3).tolist(),*np.round(balls,5).tolist()]

def dot(a,b):return np.sum(a*b,axis=-1)
def length(v):return np.sqrt(dot(v,v).clip(1.e-10))

def pads(v,profile,slack=.55,turn=.068,t=.47,rounds=4,stretch=.77):
    points=np.array(profile[6:])
    p=np.array(profile[:6]).reshape(2,3,3)
    j=points[:,0].astype(int)
    thumb=(j>=3)
    u=v[:,[0,4]].reshape(-1,6,3)
    q=norm(np.concatenate((np.sqrt((1.-dot(u,u)).clip(.0001))[:,:,None],u),axis=-1))
    R=quat_mat(q)
    I=np.broadcast_to(np.eye(3),R[:,0].shape)
    n=len(v)
    first=None
    for k in range(rounds):
        base=[];r=[]
        for digit in range(2):
            parent=I;o=np.broadcast_to(p[digit,0],(n,3))
            for level in range(3):
                if level:
                    o=o+parent@(p[digit,level]-p[digit,level-1])
                parent=parent@R[:,digit*3+level]
                r.append(parent);base.append(o)
        g=np.stack(r,axis=1);body=np.stack(base,axis=1)
        C=body[:,j]+(g[:,j]@points[None,:,1:4,None])[...,0]
        vec=C[:,thumb,None]-C[:,None,~thumb]
        mag=length(vec)
        normal=vec/mag[...,None]
        radii=points[:,4:7]
        def half(ids,rot):
            radius=radii[ids]
            ell=length(np.einsum('bnmd,bnmda->bnma',normal,rot)*radius)
            return (1.-stretch)*radius[...,0]+stretch*ell
        gap=mag-half((thumb,None),g[:,j[thumb],None])-half((None,~thumb),g[:,None,j[~thumb]])
        closest=np.min(gap,axis=(1,2))
        mix=np.exp((closest[:,None,None]-gap)/t)
        weight=mix.sum((1,2))
        gap=closest-t*np.log(weight)
        if first is None:first=gap.copy()
        x=(slack-gap).clip(0.)
        x=x*x/(x+.36)
        result=[]
        for level in range(3):
            arm=C[:,thumb]-body[:,3+level,None]
            active=(j[thumb]>=3+level)
            N=(normal*mix[...,None]).sum(2)/weight[:,None,None]
            grad=np.cross(arm,N)
            result.append(grad[:,active].sum(1))
        grad=np.stack(result,axis=1)
        metric=np.array([.61,1.18,1.03])
        power=(dot(grad,grad)*metric).sum(1)+16.**2
        diff=grad*(x/power)[:,None,None]*metric[None,:,None]
        # Compute local incremental rotation from the palm-space gradient.
        amp=length(diff)/turn
        diff*=((np.tanh(amp)/amp)[...,None])
        local=(g[:,3:].swapaxes(-1,-2)@diff[...,None])[...,0]
        R[:,3:]=R[:,3:]@rotvec(local)
    result=v.copy()
    affected=first<slack
    result[affected,4]=quat(R[affected,3:])[...,1:]
    return result,first,gap
