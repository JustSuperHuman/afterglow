"""Retain the surface cross-sections but line them up with the actual hinge centres.
All distances in these longitudinal offsets are millimetres in character coordinates.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from studio import Model,W,PAIR,norm,step
from clay import vertex_normals

def profile(values, knots, offsets):
    return CubicSpline(knots,offsets,bc_type='clamped')(np.clip(values*1000,knots[0],knots[-1]))*.001

def center_field(a):
    x,y,z=a.p.T
    arm=np.abs(x)
    vy=np.zeros_like(x); vz=vy.copy(); vx=vy.copy()
    female=a.who=='ms-color'
    # Preserve the clavicle, shoulder socket, wrist and the knuckle arc. The B-spline
    # moves whole sections so a circular section stays circular after re-alignment.
    for sign in (-1,1):
        left=sign==1
        def curve(axis,knots,vals):return profile(axis,knots,vals)*(x*sign>0)
        if female:
            ax=[191,264,353,443,480,550,628,694,721]
            dy=[0,5,10,12,10,5,-1,-1,0] if left else [0,5,10,10,6,1,-4,-3,0]
            dz=[0,8,22,28,29,23,13,2,0] if left else [0,8,22,27,26,20,12,2,0]
            ky=[98,178,260,362,433,485,542,615,716,785,849]
            kz=[0,2,14,32,45,46,35,15,2,0,0]
            kx=[0,1,-1,-3,-1,3,5,3,1,0,0]
        else:
            ax=[197,276,364,449,493,581,660,728,758]
            dy=[0,6,14,17,17,13,7,0,0] if left else [0,7,15,18,17,13,7,0,0]
            dz=[0,-2,-5,-9,-10,-6,-1,0,0] if left else [0,1,3,3,2,1,1,0,0]
            ky=[100,190,270,340,423,492,548,626,697,792,855]
            kz=[0,1,2,1,-8,-18,-22,-18,-9,-2,0] if left else [0,1,3,3,-3,-12,-15,-12,-7,-1,0]
            kx=[0,1,1,1,2,4,5,3,0,0,0] if left else [0,1,1,1,2,1,0,0,0,0,0]
        mask=step((y-a.hh+.245)/.106)
        vy+=curve(arm,ax,dy)*mask
        vz+=curve(arm,ax,dz)*mask
        # Near the pelvis the two sides join. Only lateral offsets need a taper there.
        vx+=sign*curve(y,ky,kx)*step(arm/.032)
        vz+=curve(y,ky,kz)
    return np.stack([vx,vy,vz],axis=1)

def align(a):
    from rest import rest_positions
    import hashlib
    from pathlib import Path
    base=a.p
    key=hashlib.sha256()
    for path in [Path(__file__),Path(__file__).with_name('rest.py')]:key.update(path.read_bytes())
    key.update(base.tobytes())
    cache=W/'work'/f'{a.who}-neutral-{key.hexdigest()[:14]}.npy'
    if cache.exists():
        rest=np.load(cache)
    else:
        rest=rest_positions(a,center_field(a))
        np.save(cache,rest)
    delta=rest-base
    n0=vertex_normals(base,a.f)
    n1=vertex_normals(rest,a.f)
    N=a.N.copy()
    active=np.linalg.norm(n0-n1,axis=1)>1.e-8
    k=active[a.welded]
    N[k]=norm(N[k]+(n1-n0)[a.welded[k]])
    repaired=((np.sum(n0*n1,axis=1)<.93)&active)[a.welded]
    N[repaired]=n1[a.welded[repaired]]
    a.N=N
    a.P=a.P+delta[a.welded]
    a.p=a.P[a.first]
    a.length=np.linalg.norm(a.p[a.edges[:,0]]-a.p[a.edges[:,1]],axis=1)
    return a

def views(a):
    from clay import render
    import cv2
    out=[]
    for new in (False,True):
        if new:align(a)
        m=a.p[a.f].mean(1)
        strips=[]
        for s in (1,-1):
            for where in ('leg','arm'):
                if where=='leg':
                    use=(m[:,0]*s>.001)&(m[:,1]<a.hy+.03)
                    mid=a.head(('Left' if s>0 else 'Right')+'Leg')
                    view=np.array([s,0.,0.])
                    up=np.array([0.,1.,0.])
                    span=.97
                    radius=.406
                else:
                    use=(m[:,0]*s>.180)&(m[:,1]>1.197)
                    mid=a.head(('Left' if s>0 else 'Right')+'ForeArm')
                    view=np.array([0.,-1.,0.])
                    up=np.array([-s,0.,0.])
                    span=.60
                    radius=.235
                sz=824
                image=render(a.p,a.N[a.first],a.f[use],np.zeros(use.sum()),mid,view,up,span,sz)
                color=(83,226,251)
                o=sz//2
                cv2.line(image,(o,o-int(sz*radius/span)),(o,o+int(sz*radius/span)),color,1,cv2.LINE_AA)
                cv2.circle(image,(o,o),int(sz*.007/span),color,2,cv2.LINE_AA)
                strips.append(image[:,o-193:o+193])
        out.append(np.hstack(strips))
    cv2.imwrite(str(W/'review'/f'{a.who}-center.jpg'),np.vstack(out))
    
if __name__=='__main__':
    for who in PAIR:views(Model(who))

