"""Weight painting on the neutral surface. Axial fields use each actual joint pivot."""
import numpy as np
from studio import step, SIDES

def blend(a,weld,names,fields,amount,newdq):
    ix=a.first[weld]
    members=[a.idx[name] for name in names]
    valid=(np.isin(a.J[ix],members) | (a.W[ix]<.0001)).all(1)
    v=weld[valid]
    # Work per welded point before copying the exact values across UV splits.
    ix=a.first[v]
    old=np.sum((a.J[ix][:,:,None]==members)*a.W[ix][:,:,None],axis=1)
    value=amount[valid,None]
    new=old+(fields[valid]-old)*value
    use=np.argsort(-new,axis=1)[:,:4]
    new=np.take_along_axis(new,use,axis=1)
    new/=np.maximum(1.e-6,new.sum(axis=1,keepdims=True))
    dqs=a.D[ix]+amount[valid]*(newdq[valid]-a.D[ix])
    lut=np.full(len(a.p),-1);lut[v]=np.arange(len(v))
    replace=lut[a.welded]
    ids=replace>=0; p=replace[ids]
    a.J[ids]=np.array(members)[use[p]]
    a.W[ids]=new[p]
    a.D[ids]=dqs[p]

def paint_hinges(a):
    x,y,z=a.p.T
    for side in SIDES:
        left=side=='Left'
        name='CC_Base_'+side[0]+'_'
        for knee in (False,True):
            b,c,d=(('UpLeg','Leg','Foot') if knee else ('Arm','ForeArm','Hand'))
            origin=a.head(side+c)
            direction=a.axis(side+c,side+b)
            diff=(a.p-origin)*1000.
            along=diff@direction
            region=(np.abs(along)<(218 if knee else 168))&(np.linalg.norm(diff,axis=1)<(260 if knee else 192))
            if knee: region&=(x if left else -x)>.002
            ids=np.flatnonzero(region)
            s=along[ids]
            r=diff[ids,2]*(-1 if knee else 1)
            outer=step((-r+27)/68)
            # A broader fan on the extensor side preserves the long silhouette.
            # The flexor side tracks a tighter fold. Support centres travel with
            # the rotating joint. Keep a little of the artist's asymmetric field.
            radius=(82 if knee else 66)+(43 if knee else 33)*outer
            weight=step(((208 if knee else 158)-np.abs(s))/(119 if knee else 94))*(.43 if knee else .61)
            proximal=step((s/radius+.12)/1.12)
            distal=step((-s/radius+.12)/1.12)
            share=1.-proximal-distal
            upper=step((s-(40 if knee else 32))/(273 if knee else 189))
            lower=step((-s-(45 if knee else 28))/(281 if knee else 178))
            fields=np.stack([upper*proximal,(1.-upper)*proximal,share,
                             (1.-lower)*distal,lower*distal],axis=1)
            up,center,down=('Thigh','Knee','Calf') if knee else ('Upperarm','Elbow','Forearm')
            names=[name+h for h in (up+'Twist01',up+'Twist02',center+'ShareBone',down+'Twist01',down+'Twist02')]
            newdq=.16+.54*outer
            blend(a,ids,names,fields,weight,newdq)
    return a

def paint_web(a):
    for side,sign in [('Left',1),('Right',-1)]:
        pivot=a.head(side+'HandThumb2')
        scale=np.linalg.norm(pivot-a.head(side+'HandThumb3'))/.032
        x,y,z=((a.p-pivot)*1000/scale).T
        u=x*sign-10.
        v=z+16.
        w=step((29.-np.sqrt(u*u+y*y*.66+v*v*1.36))/17.)
        ids=np.flatnonzero(w>.001)
        # The centre of the web is a moving saddle between thumb and palm.
        # Encourage gentle gradients through the densely sampled skin loops.
        base=.27+.68*step((v[ids]+8.)/21.)
        ratio=.18+.63*step((u[ids]+22.)/43.)
        fields=np.stack([1.-base,base*(1-ratio),base*ratio,np.zeros_like(base)],1)
        names=[side+'Hand'+k for k in ('','Thumb1','Thumb2','Index1')]
        blend(a,ids,names,fields,.92*w[ids],np.full(len(ids),.07))
    return a

def support(a):
    # Preserve depth through pronation. The high-volume part lies on the shafts
    # rather than directly on a compressed inner elbow, wrist or ankle crease.
    for side in SIDES:
        for stem,tip,lo,hi in [('Arm','ForeArm',.19,.977),('ForeArm','Hand',.15,.93),('Leg','Foot',.28,.88)]:
            mid,end=side+stem,side+tip
            z=a.head(end)-a.head(mid)
            d=a.P-a.head(mid)
            t=(d@z)/(z@z)
            r=np.linalg.norm(d-t[:,None]*z,axis=1)
            if stem=='Arm':
                strength=.981*step((t-lo)/.28)*step((hi-t)/.19)*step((.128-r)/.049)
            elif stem=='ForeArm':
                strength=.994*step((t-lo)/.18)*step((hi-t)/.13)*step((.125-r)/.035)
            else:
                sign=1 if side=='Left' else -1
                strength=.94*step((t-lo)/.22)*step((hi-t)/.17)*step((.12-r)/.037)*step(sign*a.P[:,0]/.025)
            a.D=np.maximum(a.D,strength)
    return a
