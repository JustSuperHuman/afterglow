"""Pose the helper bones without changing the motion of any control or end effector."""
import numpy as np
from studio import SIDES, Model, PAIR, rotvec, orient, relative, split_twist, position, norm,quat

# [first,second] values for each pair in bind-space order. Proximal roll is
# measured against the proximal bone's parent. Distal roll comes from the hand/foot.
original={
'Upperarm':([.35,1.],[0.,0.]),
'Forearm':([1.,1.],[1/3,2/3]),
'Thigh':([1.,1.],[0.,0.]),
'Calf':([1.,1.],[0.,0.])
}
design={
'Upperarm':([.30,.96],[0.,0.]),
'Forearm':([.72,1.],[.19,.73]),
'Thigh':([.42,.98],[0.,0.]),
'Calf':([.78,1.],[.07,.42])
}

segments={'Upperarm':('Shoulder','Arm','ForeArm'),'Forearm':('Arm','ForeArm','Hand'),
          'Thigh':('Hips','UpLeg','Leg'),'Calf':('UpLeg','Leg','Foot')}


def helper_rotations(a,m,settings,groups=None,copy=True):
    dst=m.copy() if copy else m
    for side in SIDES:
        steer={}
        if 'bendPlane' in settings:
            for helper,upper,lower,tip,fwd,profile in [
                    ('Elbow','Arm','ForeArm','Hand',1,settings['bendPlane'][0]),
                    ('Knee','UpLeg','Leg','Foot',-1,settings['bendPlane'][1])]:
                i,j,k=(a.idx[side+n] for n in (upper,lower,tip))
                axis=norm(a.jp[k]-a.jp[j])
                face=np.array([0,0,fwd],float)
                rel=relative(m,j,i)
                direction=rel@axis
                u=direction@np.cross(axis,face)
                v=direction@face
                # Ignore the hinge plane of an almost straight limb. A small
                # forward bias keeps the pole continuous through extension.
                turn=np.arctan2(u,np.maximum(v,.12)+.03)
                t=np.clip((1.-direction@axis)/.24,0,1)
                turn=turn*t*t*(3.-2.*t)
                seg0,seg1=('Upperarm','Forearm') if fwd==1 else ('Thigh','Calf')
                steer[seg0]=[turn*q for q in profile[:2]]
                steer[seg1]=[turn*q for q in profile[2:4]]
                # The bony point at the elbow or knee follows the hinge, not
                # half of the forearm's pronation. Neutralize axial rotation
                # before interpolating the bend, then restore the pole angle.
                twist=split_twist(rel,axis)
                swing=rel@orient(axis,-twist)
                h=a.idx[f'CC_Base_{side[0]}_{helper}ShareBone']
                q=quat(swing)
                half=norm(q+np.array([1,0,0,0]))
                from studio import skin
                rot=m[:,i,:3,:3]@skin.quat_mat(half)@orient(axis,turn*profile[4]+twist*profile[5])
                dst[:,h,:3,:3]=rot
                dst[:,h,:3,3]=position(m[:,j],a.jp[h])-rot@a.jp[h]
        for seg in groups or segments:
            cc=f'CC_Base_{side[0]}_{seg}Twist0'
            parent,limb,end=[(side+k if k!='Hips' else k) for k in segments[seg]]
            i,j,k=(a.idx[name] for name in (parent,limb,end))
            axis=a.axis(limb,end)
            block=m[:,j,:3,:3]
            roll=split_twist(relative(m,j,i),axis)
            distal=split_twist(relative(m,k,j),axis)
            for n,(amount,tip) in enumerate(zip(*settings[seg]),1):
                theta=(amount-1)*roll+tip*distal
                if seg in steer:theta+=steer[seg][n-1]
                b=a.idx[cc+str(n)]
                rot=block@orient(axis,theta)
                dst[:,b,:3,:3]=rot
                dst[:,b,:3,3]=position(m[:,j],a.jp[b])-rot@a.jp[b]
    if 'Thumb' in settings:
        from hands import grip
        grip(a,dst,np.asarray(settings['Thumb']),settings.get('Grip',[[.673,.751,.537]])[0],settings)
    return dst


def synthetic(a,local):
    """Forward-kinematics from delta rotations about actual bind pivots."""
    from scipy.spatial.transform import Rotation
    count=len(next(iter(local.values())))
    m=a.bind(count)
    for i,j in enumerate(a.parents):
        if j>=0: m[:,i]=m[:,j]
        key=a.joints[i]
        if key in local:
            rot=local[key]
            m[:,i,:3,3]+=np.einsum('bij,bj->bi',m[:,i,:3,:3],a.jp[i] - rot@a.jp[i])
            m[:,i,:3,:3]=m[:,i,:3,:3]@rot
    for side in SIDES:
        for part,joint in [('Elbow','ForeArm'),('Knee','Leg'),('ToeBase','ToeBase')]:
            s=a.idx[f'CC_Base_{side[0]}_{part}ShareBone']
            i=a.idx[side+joint]
            p=a.parents[i]
            rel=Rotation.from_matrix(relative(m,i,p)).as_rotvec()*.5
            rot=m[:,p,:3,:3]@rotvec(rel)
            m[:,s,:3,:3]=rot
            m[:,s,:3,3]=position(m[:,i],a.jp[s])-rot@a.jp[s]
    return helper_rotations(a,m,original,copy=False)

def hinges(a,angles,part='both'):
    values=np.deg2rad(np.array(angles,dtype=float))
    local={}
    for side in SIDES:
        sign=1 if side=='Left' else -1
        if part in ('Elbow','both'):local[side+'ForeArm']=orient(np.array([0.,-sign,0.]),values)
        if part in ('Knee','both'):local[side+'Leg']=orient(np.array([1.,0.,0.]),values)
    return synthetic(a,local)

def stress_bends(a,rows):
    """Independent load cases to cover off-axis curls, pronation and deep squats.
    Array columns are bend, pole offset, lower roll, upper roll and tip roll.
    """
    angle,pole,roll,upper,distal=np.deg2rad(np.array(rows).T)
    local={}
    for side in SIDES:
        s=1 if side=='Left' else -1
        for knee in [False,True]:
            joints=('UpLeg','Leg','Foot') if knee else ('Arm','ForeArm','Hand')
            i,j,k=[side+t for t in joints]
            axis=a.axis(j,k)
            pin=np.array([1.,0.,0.]) if knee else np.array([0.,-s,0.])
            toward=pole*s*(.39 if knee else 1.)
            twist=roll*s*(.32 if knee else 1.)
            local[i]=orient(a.axis(i,j),upper*s*(.5 if knee else 1.))
            local[j]=orient(axis,toward)@orient(pin,angle)@orient(axis,twist-toward)
            local[k]=orient(axis,distal*s*(.28 if knee else 1.))
    return synthetic(a,local)

def compound(a,count=192):
    """Reach arcs and thigh motion, including paired squats and unilateral extensions."""
    rng=np.random.default_rng(7718)
    local={}
    x=np.array([1.,0.,0.]);y=np.array([0.,1.,0.]);z=np.array([0.,0.,1.])
    from studio import skin
    squat=rng.uniform(28,133,count)
    for side,s in zip(SIDES,(1,-1)):
        lift=rng.uniform(-81,86,count)
        yaw=rng.uniform(-39,106,count)
        roll=np.deg2rad(s*(rng.uniform(-49,42,count)-.56*np.maximum(0.,lift)))
        clavicle=orient(z,s*np.deg2rad(.30*np.maximum(lift,0.)+.095*np.minimum(lift,0.)))@orient(y,-s*np.deg2rad(.2*yaw))
        el,az=np.deg2rad(lift),np.deg2rad(yaw)
        d=np.stack([s*np.cos(el)*np.cos(az),np.sin(el),np.cos(el)*np.sin(az)],1)
        swing=skin.quat_mat(norm(np.c_[1+d[:,0]*s,np.cross(s*x,d)]))
        local[side+'Shoulder']=clavicle
        local[side+'Arm']=clavicle.transpose(0,2,1)@swing@orient(s*x,roll)
        local[side+'ForeArm']=orient(-s*y,np.deg2rad(rng.uniform(2,103,count)))
        active=np.arange(count)%3==int(side=='Left')
        flex=np.where(active,rng.uniform(-32,132,count),rng.uniform(-22,25,count))
        spread=np.where(active,rng.uniform(0,62,count),rng.uniform(-5,17,count))
        double=np.arange(count)%3==2
        flex=np.where(double,squat,flex)
        spread=np.where(double,rng.uniform(8,32,count),spread)
        local[side+'UpLeg']=orient(x,-np.deg2rad(flex))@orient(z,s*np.deg2rad(spread))@orient(-s*y,np.deg2rad(rng.uniform(-17,36,count)))
        local[side+'Leg']=orient(x,np.deg2rad(np.clip(flex*1.04+rng.uniform(-18,23,count),0.,144.)))
    return synthetic(a,local)


if __name__=='__main__':
    for who in PAIR:
        a=Model(who,weld=False).load()
        ref=helper_rotations(a,a.m,original)
        for seg in segments:
            inds=[i for i,k in enumerate(a.joints) if seg+'Twist' in k]
            for sec in (slice(0,a.n_dance),slice(a.n_dance,None)):
                print(who,seg,sec.start,np.round(np.percentile(np.abs(ref[sec][:,inds]-a.m[sec][:,inds]),[90,99,99.9,100]),5))
        synthetic(a,{'LeftArm':orient(np.array([0.,0.,1.]),np.deg2rad([23.,63.,-80.]))})
