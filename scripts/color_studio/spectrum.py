"""Independent joint-space validation. No frame from these streams is in the fit.
Cover the interior, angular extremes and varying wrist/ankle orientations
rather than sampling hundreds of nearly identical poses along a single lift.
"""
from battery_check import *
from scipy.stats import qmc
from motion import synthetic,helper_rotations

def independent(a,order,seed,width,focus=False,edges=False):
    draws=qmc.Sobol(24,scramble=True,seed=seed).random_base2(order).T
    local={}
    for side,s,h in zip(SIDES,[1,-1],[0,12]):
        def val(k,start,end):
            return np.deg2rad(start+(end-start)*draws[h+k])
        for knee in [False,True]:
            joints=('UpLeg','Leg','Foot') if knee else ('Arm','ForeArm','Hand')
            i,j,k=[side+t for t in joints]
            axis=a.axis(j,k)
            pivot=np.array([1.,0.,0.]) if knee else np.array([0.,-s,0.])
            if knee:
                flex=val(6,110. if focus else 0.,151.)
                pole=val(7,-5.9,5.9)*width
                twist=val(8,-16,16)*width
                root=val(9,-19,22)
                elevation=val(10,-22,116)
                move=val(11,-29,26)
            else:
                flex=val(0,105. if focus else 0.,151.)
                pole=val(1,-16.,16.)*width
                twist=val(2,-65,65)*width
                root=val(3,-48,53)
                elevation=val(4,-74,85)
                move=val(5,-41,46)
            if edges:
                # Balanced stress at both ends of the bend and at the outer
                # limits of combined rotation. This stream is for training.
                v=draws[h+(6 if knee else 0)]
                flex=np.radians(np.where(v<.43,34*v/.43,128+23.8*(v-.43)/.57))
                root*=1.035
                r=np.clip(np.abs(twist)/np.radians(16 if knee else 65),0.,1.)
                twist*=1.12-.12*r
            fade=1.-(.47 if knee else .34)*step((np.rad2deg(flex)-117.)/34.)
            turn=pole*fade*s;roll=twist*fade*s
            proximal=orient(pivot,-elevation)if knee else orient(np.array([0.,0.,1.]),elevation*s)
            local[i]=proximal@orient(a.axis(i,j),root*s)
            local[j]=orient(axis,turn)@orient(pivot,flex)@orient(axis,roll-turn)
            local[k]=orient(pivot,move)
    raw=synthetic(a,local)
    m=helper_rotations(a,raw,a.profile)
    from batched_response import coefficients
    w=coefficients(a,m,check=20)
    lab=[f'independent/{i}' for i in range(len(m))]
    return m.astype('f'),w.astype('f'),lab

if __name__=='__main__':
    set_num_threads(7);torch.set_num_threads(4)
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--order',type=int,default=11)
    p.add_argument('--seed',type=int,default=129011)
    p.add_argument('--width',type=float,default=1.)
    p.add_argument('--groups',nargs='+',default=['Elbow','Knee'])
    p.add_argument('--who',choices=PAIR)
    opt=p.parse_args()
    for who in ([opt.who] if opt.who else PAIR):
        a=ready(who,opt.tag)
        inputs=independent(a,opt.order,opt.seed,opt.width)
        label=f'new{opt.order}seed{opt.seed}w{opt.width}'
        audit(a,opt.tag,label,opt.groups,['Left','Right'],inputs=inputs)
        del a,inputs
