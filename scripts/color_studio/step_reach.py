"""Airborne-leg clearance after the support-foot pass and before skin helpers.

Coordinates are world-space meters. A keypoint is a transformed bind pivot.
The mapping uses pose variables only. No clip names, frame indices or mutable
state enter the correction. Both legs read the same unmodified input pose.
"""
import numpy as np
from studio import position,rotvec,W,PAIR
from grounded import subtree
from posture import around


def smooth(x):
    y=np.clip(x,0.,1.)
    return y*y*(3.-2.*y)


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1.e-12)


def dot(x,y):
    return (x*y).sum(-1)


def kernel(z,centers,scales):
    d=(z[:,None]-np.asarray(centers)[None])*np.asarray(scales)
    q=(d*d).sum(-1)
    return np.maximum(0.,1.-q)**3*(1.+3.*q)


def compact(rule,who):
    # First row holds the per-dimension scale of the four principal responses.
    # The next four rows hold the center coordinates and gain in degrees.
    # Only Ms requires the final three rows for the lateral folded knee.
    assert rule['terms']==[2,14,15,22]
    assert rule['airGate']==[.05,.38,51.,22.]
    assert rule['deadband']==[.14,.13]and rule['lateral']==.38
    table=[rule['metric'],*[p+[g]for p,g in zip(rule['center'],rule[who])]]
    if who=='ms-color':
        narrow=rule['lateralPose']
        assert narrow['terms']==[1,2,14,15,7]
        table.extend([narrow['metric'],narrow['center'],[narrow['gain']]])
    return table


def sample(a,m,side,table):
    def point(name):
        j=a.idx[name]
        return position(m[:,j],a.jp[j])
    other='Left'if side=='Right'else 'Right'
    sign=1. if side=='Left'else -1.
    joint=point(side+'UpLeg')
    knee=point(side+'Leg')
    foot=point(side+'Foot')
    toe=point(side+'ToeBase')
    # The relative and absolute gates must both open for the raised foot.
    lift=np.minimum(foot[:,1]-point(other+'Foot')[:,1],toe[:,1]-point(other+'ToeBase')[:,1])
    low=np.minimum(foot[:,1],toe[:,1])
    free=smooth((lift-.100)/.185)*smooth((low-.075)/.126)
    U=unit(point('Spine2')-point('Hips'))
    F=unit(np.cross(point('LeftUpLeg')-point('RightUpLeg'),U))
    L=unit(np.cross(U,F))*sign
    # The thigh vector is hip to knee. The ankle is not the endpoint of the thigh.
    d=unit(knee-joint)
    x,y,z=dot(d,L),dot(d,U),dot(d,F)
    a0=sign*dot(U,m[:,a.idx['Hips'],:3,0])
    a1=dot(U,m[:,a.idx['Hips'],:3,1])
    b=dot(d,m[:,a.idx['Spine'],:3,1])
    bend=np.rad2deg(np.arccos(dot(d,unit(foot-knee)).clip(-1.,1.)))
    g=free*smooth((z-.16)/.23)*smooth((y-.05)/.38)*smooth((bend-51.)/22.)
    p=np.column_stack([y,a0,a1,b])
    controls=np.asarray(table[1:5])
    v=g*(kernel(p,controls[:,:4],table[0])@controls[:,4])
    t=np.maximum(v-.14,0.)
    degrees=t*t/(t+.13)
    if len(table)>5:
        p2=np.column_stack([x,y,a0,a1,bend])
        degrees+=free*float(table[7][0])*kernel(p2,[table[6]],table[5])[:,0]
    axis=unit(np.cross(d,.38*L-U))
    return joint,axis,np.minimum(degrees,26.)


def apply(a,m,table):
    if not table:return m
    dst=m.copy()
    for side in ('Left','Right'):
        pivot,axis,degrees=sample(a,m,side,table)
        use=np.flatnonzero(degrees>1.e-6)
        if not len(use):continue
        R=rotvec(axis[use]*np.deg2rad(degrees[use])[:,None])
        branch=np.array(subtree(a,side+'UpLeg'))
        h=pivot[use]
        around(m,dst,use,branch,R,h,np.zeros_like(h))
    return dst

def bundle(source,destination,file):
    import json
    directory=W/'work'/destination
    directory.mkdir(exist_ok=True,parents=True)
    rules=json.loads((W/file).read_text(encoding='utf-8-sig'))
    for who in PAIR:
        name=who+'-footing.json'
        old=json.loads((W/'work'/source/name).read_text())
        assert not (directory/name).exists() and not old.get('swing')
        old['swing']=compact(rules,who)
        (directory/name).write_text(json.dumps(old,separators=(',',':'),allow_nan=False))
        print(who,'airborne response',len(old['swing']),'rows',flush=True)

if __name__=='__main__':
    import sys
    bundle(*sys.argv[1:])
