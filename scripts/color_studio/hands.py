"""Condition mocap finger rotations before skinning. Preserve palms and wrist trajectories."""
import numpy as np
from studio import SIDES, PAIR, quat, relative, position, norm, W

DIGITS=('Index','Middle','Ring','Pinky','Thumb')

def joint_ids(a,side):
    return np.array([[a.idx[f'{side}Hand{name}{level}'] for level in (1,2,3)] for name in DIGITS])

def inputs(a,m,side):
    ids=joint_ids(a,side)
    basis=np.array([1,1,1] if side=='Left' else [1,-1,-1])
    return quat(relative(m,ids,np.asarray(a.parents)[ids]))[...,1:]*basis

def soften(x,cap):
    w=np.minimum(.066,cap*.25)
    t=np.maximum(x-cap+w,0.)
    return np.minimum(x,cap-w)+w*t/(w+t)

def four(v,caps=(.666,.733,.485)):
    p=v[:,:4]
    z=p[...,2]
    angle=np.where(z>0,soften(z,np.array([.262,.086,.098])),-soften(-z,np.array(caps[:3])))
    if caps[1]>.90:
        # Keep the motion-captured PIP bend. Sideways rotation at the PIP
        # is folded onto its hinge. Reduce closure at the proximal joint
        # and tip to keep the fist outside the palm.
        projected=np.hypot(z[:,:,1],p[:,:,1,1]*.9984*np.clip(-z[:,:,1]/.14,0.,1.))
        angle[:,:,1]=np.where(z[:,:,1]<=0,-soften(projected,caps[1]),angle[:,:,1])
        extra=np.maximum(-angle[:,:,1]-.695,0.)
        for k,amount in [(0,caps[3]),(2,caps[4])]:
            angle[:,:,k]+=np.minimum(np.maximum(-angle[:,:,k]*.52,0.),extra*amount)
    out=np.zeros_like(p)
    out[...,2]=angle
    # Linear blend toward axial alignment as the hand closes. Filter lateral
    # tracking noise at the two hinge joints while retaining MCP abduction.
    width=np.array([-1.6,-.45,.48,1.9])
    flex=np.clip(-angle[:,:,0]*1.4,0.,1.)
    out[...,0]=p[...,0]*[.17,.095,.045]
    lateral=.73*p[:,:,0,1]*(1.-.92*flex)
    # A soft isotonic projection preserves the radial order of the four digits.
    for k in (1,0,2,1,0,2,1,0,2,1):
        shift=np.maximum(0.,lateral[:,k]-lateral[:,k+1])*.5
        lateral[:,k]-=shift
        lateral[:,k+1]+=shift
    out[:,:,0,1]=lateral+.0075*width*flex
    out[:,:,0,0]-=.006*width*flex
    out[:,:,1:,1]=p[:,:,1:,1]*.055
    return out

def features(v):
    z=np.clip(-v[:,0,:,2],0.,1.)
    avg=-v[:,:4,:,2].mean((1,2))
    grip=np.clip((.62*z[:,0]+.38*z[:,1])/.66,0.,1.)
    grip=grip**2*(3.-2.*grip)
    return np.c_[v[:,4].reshape(-1,9)*(1.-grip[:,None]*.84),z,avg,avg**2,grip,
                 grip*np.clip(avg,0.,.72),np.maximum(z[:,1]-.5,0.)]

def base_matrix():
    # Thumb opposition, abduction and tip closure.
    B=np.zeros((17,9))
    B[:9]=np.diag([.61,.38,.47,.42,.5,.30,.42,.61,.47])
    B[12]=np.array([.22,-.10,-.17,.05,.20,.02,.0,.23,.0])
    return B

def adjusted(v,weights=None,caps=(.666,.733,.485)):
    out=v.copy()
    out[:,:4]=four(v,caps)
    out[:,4]=(features(v)@(weights if weights is not None else base_matrix())).reshape(-1,3,3)
    return out

def articulate(a,m,side,vector):
    ids=joint_ids(a,side)
    basis=np.array([1,1,1] if side=='Left' else [1,-1,-1])
    xyz=vector*basis
    q=norm(np.concatenate([np.maximum(1.-(xyz**2).sum(-1,keepdims=True),.0001)**.5,xyz],-1))
    import color_skin as sk
    local=sk.quat_mat(q)
    for c in range(3):
        child=ids[:,c];parent=np.asarray(a.parents)[child]
        pivot=position(m[:,parent],a.jp[child])
        rot=m[:,parent,:3,:3]@local[:,:,c]
        m[:,child,:3,:3]=rot
        m[:,:,:3,3][:,child]=pivot-(rot@a.jp[child,:,None])[...,0]
    return m

def grip(a,m,weights=None,caps=(.666,.733,.485),settings=None):
    for side in SIDES:
        v=inputs(a,m,side)
        adjusted_pose=adjusted(v,weights,caps)
        if settings and 'LittleFinger' in settings:
            from pinky import opening
            opening(adjusted_pose,settings['LittleFinger'][0])
        if settings and side+'Pad' in settings:
            from finger_contact import pads
            adjusted_pose=pads(adjusted_pose,settings[side+'Pad'],slack=.61)[0]
        if settings and 'GripTravel' in settings:
            from finger_settle import contour
            adjusted_pose=contour(a,side,adjusted_pose,settings['GripTravel'][0])
        articulate(a,m,side,adjusted_pose)
    return m

def independent(a):
    # Individual curls prevent a fitted corrective for one finger from tugging
    # on a neighbouring digit just because they usually move at the same time.
    examples=[]
    for finger in range(4):
        for pose in [(48,0,0),(0,75,14),(0,0,49),(73,87,50),(-20,17,1),(28,55,40)]:
            v=np.zeros((5,3,3))
            v[finger,:,2]=-np.sin(.5*np.deg2rad(pose))
            examples.append(v)
    for q in [[.15,0,-.09],[0,.08,.1],[0,-.13,0],[.24,-.08,-.11]]:
        v=np.zeros((5,3,3));v[4,0]=q
        examples.append(v)
    poses=a.bind(len(examples))
    for side in SIDES: articulate(a,poses,side,np.array(examples))
    return poses

def sheet(a,poses,tag,side='Left'):
    import cv2
    from studio import Skin, to_np
    from clay import render,vertex_normals
    from surface_test import region
    from collision import Surface
    sign=1 if side=='Left' else -1
    ids,f=region(a,'Hand',sign)
    surf=Surface(a.p[ids],f)
    skin=Skin(a,ids,normals=False)
    h=a.head(side+'Hand')
    stacks=[]
    for name,m in poses:
        pose=a.canonical(m,side+'Hand')
        coefs=np.stack([a.weights(t) for t in m])
        verts,_=skin.evaluate(pose,coefs,False)
        series=[]
        totals=[]
        for q in to_np(verts):
            n=vertex_normals(q,f)
            e,r=surf.pairs(q)
            totals.append(len(e))
            center=h+np.array([.103*sign,-.026,0])
            panels=[]
            c=np.zeros(len(f))
            for axis,up in [([.12*sign,-1.,.04],[sign,0.,0.]),([.47*sign,-.23,1.],[sign,0.,0.]),([1.*sign,.34,-.09],[0.,1.,0.])]:
                frame=render(q,n,f,c,center,np.array(axis),np.array(up),.226,332)
                panels.append(frame)
            img=np.vstack(panels)
            cv2.putText(img,name+'  '+str(len(e)),(10,28),cv2.FONT_HERSHEY_DUPLEX,.65,(36,207,255),1,cv2.LINE_AA)
            series.append(img)
        print(a.who,tag,name,totals,flush=True)
        stacks.append(np.hstack(series))
    cv2.imwrite(str(W/'review'/f'{a.who}-{tag}-grip.jpg'),np.vstack(stacks))

if __name__=='__main__':
    import argparse
    from surface_test import load_series,measure
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--who',choices=PAIR)
    ap.add_argument('--matrix')
    ap.add_argument('--model',default='body_a')
    ap.add_argument('--views',action='store_true')
    ap.add_argument('--mode',default='sample')
    ap.add_argument('--where',action='store_true')
    args=ap.parse_args()
    B=np.load(args.matrix) if args.matrix else None
    for who in ([args.who] if args.who else PAIR):
        a,rows=load_series(who,args.model,args.mode)
        result=grip(a,a.m.copy(),B)
        if args.views:
            select=[56,0,448,490,546,873]
            sheet(a,[('input',a.m[select]),('grip',result[select])],args.tag)
        a.m=result
        a.set_weights()
        measure(a,args.tag,rows,['Hand'],SIDES,args.mode)
        if args.where:
            from intersections import contacts
            contacts(a,rows)
        del a
