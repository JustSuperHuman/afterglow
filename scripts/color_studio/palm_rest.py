"""Seat the open hands on moving hips. No hand or digit changes on loads.
The choices are smooth rotation curves at real joints and two-bone IK. No
hand, forearm or finger bone can stretch to satisfy a contact.
"""
from palm_profile import *
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d
from waist_contact import press_pad
from line_of_pull import rotate_at,subtree
from cycle import reach
from batched_response import coefficients
from studio import rotvec

def update(a,m):
    return helper_rotations(a,m,{k:v for k,v in a.profile.items() if k not in ('Thumb','Clearance')})

def finger_delta(a,m,s,x):
    # Parent-space hinges at the knuckles, multi-axis thumb saddle.
    left=1. if s=='Left' else -1.
    ids=joint_ids(a,s)
    R=relative(m,ids,np.asarray(a.parents)[ids])
    u=np.zeros((len(x),5,3,3))
    u[:,:4,:,2]=x[:,6:18].reshape(-1,4,3)*left*.01
    u[:,4,0,:]=x[:,18:]*.01
    U=rotvec(u)@R
    for j in range(3):
        child=ids[:,j]
        parent=np.asarray(a.parents)[child]
        pivot=position(m[:,parent],a.jp[child])
        v=m[:,parent,:3,:3]@U[:,:,j]
        m[:,child,:3,:3]=v
        m[:,:,:3,3][:,child]=pivot-(v@a.jp[child,:,None])[...,0]

def place(a,source,s,x,limited=True):
    m=source.copy()
    A,B,C=[segment(a,m,s+k)for k in ('Arm','ForeArm','Hand')]
    E,D=chain(A,B,C,C+x[:,:3]*.001)
    R=rotvec(x[:,3:6]*.01)
    attach(a,m,s,A,B,C,E,D,R)
    finger_delta(a,m,s,x)
    return update(a,m)

def base_curve(a,m,s,gain):
    x=np.zeros((len(m),21))
    R=inputs(a,m,s)
    angles=np.degrees(2.*np.arcsin(R[:,:4,:,2].clip(-.95,.95)))
    natural=np.array([[17,14,8],[19,15,9],[22,17,10],[24,18,11]])
    x[:,18:]=np.array([-8.,2.,19.])*(np.array([1.,1.,1.])if s=='Left' else np.array([1.,-1.,-1.]))
    x[:,6:18]=np.radians((-natural-angles)*gain).reshape(-1,12)*100.
    return x

def derivative(a,m,k,c,s,reader,v,d):
    # Jacobian of signed distances at actual closest points. Angles are
    # in hundredths of a radian to balance arm and digit displacements.
    hand=a.idx[s+'Hand'];dirs=d[:,1:]
    B=position(m[k,hand],a.jp[hand])*1000.
    J=np.zeros((len(v),21))
    J[:,:3]=dirs
    J[:,3:6]=np.cross(v-B,dirs)*.01
    sg=1. if s=='Left' else -1.
    ids=reader.bones
    for digit in range(5):
        for j in range(3 if digit<4 else 1):
            i=ids[digit,j]
            parent=a.parents[i]
            R=m[k,parent,:3,:3]
            C=position(m[k,i],a.jp[i])*1000.
            use=np.where((reader.digit[c]==digit)&(reader.phalanx[c]>=j+1))[0]
            torque=np.cross(v[use]-C,dirs[use])@R*.01
            if digit<4:J[use,6+digit*3+j]=torque[:,2]*sg
            else:J[use,18:]=torque
    return J

def correction(x,rest,gap,J,pidx,reader,o,it):
    lower=gap.min()
    digit=reader.digit[pidx]
    seg=reader.phalanx[pidx]
    target=[];weight=[];where=[]
    def want(use,n,dst,w):
        I=np.where(use)[0]
        if not len(I):return
        sub=I[np.argsort(gap[I])[:n]]
        where.extend(sub)
        weight.extend([w/np.sqrt(len(sub))]*len(sub))
        target.extend([dst]*len(sub))
    want(digit==5,21,o.space+.34,1.42*o.palm)
    for j in range(4):
        want((digit==j)&(seg==3),7,o.space+.49,.78 if j<3 else .61)
        want((digit==j)&(seg==2),8,o.space+1.36,.26)
        want((digit==j)&(seg==1),11,o.space+2.5,o.bases)
    want(digit==4,11,o.space+.47,.77)
    sel=gap<max(10.,3.+np.percentile(gap[where],52))
    # Pin only the contact side. Preserve a soft arch over the palm and
    # allow a finger to release rather than buckling an adjacent knuckle.
    H=J[where]*np.asarray(weight)[:,None]
    rhs=(gap[where]-np.asarray(target))*weight
    rhs=rhs.clip(-10.,16.)
    A=J[sel];g=gap[sel]-o.space
    I=np.eye(len(x))
    stiffness=np.r_[[.054,.124,.092],[.112,.119,.103],np.tile([.090,.092,.11],4),[.15,.14,.122]]
    P=[I*stiffness[:,None]]
    # Across the hand, preserve the natural cascade and distal coupling.
    for j in range(3):
        for k in range(3):
            i=6+3*j+k
            P.append((I[i]-I[i+3])[None]*o.pair)
    P=np.vstack(P)
    h=H.T@H+P.T@P
    b=H.T@rhs+P.T@P@(x-rest)
    damping=max(.04,.152*.69**it)
    h+=I*damping**2
    def terms(d):
        r=np.minimum(0.,A@d+g)
        return .5*d@h@d+d@b+.5*o.penalty*r@r,h@d+b+o.penalty*(A.T@r)
    cap=np.r_[[35.,17.,32.],[28.,28.,28.],np.tile([45.,48.,48.],4),[18.,19.,32.]]
    lo=-cap;hi=cap
    natural=rest[6:18]
    lo[6:18]=natural-np.tile([48.,41.,38.],4)
    hi[6:18]=natural+np.tile([36.,24.,14.],4)
    limit=10. if it<4 else 6.
    bounds=list(zip(np.maximum(-limit,lo-x),np.minimum(limit,hi-x)))
    result=minimize(terms,np.zeros(len(x)),jac=True,bounds=bounds,method='L-BFGS-B',
                 options=dict(maxiter=78,gtol=.0001,ftol=1.e-9))
    return result.x

def waist_reference(a,s,m,o):
    # Express both the wrist and direction of the metacarpals relative to
    # the low spine. This keeps the hand above the lifting thigh.
    if o.lock<=0:return m
    M=m[:,a.idx['Spine']]
    R=M[:,:3,:3]
    inv=R.transpose(0,2,1)
    src=m.copy()
    A,B,C=[segment(a,m,s+k)for k in ('Arm','ForeArm','Hand')]
    v=np.einsum('nij,nj->ni',inv,C-M[:,:3,3])
    P=v.copy()
    P[:,1]=a.head('Spine')[1]+o.rise*.001
    P[:,2]=a.head('Spine')[2]+o.depth*.001
    thigh=segment(a,m,s+'Leg')-segment(a,m,s+'UpLeg')
    axis=np.einsum('nij,nj->ni',inv,norm(thigh))
    loaded=step((axis[:,2]-.34)/.58)*step((axis[:,1]+.92)/.84)
    P[:,1]+=o.raisehand*.001*loaded
    P[:,0]=np.median(v[:,0])
    dest=np.einsum('nij,nj->ni',R,v+o.lock*(P-v))+M[:,:3,3]
    bend=inv@m[:,a.idx[s+'Hand'],:3,:3]
    forward=Rotation.from_matrix(bend).mean().as_matrix()
    if o.orient:
        sign=1 if s=='Left' else -1
        ang=np.radians(o.yaw)
        incline=np.radians(o.incline)
        # Symmetric resting hand, dorsal surface pointing away from
        # the waist. The thumb sits above the index finger on each side.
        tip=np.array([-sign*np.sin(ang)*np.cos(incline),np.sin(incline),np.cos(ang)*np.cos(incline)])
        normal=np.array([sign*np.cos(ang),0.,np.sin(ang)])
        target=np.column_stack([tip*sign,normal,np.cross(tip*sign,normal)])
        forward=rotvec(Rotation.from_matrix(target@forward.T).as_rotvec()*o.orient)@forward
    lift=rotvec(np.column_stack([-np.radians(o.raiseangle)*loaded,np.zeros((len(m),2))]))
    match=R@lift@forward@bend.transpose(0,2,1)@inv
    turn=rotvec(Rotation.from_matrix(match).as_rotvec()*o.lock)
    E,D=chain(A,B,C,dest)
    attach(a,src,s,A,B,C,E,D,turn)
    return update(a,src)

def fit_side(a,s,reader,m,rows,o):
    source=m[rows].copy()
    w=coefficients(a,source)
    wall=reader.geometry(source,w)
    rest=base_curve(a,source,s,o.open)
    x=rest*o.relax
    for it in range(o.iters):
        trial=place(a,source,s,x)
        w=coefficients(a,trial)
        pos=reader.geometry(trial,w,True)
        stride=max(1,int(o.stride/(1.+it*.32)))
        sub=np.arange(0,len(reader.hi),stride)
        p=pos[:,sub]
        d=reader.measure(wall,p)
        G=np.array([d[:,reader.digit[sub]==i,0].min(1) for i in range(6)]).T
        if it in (0,3,o.iters-1):
            print(s,it,'pad mm',np.round(G.min(0),2),np.round(np.median(G,0),2),'movement',np.max(abs(x),axis=0).round(1),flush=True)
        delta=[]
        for k in range(len(x)):
            J=derivative(a,trial,k,sub,s,reader,p[k],d[k])
            delta.append(correction(x[k],rest[k],d[k,:,0],J,sub,reader,o,it))
        y=x+np.asarray(delta)*(.79 if it<o.iters-2 else .68)
        blend=gaussian_filter1d(y,o.curve/len(m)*len(rows),axis=0,mode='wrap')
        x=.22*y+.78*blend
    frame=len(m)-1
    return CubicSpline(np.r_[rows,frame],np.vstack((x,x[0])),axis=0,bc_type='periodic')(np.arange(len(m)))
def seat_exact(a,s,reader,m,o):
    n=len(m)-1
    q=reader.geometry(m[:n],coefficients(a,m[:n]))
    for it in range(o.seat+1):
        w=coefficients(a,m[:n])
        v=reader.geometry(m[:n],w,True)
        data=reader.measure(q,v)
        G=np.array([data[:,g,0].min(1) for g in reader.grps]).T
        print(s,'true mm min / median / max',it,len(G),G.min(0).round(2),np.median(G,0).round(2),G.max(0).round(2),flush=True)
        if it==o.seat or G.min()>=o.floor-.035:break
        normals=[];bounds=[]
        for d in data:
            ix=np.argsort(d[:,0])[:85]
            ix=ix[d[ix,0]<o.floor+1.1]
            normals.append(d[ix,1:])
            bounds.append(o.floor+.04-d[ix,0])
        pad=press_pad(bounds,normals,n)
        print(s,'seat peak / accel',np.round([np.linalg.norm(v,axis=1).max() for v in [pad,np.diff(pad,n=2,axis=0)]],4),flush=True)
        m=place(a,m,s,np.pad(pad,((0,0),(0,18))))
    return m
def run(o):
    a=ready(o.who,o.tag);torch.set_num_threads(4);set_num_threads(6)
    dst=W/'perform'/o.dest/o.who
    src=W/'perform'/o.base/o.who
    dst.mkdir(exist_ok=True,parents=True)
    assert src.resolve()!=dst.resolve()
    readers={s:SideSurface(a,s,False)for s in SIDES}
    for slug in o.slugs:
        data=dict(np.load(src/(slug+'.npz')))
        m=data['mat']
        n=len(m)-1
        count=int(np.ceil(n/o.step))
        rows=np.round(np.arange(count)*n/count).astype(int)
        for s,r in readers.items():
            m=waist_reference(a,s,m,o)
            X=fit_side(a,s,r,m,rows,o)
            m=place(a,m,s,X)
            if o.seat>=0:m=seat_exact(a,s,r,m,o)
            info=a.analyze(m,s)
            print(a.who,slug,s,'degrees',*[k+' '+str(np.percentile(info[k],[0,50,100]).round(1))for k in ('elbow','hand-swing','hand-twist')],flush=True)
        data.update(mat=m,w=coefficients(a,m),shapes=a.names)
        np.savez(dst/(slug+'.npz'),**data)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who');p.add_argument('tag');p.add_argument('base');p.add_argument('dest')
    p.add_argument('--slugs',nargs='+',default=['lunge','switch'])
    for k,v in [('space',.94),('floor',.67),('open',.94),('relax',.68),('bases',.25),('palm',1.),('pair',.20),('penalty',2.1),('curve',4.1),('rise',52.),('depth',-29.),('lock',.90),('orient',0.),('incline',0.),('yaw',22.),('raisehand',0.),('raiseangle',0.)]:
        p.add_argument('--'+k,type=float,default=v)
    for k,v in [('step',7),('stride',12),('iters',12),('seat',2)]:p.add_argument('--'+k,type=int,default=v)
    with threadpool_limits(limits=1,user_api='blas'):run(p.parse_args())
