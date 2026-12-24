"""Balance the two working arms and route the equipment around the actual body.
Applied in world space to main controls only, before the helper and shape solve.
"""
from studio import *
from scipy.ndimage import gaussian_filter1d

def spin(a,m,p,i,joint,r):
    from performance import rotate_at,subtree
    node=SIDES[i]+joint
    ix=a.idx[node]
    pivot=position(m[:,ix],a.jp[ix])
    rotate_at(m,subtree(a,node),r,pivot)
    rotate_at(p,[i],r,pivot)

def balance(a,m,p,slug):
    from performance import arc
    # A light bilateral correction preserves natural differences in the two performances.
    ws={'wide':(.65,.19),'curl':(.45,.28),'raise':(.43,.33),
        'squat':(.21,.19),'press':(.34,.27),'arnold':(.22,.18)}[slug]
    k=position(m,a.jp)
    def directions(pose,j0,j1):
        return np.stack([norm(pose[:,a.idx[s+j1]]-pose[:,a.idx[s+j0]])for s in SIDES])
    xaxis=np.array([1.,0.,0.])
    zaxis=np.array([0.,0.,1.])
    for start,end in [('Arm','ForeArm'),('ForeArm','Hand')]:
        base=directions(k,start,end)
        cur=directions(position(m,a.jp),start,end)
        for i,t in enumerate(ws):
            toward=norm((1-t)*base[i]+t*base[1-i]*[-1,1,1])
            spin(a,m,p,i,start,arc(cur[i],toward))
    # Neutral grip. The two plates follow a plane perpendicular to the forearm.
    if slug in ('curl','raise','wide'):
        lower=directions(position(m,a.jp),'ForeArm','Hand')
        for i,side in enumerate(SIDES):
            sign=1.-2.*i
            axis=lower[i]
            g=p[:,i,:3,1]
            aim=np.cross(axis,xaxis) if slug=='curl' else (zaxis if slug=='raise' else sign*xaxis)
            def project(v):return norm(v-axis*(axis*v).sum(1,keepdims=True))
            x=project(g);y=project(aim)
            t=np.arctan2((np.cross(x,y)*axis).sum(1),(x*y).sum(1))
            t=np.clip(t,-.92,.92)*(.82 if slug!='wide' else .56)
            t=gaussian_filter1d(t,max(1,len(t)/33),mode='nearest')
            spin(a,m,p,i,'ForeArm',orient_axis(axis,t))
        # Allow space on either side of the thigh. At full lateral elevation
        # the axillary space is already open and no extra excursion is needed.
        extra={'curl':(9.8 if a.who=='ms-color' else 7.5,7.),'raise':(8.,5.7),'wide':(10.,7.8)}[slug]
        for i,side in enumerate(SIDES):
            scale=1 if slug!='raise' else step((-directions(k,'Arm','ForeArm')[i,:,1]-.58)/.314)
            spin(a,m,p,i,'Arm',orient(zaxis,np.broadcast_to(np.deg2rad((1-2*i)*extra[i])*scale,(len(m),))))
    if slug=='squat':
        # Loaded rack. The fixed shoulder-width grip clears the temple through
        # the bottom of the squat while the elbows can follow the torso.
        from performance import reach
        center=position(m[:,a.idx['Head']],a.head('Head'))
        for i,side in enumerate(SIDES):
            sign=1.-2.*i
            base=p[:,i,:3,3]
            want=base.copy()
            separation=sign*(base[:,0]-center[:,0])
            want[:,0]+=sign*.5*(.229-separation+np.hypot(.229-separation,.015))
            want[:,2]+=.029
            delta=want-base
            miss=reach(a,m,side,delta)
            p[:,i,:3,3]+=delta+miss

def orient_axis(axis,radians):
    return rotvec(axis*radians[:,None])

def mirror_controls(a,m):
    # Mirror an alternating split squat without reflecting the model, the tattoos
    # or any text. Each arm and leg retains its own authored segment lengths.
    def other(key):
        for i,j in [('Left','Right'),('Right','Left'),('_L_','_R_'),('_R_','_L_')]:
            if i in key:return key.replace(i,j)
        return key
    mirror=np.diag([-1.,1.,1.])
    result=m.copy()
    for i,name in enumerate(a.joints):
        j=a.idx.get(other(name),i)
        result[:,i,:3,:3]=mirror@m[:,j,:3,:3]@mirror
        parent=a.parents[i]
        if parent<0:origin=position(m[:,j],a.jp[j])@mirror
        else:origin=position(result[:,parent],a.jp[i])
        result[:,i,:3,3]=origin-result[:,i,:3,:3]@a.jp[i]
    return result

def space(a,slug,m,p):
    if slug in ('curl','raise','wide','press','squat','arnold'):
        balance(a,m,p,slug)
    return m,p

def width(a,base):
    return base+(.010 if a.who=='mr-color' else .009)

def bar_path(a,m,p,slug):
    # Smooth clearance in front of the knees. Both arms share a single axis.
    t=np.linspace(0.,1.,len(m))
    origin=p[:,0,:3,3].copy()
    delta=np.zeros_like(origin)
    if slug=='row':
        delta[:,2]=(.069 if a.who=='mr-color' else .052)+(.04 if a.who=='mr-color' else .083)*np.sin(np.pi*t)**2
    if slug=='deadlift':
        delta[:,2]=(.049 if a.who=='mr-color' else .028)
    for side in SIDES:
        u,v,w=[a.idx[side+k]for k in ('Arm','ForeArm','Hand')]
        k=position(m,a.jp)
        hand=k[:,w]-k[:,u]+delta
        maxlen=np.linalg.norm(k[:,u]-k[:,v],axis=1)+np.linalg.norm(k[:,w]-k[:,v],axis=1)-.00072
        low=-np.sqrt(np.maximum(.0001,maxlen**2-hand[:,0]**2-hand[:,2]**2))
        diff=low-hand[:,1]
        delta[:,1]+=.5*(diff+np.hypot(diff,.002))
    return delta
