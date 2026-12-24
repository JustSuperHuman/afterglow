"""Constraint-trained arm swing and elbow flexion in thorax coordinates.
Apply a single rigid rotation to the upper arm. The forearm, hand and all
fingers receive that rotation together with a turn in the elbow plane.
"""
from studio import *
from shoulder_path import dot,size,multiply
from grounded import subtree

def controls(a,m):
    def pos(name):
        i=a.idx[name]
        return 1000.*position(m[:,i],a.jp[i])
    D=m[:,a.idx['Spine2'],:3,:3]
    C=pos('Spine2')
    hip=pos('Hips')
    neck=pos('Neck')
    head=pos('Head')+m[:,a.idx['Head'],:3,1]*61.
    def frame(j):
        side=SIDES[j];sign=1.-2.*j
        W=m[:,a.idx[side+'Hand'],:3,:3]
        H=pos(side+'Hand')
        A=pos(side+'Arm')
        E=pos(side+'ForeArm')
        P=H+W[:,:,0]*(sign*90.)
        I=pos(side+'UpLeg')
        K=pos(side+'Leg')
        foot=pos(side+'Foot')
        u=norm(E-A)
        v=norm(H-E)
        elbow=np.cross(u,v)
        axis=elbow/np.sqrt(.026+dot(elbow,elbow))[:,None]
        R=D*[sign,1.,1.]
        return A,E,H,P,I,K,foot,u,v,axis,R,W
    base=[frame(0),frame(1)]
    def mirrored(j):
        A,E,H,P,I,K,F,u,v,axis,R,W=base[j]
        a1,e1,h1,p1,i1,k1,f1=base[1-j][:7]
        # Relative directions and positions in a reflected thorax frame.
        # Joint rotations do not depend on the order in which sides are read.
        B=.46*E+.54*H
        arm=m[:,a.idx[SIDES[j]+'Arm'],:3,:3]
        root=m[:,a.idx['Hips'],:3,:3]
        roles=[u,v,arm[:,:,2]*.55,W[:,:,1]*.68,W[:,:,2]*.73,root[:,:,1]*.59,root[:,:,2]*.57]
        roles+=[(P-C)*.0024,(E-C)*.0022,(P-head)*.0016,(P-hip)*.002,
            (P-(I+K)*.5)*.00165,(P-K)*.0011,(P-k1)*.00075,
            (P-p1)*.0015,(P-e1)*.00118,(B-C)*.0019]
        feat=np.stack(roles,1)@R
        # Fade to the input in free space. Saturate *before* a surface is hit.
        stat=np.stack([hip,.52*C+.48*hip,C,.5*(C+neck),head,
            I*.69+K*.31,I*.22+K*.78,K,(K+F)*.5,
            i1*.48+k1*.52,k1,p1,e1*.44+h1*.56,a1*.62+e1*.38,A],1)
        rad=np.array([216.,179.,179.,197.,143.,124.,108.,105.,90.,122.,102.,96.,88.,97.,96.])
        palm=np.stack([P,H,B],1)
        diff=size(palm[:,:,None]-stat[:,None])-rad[None,None,:]-np.array([94.,54.,55.])[None,:,None]
        g=1.-np.prod(1.-step((108.-diff)/110.),axis=(1,2))
        return feat.reshape(len(m),-1),g,A,E,H,P,axis,R
    return tuple(np.stack(b,1)for b in zip(mirrored(0),mirrored(1)))

def head_clearance(x,g,profile):
    # Reconstruct the elbow relative to the cranium in the mirrored chest
    # frame. A straight raised arm can have an entirely clear palm as its
    # humerus intersects the temple. Fade this control out as the arm opens.
    outer,width,reach=np.asarray(profile)*1000.
    e=x[...,24:27]/.0022-x[...,21:24]/.0024+x[...,27:30]/.0016
    u=x[...,:3]
    t=np.clip(dot(e,u),0.,reach)
    d=size(e-u*t[...,None])
    return 1.-(1.-g)*(1.-step((outer-d)/width))

def response(x,g,params,return_roll=False,return_frame=False):
    if params.get('release'):g=head_clearance(x,g,params['release'])
    v=x-np.array(params['mean'])
    for layer in params['layers']:
        p=np.asarray(layer)
        v=np.tanh(v@p[:,1:].T+p[:,0])
    y=v*g[:,:,None]*np.array(params['limit'])
    quiet=params.get('quiet',0.)
    if quiet:
        mag=np.sqrt((y*y).sum(-1))
        y=y*step((mag-.23*quiet)/(quiet*1.42))[:,:,None]
    if params.get('settle'):
        from arm_local import evaluate
        for layer in params['settle']:y+=evaluate(x,g,layer)
    roll=clavicle=None
    if params.get('plane'):
        from arm_local import evaluate
        hinge=evaluate(x,g,params['plane'])
        # The mirrored convention changes handedness of the axial rotation.
        roll=hinge[:,:,0]*np.array([1.,-1.])
        y[:,:,3]+=hinge[:,:,1]
        clavicle=hinge[:,:,2:4]
    if return_frame:return y,roll,clavicle
    return (y,roll) if return_roll else y
def read(a,tag):
    return json.loads((W/'work'/tag/(a.who+'-arms.json')).read_text())
def place(a,m,y,ctrl,roll=None,clavicle=None):
    x,g,A,E,H,P,axis,R=ctrl
    from posture import around
    out=m.copy()
    for j,side in enumerate(SIDES):
        mag=np.max(abs(y[:,j]),axis=-1)
        if roll is not None:mag=np.maximum(mag,abs(roll[:,j]))
        if clavicle is not None:mag=np.maximum(mag,np.max(abs(clavicle[:,j]),axis=-1))
        rows=np.flatnonzero(mag>1e-7)
        if not len(rows):continue
        action=y[rows,j];sign=1.-2.*j
        U=rotvec(sign*multiply(R[rows,j],action[:,:3]))
        V=U@orient(axis[rows,j],action[:,3])
        shoulder=A[rows,j]*.001;fore=E[rows,j]*.001
        shift=multiply(U,fore-shoulder)-(fore-shoulder)
        upper=U
        if roll is not None:
            upper=U@orient(norm(fore-shoulder),roll[rows,j])
        slide=np.zeros_like(shift)
        if clavicle is not None:
            # The two mirrored rotations change the socket position, with no
            # stretch of the clavicle, upper arm or forearm.
            yaw,pitch=clavicle[rows,j].T
            if np.any(yaw) or np.any(pitch):
                joint=a.idx[side+'Shoulder']
                pivot=position(m[rows,joint],a.jp[joint])
                v=np.column_stack([np.zeros(len(rows)),-yaw,pitch])
                turn=rotvec(sign*multiply(R[rows,j],v))
                slide=multiply(turn,shoulder-pivot)-(shoulder-pivot)
                around(m,out,rows,np.array([joint]),turn,pivot,np.zeros_like(slide))
                shift+=slide
        around(m,out,rows,np.array([a.idx[side+'Arm']]),upper,shoulder,slide)
        around(m,out,rows,np.asarray(subtree(a,side+'ForeArm')),V,fore,shift)
    return out
def contact(a,m,params):
    c=controls(a,m)
    y,roll,clavicle=response(*c[:2],params,return_frame=True)
    return place(a,m,y,c,roll,clavicle)
